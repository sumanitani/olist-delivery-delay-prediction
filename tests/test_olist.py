from gzip import compress
from hashlib import sha1
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from olist_delay.data import FEATURES, TABLES, approval_features, cohort, generate_fixture, ingest
from olist_delay import data as sources
from olist_delay.model import Cutoffs, capacity_flags, time_splits


def test_mirror_download_extracts_to_the_expected_csv(tmp_path, monkeypatch):
    payload = b"example_column\nexample_value\n"
    compressed = compress(payload)
    digest = sha1(f"blob {len(compressed)}\0".encode() + compressed).hexdigest()
    monkeypatch.setattr(sources, "MIRROR_BLOBS", dict.fromkeys(TABLES, digest))
    monkeypatch.setattr(sources, "urlopen", lambda url, timeout: BytesIO(compressed))

    sources.download(tmp_path)

    for filename, _, _ in TABLES.values():
        assert (tmp_path / filename).read_bytes() == payload
    assert not list(tmp_path.glob("*.part"))


def test_sql_preserves_order_grain_and_aggregates_multiple_sellers(tmp_path):
    generate_fixture(tmp_path, n=30)
    i = TABLES["order_items"][0]
    orders = pd.read_csv(tmp_path / TABLES["orders"][0])
    sellers = pd.read_csv(tmp_path / TABLES["sellers"][0])
    customers = pd.read_csv(tmp_path / TABLES["customers"][0])
    state = customers.customer_state.iloc[0]
    same = sellers.loc[sellers.seller_state.eq(state), "seller_id"].iloc[0]
    other = sellers.loc[sellers.seller_state.ne(state), "seller_id"].iloc[0]
    lines = pd.read_csv(tmp_path / i)
    order_id = orders.order_id.iloc[0]
    lines = lines[lines.order_id.ne(order_id)]
    two_items = pd.DataFrame(
        [
            (order_id, 1, same, 25.0, 5.0),
            (order_id, 2, other, 37.5, 8.0),
        ],
        columns=["order_id", "order_item_id", "seller_id", "price", "freight_value"],
    )
    pd.concat([lines, two_items], ignore_index=True).to_csv(tmp_path / i, index=False)

    joined = ingest(tmp_path)
    order = joined.loc[joined.order_id.eq(order_id)].iloc[0]
    assert len(joined) == len(orders)
    assert order.item_count == order.seller_count == 2
    assert order.basket_price == 62.5
    assert order.freight_value == 13
    assert order.same_state_share == 0.5


def test_duplicate_primary_key_fails_instead_of_multiplying_orders(tmp_path):
    generate_fixture(tmp_path, n=10)
    path = tmp_path / TABLES["customers"][0]
    original = pd.read_csv(path)
    pd.concat([original, original.iloc[:1]], ignore_index=True).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate primary keys"):
        ingest(tmp_path)


def test_lateness_uses_customer_calendar_day_and_features_exclude_outcomes():
    approval = pd.Timestamp("2018-05-15 16:00")
    frame = pd.DataFrame(
        {
            "order_id": ["same-day", "late", "canceled"],
            "order_status": ["delivered", "delivered", "canceled"],
            "order_purchase_timestamp": approval - pd.Timedelta(hours=2),
            "order_approved_at": approval,
            "order_estimated_delivery_date": "2018-05-20 00:00:00",
            "order_delivered_customer_date": ["2018-05-20 20:00:00", "2018-05-21 01:00:00", None],
        }
    )
    data, audit = cohort(frame, pd.Timestamp("2018-06-01"))
    assert dict(zip(data.order_id, data.late)) == {"same-day": 0, "late": 1}
    assert audit["excluded_no_observed_delivery"] == 1
    assert approval_features(frame).promised_days.eq(5).all()
    assert not {"late", "order_status", "order_delivered_customer_date"} & set(FEATURES)


def test_unmatured_labels_stay_out_of_training_and_validation():
    rows = pd.DataFrame(
        {
            "order_approved_at": pd.to_datetime(
                ["2018-01-01", "2018-01-20", "2018-03-01", "2018-04-25", "2018-06-01"]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                ["2018-01-05", "2018-02-01", "2018-03-04", "2018-05-01", "2018-07-01"]
            ),
        }
    )
    splits = time_splits(rows, Cutoffs())
    assert {name: frame.index.tolist() for name, frame in splits.items()} == {
        "train": [0],
        "validation": [2],
        "test": [4],
    }


def test_review_cap_and_tie_break_are_weekly_and_deterministic():
    frame = pd.DataFrame(
        {
            "order_id": ["b", "a", "c", "d", "e"],
            "order_approved_at": pd.to_datetime(["2018-06-04"] * 3 + ["2018-06-11"] * 2),
        },
        index=[88, 12, 3, 90, 10],
    )
    flags = capacity_flags(frame, np.array([0.8, 0.8, 0.1, 0.7, 0.5]), 0.5)
    assert flags.tolist() == [False, True, False, True, False]
    assert not capacity_flags(frame, np.ones(5), 0.1).any()
