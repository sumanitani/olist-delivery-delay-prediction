"""Load Olist CSVs and build one order-level row through SQL."""
from gzip import decompress
from hashlib import sha1
from importlib.resources import files
from pathlib import Path
from shutil import copy2
import sqlite3
from urllib.request import urlopen

import numpy as np
import pandas as pd

HANDLE = "olistbr/brazilian-ecommerce/versions/2"
MIRROR_REF = "6e7f3d9b614655007f94dda9063ac3d5fb14fed9"
MIRROR_URL = f"https://raw.githubusercontent.com/labzinho/dataset-olist/{MIRROR_REF}/data"
MIRROR_BLOBS = {
    "orders": "6f1031b86d4a2733609ae174d8e7d2f226cec585",
    "customers": "19827a3fb35f38d2afc547cb0eeb377b6250a363",
    "order_items": "c50553a243083d1c852b51bc39469e47cda70797",
    "sellers": "56fb22057c521810d1ea9334508d96058164a669",
}
TABLES = {
    "orders": (
        "olist_orders_dataset.csv",
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        ["order_id"],
    ),
    "customers": (
        "olist_customers_dataset.csv",
        ["customer_id", "customer_state"],
        ["customer_id"],
    ),
    "order_items": (
        "olist_order_items_dataset.csv",
        ["order_id", "order_item_id", "seller_id", "price", "freight_value"],
        ["order_id", "order_item_id"],
    ),
    "sellers": ("olist_sellers_dataset.csv", ["seller_id", "seller_state"], ["seller_id"]),
}
TIME_FIELDS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
NUMERIC = (
    "item_count",
    "seller_count",
    "basket_price",
    "freight_value",
    "same_state_share",
    "promised_days",
    "approval_hours",
    "approval_hour",
)
CATEGORICAL = ("customer_state", "approval_weekday")
FEATURES = NUMERIC + CATEGORICAL


def download(destination: Path, from_kaggle: bool = False) -> None:
    """Fetch only the required tables from the attributed mirror or Kaggle."""
    if all((destination / spec[0]).is_file() for spec in TABLES.values()):
        print(f"All required Olist CSVs already exist in {destination}.")
        return
    if from_kaggle:
        try:
            import kagglehub
        except ImportError as exc:
            raise ValueError(
                "Install the download extra: python -m pip install -e '.[download]'"
            ) from exc
    destination.mkdir(parents=True, exist_ok=True)
    for table, (filename, _, _) in TABLES.items():
        if (destination / filename).is_file():
            continue
        partial = destination / f"{filename}.part"
        if from_kaggle:
            path = Path(kagglehub.dataset_download(HANDLE, path=filename))
            copy2(path / filename if path.is_dir() else path, partial)
        else:
            with urlopen(f"{MIRROR_URL}/{filename}.gz", timeout=60) as response:
                compressed = response.read()
            prefix = f"blob {len(compressed)}\0".encode()
            if sha1(prefix + compressed).hexdigest() != MIRROR_BLOBS[table]:
                raise ValueError(f"Original mirror blob checksum did not match for {filename}")
            partial.write_bytes(decompress(compressed))
        partial.replace(destination / filename)
    print(f"Olist CSVs saved in {destination}.")


def ingest(directory: Path) -> pd.DataFrame:
    """Check table keys before aggregating baskets to one row per order."""
    with sqlite3.connect(":memory:") as db:
        for name, (filename, columns, keys) in TABLES.items():
            source = directory / filename
            if not source.is_file():
                raise ValueError(
                    f"Missing {source}. Download the original CSVs or run the synthetic demo."
                )
            frame = pd.read_csv(source, usecols=columns)
            if frame[keys].isna().any().any() or frame.duplicated(keys).any():
                raise ValueError(f"{filename} has null or duplicate primary keys: {keys}")
            frame.to_sql(name, db, index=False, if_exists="fail")
            db.execute(f"CREATE UNIQUE INDEX {name}_key ON {name} ({', '.join(keys)})")
        sql = files("olist_delay").joinpath("features.sql").read_text(encoding="utf-8")
        joined = pd.read_sql_query(sql, db)
    if not joined.order_id.is_unique:
        raise ValueError("Expected exactly one row per order after joins")
    return joined


def approval_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create features available at approval, leaving outcomes out of the feature contract."""
    data = frame.copy()
    for col in TIME_FIELDS:
        if col in data:
            data[col] = pd.to_datetime(data[col], errors="coerce")
    approval = data.order_approved_at
    data["promised_days"] = (
        data.order_estimated_delivery_date.dt.normalize() - approval.dt.normalize()
    ).dt.days
    data["approval_hours"] = (approval - data.order_purchase_timestamp).dt.total_seconds() / 3600
    data["approval_hour"] = approval.dt.hour
    data["approval_weekday"] = approval.dt.day_name()
    return data


def cohort(joined: pd.DataFrame, observed_until: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Use delivered orders with valid dates and observed outcomes by the snapshot cutoff."""
    data = approval_features(joined)
    observed = data.order_status.eq("delivered") & data.order_delivered_customer_date.lt(
        observed_until
    )
    dates_ok = (
        data.order_approved_at.notna()
        & data.order_estimated_delivery_date.notna()
        & data.order_purchase_timestamp.notna()
        & data.order_delivered_customer_date.ge(data.order_approved_at)
        & data.approval_hours.ge(0)
        & data.promised_days.ge(0)
    )
    valid = observed & dates_ok
    eligible = data.loc[valid].copy()
    eligible["late"] = (
        eligible.order_delivered_customer_date.dt.normalize()
        > eligible.order_estimated_delivery_date.dt.normalize()
    ).astype("int8")
    audit = {
        "input_orders": len(data),
        "excluded_no_observed_delivery": int((~observed).sum()),
        "excluded_invalid_dates": int((observed & ~dates_ok).sum()),
        "eligible_orders": len(eligible),
    }
    return eligible.sort_values(["order_approved_at", "order_id"]), audit


def generate_fixture(directory: Path, n: int = 4500, seed: int = 22) -> None:
    """Create Olist-shaped synthetic CSVs with batch size, route and seasonal signals."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    states = np.array(["SP", "RJ", "MG", "PR", "BA", "PE"])
    start = pd.Timestamp("2017-06-01")
    approved = start + pd.to_timedelta(rng.integers(0, 446, n), unit="D")
    approved += pd.to_timedelta(rng.integers(8, 21, n), unit="h")
    destinations = rng.choice(states, n, p=[0.37, 0.17, 0.15, 0.13, 0.1, 0.08])
    seller_states = rng.choice(states, 100, p=[0.57, 0.13, 0.12, 0.08, 0.06, 0.04])
    seller = rng.integers(0, len(seller_states), n)
    cross_state = destinations != seller_states[seller]
    items = 1 + rng.poisson(0.55, n)
    promised_days = rng.integers(7, 22, n)
    transit = np.maximum(
        1,
        np.rint(
            rng.normal(6 + 4 * cross_state + 1.3 * (items - 1) + 2 * (approved.month == 11), 3.7, n)
        ),
    ).astype(int)
    purchase = approved - pd.to_timedelta(rng.integers(1, 36, n), unit="h")
    delivered = pd.Series(
        (approved + pd.to_timedelta(transit, unit="D")).normalize() + pd.Timedelta(hours=15)
    )
    canceled = rng.random(n) < 0.035
    delivered.loc[canceled] = pd.NaT
    ids = np.array([f"order-{i:05}" for i in range(n)])
    customer_ids = [f"customer-{i:05}" for i in range(n)]
    orders = pd.DataFrame(
        {
            "order_id": ids,
            "customer_id": customer_ids,
            "order_status": np.where(canceled, "canceled", "delivered"),
            "order_purchase_timestamp": purchase,
            "order_approved_at": approved,
            "order_delivered_customer_date": delivered,
            "order_estimated_delivery_date": approved.normalize()
            + pd.to_timedelta(promised_days, unit="D"),
        }
    )
    index = np.repeat(np.arange(n), items)
    line_items = pd.DataFrame(
        {
            "order_id": ids[index],
            "order_item_id": np.concatenate([np.arange(1, k + 1) for k in items]),
            "seller_id": seller[index],
            "price": rng.uniform(9, 280, len(index)).round(2),
            "freight_value": rng.uniform(6, 30, len(index)).round(2) + 8 * cross_state[index],
        }
    )
    pd.DataFrame({"customer_id": customer_ids, "customer_state": destinations}).to_csv(
        directory / TABLES["customers"][0], index=False
    )
    pd.DataFrame(
        {"seller_id": np.arange(len(seller_states)), "seller_state": seller_states}
    ).to_csv(directory / TABLES["sellers"][0], index=False)
    orders.to_csv(directory / TABLES["orders"][0], index=False)
    line_items.to_csv(directory / TABLES["order_items"][0], index=False)
