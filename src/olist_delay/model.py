"""Temporal model selection, weekly operating policy and uncertainty."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC


@dataclass(frozen=True)
class Cutoffs:
    validation_start: pd.Timestamp = pd.Timestamp("2018-02-01")
    test_start: pd.Timestamp = pd.Timestamp("2018-05-01")
    observed_until: pd.Timestamp = pd.Timestamp("2018-09-01")

    def __post_init__(self) -> None:
        if not self.validation_start < self.test_start < self.observed_until:
            raise ValueError("Expected validation start < test start < observation cutoff")


def time_splits(data: pd.DataFrame, cutoffs: Cutoffs) -> dict[str, pd.DataFrame]:
    """Allow prior partitions to use labels only after delivery happened."""
    a = data.order_approved_at
    d = data.order_delivered_customer_date
    return {
        "train": data.loc[a.lt(cutoffs.validation_start) & d.lt(cutoffs.validation_start)],
        "validation": data.loc[
            a.ge(cutoffs.validation_start) & a.lt(cutoffs.test_start) & d.lt(cutoffs.test_start)
        ],
        "test": data.loc[a.ge(cutoffs.test_start) & a.lt(cutoffs.observed_until)],
    }


def capacity_flags(frame: pd.DataFrame, scores: np.ndarray, fraction: float) -> np.ndarray:
    """Flag up to the supplied fraction of eligible orders in each approval week."""
    if not 0 < fraction <= 1:
        raise ValueError("Review fraction must be in (0, 1]")
    if len(frame) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per order")
    weeks = frame.order_approved_at.dt.to_period("W-SUN")
    candidates = pd.DataFrame(
        {"week": weeks.to_numpy(), "score": scores, "order_id": frame.order_id.to_numpy()}
    )
    ranked = candidates.sort_values(["week", "score", "order_id"], ascending=[True, False, True])
    by_week = ranked.groupby("week", sort=False)
    selected = ranked.index[
        by_week.cumcount() < (by_week.score.transform("size") * fraction).astype(int)
    ]
    flags = np.zeros(len(frame), dtype=bool)
    flags[selected] = True
    return flags


def train_models(train: pd.DataFrame) -> dict:
    """Fit both preprocessing pipelines entirely on training orders."""
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    preprocess = ColumnTransformer(
        [
            ("num", numeric, list(NUMERIC)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
        ]
    )
    logistic = make_pipeline(preprocess, LogisticRegression(max_iter=600, random_state=22))
    boost_preprocess = ColumnTransformer(
        [
            ("num", "passthrough", list(NUMERIC)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
        ]
    )
    boost = make_pipeline(
        boost_preprocess,
        HistGradientBoostingClassifier(
            max_iter=150,
            max_leaf_nodes=15,
            l2_regularization=1.5,
            early_stopping=False,
            random_state=22,
        ),
    )
    return {
        name: model.fit(train[list(FEATURES)], train.late)
        for name, model in {"logistic": logistic, "hist_gradient_boosting": boost}.items()
    }


def score_all(models: dict, part: pd.DataFrame) -> dict[str, np.ndarray]:
    scores = {"shortest_promise": -part.promised_days.to_numpy(dtype=float)}
    scores.update(
        {name: model.predict_proba(part[list(FEATURES)])[:, 1] for name, model in models.items()}
    )
    return scores


def summarize(part: pd.DataFrame, scores: np.ndarray, flags: np.ndarray, probability: bool) -> dict:
    late = part.late.to_numpy(dtype=bool)
    captured = int(np.sum(flags & late))
    return {
        "average_precision": float(average_precision_score(late, scores)),
        "roc_auc": float(roc_auc_score(late, scores)),
        "brier": float(brier_score_loss(late, scores)) if probability else None,
        "orders_flagged": int(flags.sum()),
        "late_orders_flagged": captured,
        "recall_at_capacity": captured / int(late.sum()),
        "precision_at_capacity": captured / int(flags.sum()) if flags.any() else None,
    }


def paired_week_interval(
    part: pd.DataFrame, a: np.ndarray, b: np.ndarray, draws: int = 2000
) -> dict:
    """Bootstrap paired weeks and recompute the recall difference on each draw."""
    late = part.late.to_numpy()
    counts = (
        pd.DataFrame(
            {
                "week": part.order_approved_at.dt.to_period("W-SUN").to_numpy(),
                "late": late,
                "difference": late * (a.astype(int) - b.astype(int)),
            }
        )
        .groupby("week")[["late", "difference"]]
        .sum()
        .to_numpy()
    )
    if len(counts) < 2:
        return {
            "estimate": float(counts[:, 1].sum() / counts[:, 0].sum()),
            "ci95": None,
            "weeks": len(counts),
        }
    rng = np.random.default_rng(22)
    draws_array = counts[rng.integers(0, len(counts), size=(draws, len(counts)))].sum(axis=1)
    draws_array = draws_array[draws_array[:, 0] > 0]
    values = draws_array[:, 1] / draws_array[:, 0]
    return {
        "estimate": float(counts[:, 1].sum() / counts[:, 0].sum()),
        "ci95": [float(v) for v in np.percentile(values, [2.5, 97.5])],
        "weeks": len(counts),
    }


def experiment(
    data: pd.DataFrame, cutoffs: Cutoffs, fraction: float
) -> tuple[dict, dict, pd.DataFrame]:
    """Select a model on validation and compare all methods on the locked test period."""
    parts = time_splits(data, cutoffs)
    for name, part in parts.items():
        if part.late.nunique() != 2:
            raise ValueError(
                f"{name} needs observed on-time and late orders. Check dates and source CSVs."
            )
    models = train_models(parts["train"])
    summaries = {}
    flags = {}
    for name in ("validation", "test"):
        part = parts[name]
        scores = score_all(models, part)
        flags[name] = {method: capacity_flags(part, s, fraction) for method, s in scores.items()}
        summaries[name] = {
            method: summarize(part, s, flags[name][method], method in models)
            for method, s in scores.items()
        }
    selected = max(
        summaries["validation"],
        key=lambda key: (
            summaries["validation"][key]["recall_at_capacity"],
            summaries["validation"][key]["average_precision"],
        ),
    )
    # The baseline also participates in model selection so we can retain it if ML adds no lift.
    test = parts["test"]
    buckets = test[["customer_state", "late"]].assign(
        flagged=flags["test"][selected].astype("int8"),
        captured=(test.late.to_numpy() * flags["test"][selected]).astype("int8"),
    )
    group = buckets.groupby("customer_state", as_index=False).agg(
        orders=("late", "size"),
        late_orders=("late", "sum"),
        flagged=("flagged", "sum"),
        captured=("captured", "sum"),
    )
    group["recall"] = group.captured / group.late_orders.replace(0, np.nan)
    report = {
        "splits": {
            name: {
                "orders": len(part),
                "late_orders": int(part.late.sum()),
                "late_rate": float(part.late.mean()),
            }
            for name, part in parts.items()
        },
        "cutoffs": {key: value.date().isoformat() for key, value in vars(cutoffs).items()},
        "review_fraction": fraction,
        "selected_on_validation": selected,
        "validation": summaries["validation"],
        "test": summaries["test"],
        "paired_test_recall_vs_shortest_promise": paired_week_interval(
            test, flags["test"][selected], flags["test"]["shortest_promise"]
        ),
    }
    return (
        report,
        {"name": selected, "model": models.get(selected), "review_fraction": fraction},
        group,
    )
