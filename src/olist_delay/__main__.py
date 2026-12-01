"""Download, evaluate, and score orders from the command line."""
import argparse
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import FEATURES, approval_features, cohort, download, generate_fixture, ingest
from .model import Cutoffs, capacity_flags, experiment

ROOT = Path.cwd()


def render(report: dict, output: Path) -> None:
    test = report["test"]
    selected = report["selected_on_validation"]
    headers = {
        "logistic": "Logistic regression",
        "hist_gradient_boosting": "Histogram gradient boosting",
        "shortest_promise": "Shortest promise first",
    }
    methods = list(test)
    values = [test[m]["recall_at_capacity"] * 100 for m in methods]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    bars = ax.barh(
        [headers[m] for m in methods],
        values,
        color=["#087777" if m == selected else "#aac3d1" for m in methods],
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xlim(0, max(values) * 1.23 + 3)
    ax.invert_yaxis()
    ax.set_xlabel("Share of late orders caught (%)")
    ax.set_title(f"{report['source']} | {report['review_fraction']:.0%} weekly review capacity")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output / "test_recall.png", dpi=150)
    plt.close(fig)


def run(
    directory: Path, output: Path, artifact: Path, source: str, cutoffs: Cutoffs, fraction: float
) -> None:
    if source == "synthetic demo":
        generate_fixture(directory)
    data, audit = cohort(ingest(directory), cutoffs.observed_until)
    report, bundle, group = experiment(data, cutoffs, fraction)
    report = {"source": source, "cohort_audit": audit, **report}
    output.mkdir(parents=True, exist_ok=True)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    group.fillna("").to_csv(output / "test_by_state.csv", index=False)
    render(report, output)
    bundle["source"] = source
    joblib.dump(bundle, artifact)
    if source == "synthetic demo":
        example = data.loc[
            data.order_approved_at.ge(cutoffs.test_start),
            [
                "order_id",
                "customer_state",
                "item_count",
                "seller_count",
                "basket_price",
                "freight_value",
                "same_state_share",
                "order_purchase_timestamp",
                "order_approved_at",
                "order_estimated_delivery_date",
            ],
        ].iloc[:120]
        example.to_csv(artifact.parent / "example_orders.csv", index=False)
    print(json.dumps(report, indent=2))


def score(incoming: Path, artifact: Path, output: Path) -> None:
    bundle = joblib.load(artifact)
    raw = pd.read_csv(incoming)
    required = {
        "order_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
        "item_count",
        "seller_count",
        "basket_price",
        "freight_value",
        "same_state_share",
        "customer_state",
    }
    absent = required - set(raw.columns)
    if absent:
        raise ValueError(f"Missing input columns: {', '.join(sorted(absent))}")
    if raw.empty or raw.order_id.isna().any() or not raw.order_id.is_unique:
        raise ValueError("Supply one row per order with a unique nonempty order_id")
    data = approval_features(raw)
    if not (data.approval_hours.ge(0) & data.promised_days.ge(0)).all():
        raise ValueError(
            "Each order needs valid, ordered purchase, approval and promise timestamps"
        )
    data["customer_state"] = data.customer_state.fillna("UNKNOWN")
    if bundle["model"] is None:
        scores = -data.promised_days.to_numpy(dtype=float)
    else:
        scores = bundle["model"].predict_proba(data[list(FEATURES)])[:, 1]
    result = data[["order_id", "order_approved_at"]].assign(
        model=bundle["name"],
        model_source=bundle["source"],
        risk_score=scores,
        flagged_for_review=capacity_flags(data, np.asarray(scores), bundle["review_fraction"]),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Scored {len(result)} orders. Review queue: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="command", required=True)
    acquire = tasks.add_parser("download")
    acquire.add_argument("--data", type=Path, default=ROOT / "data/olist")
    acquire.add_argument(
        "--from-kaggle", action="store_true", help="use Kaggle instead of the mirror"
    )
    for command in ("demo", "benchmark"):
        sub = tasks.add_parser(command)
        demo = command == "demo"
        sub.add_argument(
            "--data", type=Path, default=ROOT / ("data/demo" if demo else "data/olist")
        )
        sub.add_argument(
            "--output",
            type=Path,
            default=ROOT / ("reports/local/demo" if demo else "reports/local/olist"),
        )
        sub.add_argument(
            "--artifact",
            type=Path,
            default=ROOT / ("artifacts/demo.joblib" if demo else "artifacts/olist.joblib"),
        )
        sub.add_argument("--validation-start", default="2018-02-01")
        sub.add_argument("--test-start", default="2018-05-01")
        sub.add_argument("--observed-until", default="2018-09-01")
        sub.add_argument("--review-fraction", type=float, default=0.10)
    predict = tasks.add_parser("score")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "download":
            download(args.data, args.from_kaggle)
        elif args.command == "score":
            score(args.input, args.artifact, args.output)
        else:
            cutoffs = Cutoffs(
                *(
                    pd.Timestamp(value)
                    for value in (args.validation_start, args.test_start, args.observed_until)
                )
            )
            source = "synthetic demo" if args.command == "demo" else "Olist CSV files"
            run(args.data, args.output, args.artifact, source, cutoffs, args.review_fraction)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
