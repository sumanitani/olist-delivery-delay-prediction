# Olist Delivery Delay Prediction

Can an e-commerce operations team catch more late orders with a fixed review budget? This project joins four Olist tables in SQL, scores orders using information available at approval, and tests which ranking puts the most late orders in the weekly review queue.

## Results on the original Olist data

The benchmark started with **99,441 orders**. The chronological test included **25,492 delivered orders**, of which **1,066 arrived late**. Each method had the same **2,539 review slots** across 18 approval weeks.

| Method | Test average precision | Late orders caught | Recall at review capacity | Precision at review capacity |
| --- | ---: | ---: | ---: | ---: |
| Shortest delivery promise first | 0.104 | 218 | 20.5% | 8.6% |
| **Logistic regression, selected on validation** | 0.079 | **226** | **21.2%** | **8.9%** |
| Histogram gradient boosting | 0.082 | 241 | 22.6% | 9.5% |

The selected model caught **eight additional late orders** at the same capacity. Its recall gain was **0.75 percentage points**, with a paired week-bootstrap 95% interval of **−13.44 to +15.24 points**. The interval includes zero, and the heuristic had higher test average precision. Keep the heuristic as the operating baseline until a prospective pilot establishes consistent lift.

![Bar chart comparing the fraction of late orders caught at 10% review capacity](reports/benchmark/test_recall.png)

[Machine-readable results](reports/benchmark/results.json) · [Test results by customer state](reports/benchmark/test_by_state.csv) · [Validation design and limitations](docs/methodology.md)

## Run the project

Use Python 3.10 or later and run from the repository root.

```bash
make setup
make test
make demo
```

The offline demo generates synthetic CSVs, trains both models, writes reports, and scores a sample queue. To rerun the benchmark on the original tables:

```bash
make download
make benchmark
```

`make download` retrieves the four tables from a pinned, attributed public mirror. You can also use the original Kaggle download or supply local CSVs. [Data source and setup](data/README.md)

## Workflow

1. **Join the order tables.** Validate each primary key, aggregate order items first, then add customer and seller geography. Preserve one row per order.
2. **Set the label.** An order is late when its delivery calendar date is after the promised calendar date.
3. **Train and select.** Fit logistic regression and histogram gradient boosting on earlier orders. Compare both with a short-promise heuristic. Select by recall at capacity on validation.
4. **Lock the holdout.** Test on orders approved from May to August 2018 using outcomes observed before September 1. Report rank metrics, workload and variation by destination state.
5. **Score a batch.** Load the selected local artifact and assign up to 10% of each supplied approval week's orders to the review queue.

```bash
.venv/bin/python -m olist_delay score \
  --input artifacts/example_orders.csv \
  --artifact artifacts/demo.joblib \
  --output reports/local/demo/review_queue.csv
```

Run the offline demo first to create those example inputs. Use `artifacts/olist.joblib` with your own approval-time feature CSV to score with the real-data model. [Input format](docs/methodology.md#batch-scoring-input)

## Repository contents

| Path | Purpose |
| --- | --- |
| `src/olist_delay/features.sql` | Order-level aggregation and dimension joins |
| `src/olist_delay/model.py` | Temporal splits, baselines, model selection and capacity metrics |
| `tests/` | Join grain, date semantics, outcome maturity and queue budget checks |
| `reports/benchmark/` | Versioned aggregate results from the original data |
| `reports/local/` | Regenerated results, synthetic demo outputs and private score files |

Suman Itani · Physics PhD candidate, University of New Hampshire
