# Olist benchmark methodology

## Decision and data contract

At approval time, score how likely an order is to arrive after the promised calendar day. Rank scores within each approval week and allocate `floor(0.10 × eligible order count)` slots. The benchmark measures how well the queue identifies known late deliveries. It does not estimate whether intervention prevents delays.

The model uses item count, distinct seller count, item value, freight amount, share of items fulfilled by an in-state seller, destination state, time from purchase to approval, day and hour of approval, and promised lead days. It assumes the order-item values and delivery promise in the historical snapshot reflect the values at approval. Olist supplies one snapshot, so changes to those fields after approval cannot be reconstructed. Review text, carrier handoff, final status, actual delivery and order IDs are excluded from model fitting. Order IDs break score ties only.

A completed order gets label 1 if the recorded customer delivery calendar date is later than the estimated calendar date. Orders without a completed delivery by September 1 and orders with invalid timestamps are outside the scored cohort. The experiment is conditional on eventual observed delivery. A prospective deployment would need an explicit outcome policy for cancellations and orders still in transit.

## Time split and model selection

| Window | Order approval time | Outcomes available for use |
| --- | --- | --- |
| Training | Before February 1, 2018 | Delivery recorded before February 1 |
| Validation | February 1 through April 30, 2018 | Delivery recorded before May 1 |
| Test | May 1 through August 31, 2018 | Delivery recorded before September 1 |

Training and validation exclude orders whose outcomes had not matured at their boundary. Fit preprocessing only on the training window. Select the highest validation recall at capacity, with average precision as the tiebreaker, then evaluate each method on the same locked test period.

Training uses median imputation and standardized continuous features for logistic regression. The boosting pipeline uses native missing-value handling for numeric inputs. Both encode categorical values using training data and accept unseen categories at scoring time. The baseline ranks orders with the shortest promise first.

## Evidence and trade-offs

The validation late rate was 11.88%, compared with 4.18% in the test window. On validation, the selected model caught 472 late orders compared with 68 for the heuristic. On the test, it caught 226 compared with 218. These differences show why an impressive validation result alone is insufficient for a decision.

The paired confidence interval resamples approval weeks and recalculates the recall difference with both rules applied to the same resampled orders. The test has 18 weekly blocks, so the interval gives limited precision. The destination-state breakdown is descriptive. Small state groups can yield volatile recall.

The capacity simulation ranks a complete approval-week batch, so it approximates retrospective review allocation. An operation that must act immediately at approval would need a streaming budget rule or a shorter batch window. A prospective pilot should track recall at capacity, review precision, calibration by week and the effect of intervention under a controlled design.

## Batch scoring input

Supply one row per order and use the timestamps as recorded in the business system.

| Columns | Meaning |
| --- | --- |
| `order_id` | Unique order identifier |
| `order_purchase_timestamp`, `order_approved_at`, `order_estimated_delivery_date` | Purchase, approval and promised-delivery timestamps |
| `item_count`, `seller_count` | Number of order lines and distinct sellers |
| `basket_price`, `freight_value` | Order-level totals from the item table |
| `same_state_share`, `customer_state` | Share of lines with known origin in the destination state and the destination-state code |

The output contains the risk score and a Boolean review flag. Only load model artifacts produced by your own benchmark run. The benchmark reports were recorded with Python 3.12.2, pandas 2.1.4 and scikit-learn 1.3.0.
