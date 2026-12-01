# Data

The source is the **Brazilian E-Commerce Public Dataset by Olist**, version 2. This project uses four CSVs from the original release.

| CSV | Rows in the benchmark inputs | Grain |
| --- | ---: | --- |
| `olist_orders_dataset.csv` | 99,441 | One row per order |
| `olist_customers_dataset.csv` | 99,441 | One row per order-specific customer ID |
| `olist_order_items_dataset.csv` | 112,650 | One row per item in an order |
| `olist_sellers_dataset.csv` | 3,095 | One row per seller |

The benchmark used the [attributed public mirror at commit 6e7f3d9](https://github.com/labzinho/dataset-olist/tree/6e7f3d9b614655007f94dda9063ac3d5fb14fed9). Each compressed input matched the Git blob ID recorded by that commit. `make download` downloads and validates the same files. Alternatively, download version 2 from the [Olist Kaggle data card](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put those four CSVs directly under `data/olist/`.

To use the Kaggle download API:

```bash
.venv/bin/python -m pip install -e '.[download]'
.venv/bin/python -m olist_delay download --from-kaggle
```

The data card lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Source CSVs and fitted models are stored locally. The repository license covers project code.
