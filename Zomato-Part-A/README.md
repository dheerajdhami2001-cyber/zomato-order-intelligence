# Zomato Order Intelligence

## Part A · Data foundation and statistical audit

This repository covers Part A of the capstone. It uses fictional orders from the supplied generator. The audit checks which records are usable, creates a fixed split for later modelling and examines how delivery times vary across weather conditions and cities.

**Start with [the audit report](reports/partA_data_audit.md).** It includes the cleaning log, quality checks, city and weather comparisons, statistical tests and confidence interval.

| Raw orders | Valid orders | Training | Test |
| ---: | ---: | ---: | ---: |
| 12,400 | 11,960 | 9,568 | 2,392 |

## Reproduce the results

Use Python 3.12. Run these commands from the repository root on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=. python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

| Command | Expected result |
| --- | --- |
| `data/generate_data.py` | Eight synthetic files, including 12,400 orders with 400 duplicates. |
| `scripts/partA_clean_and_audit.py` | 11,960 cleaned orders, four split files, a Markdown report and two maximum differences below 0.000001. |

The generator uses seed 2026. The audit uses seed 42 for the stratified split and the random weather samples. Small differences in floating-point rounding can occur across machines.

## Repository guide

| Path | Purpose |
| --- | --- |
| `data/` | Original generator, its eight outputs and four derived splits. |
| `src/cleaning.py` | Ordered cleaning, validity checks, outlier flags and imputation. |
| `src/report.py` | Markdown table and report formatting. |
| `scripts/partA_clean_and_audit.py` | Runs the split, joins, independent NumPy checks, exploratory analysis and statistical tests. |
| `reports/partA_data_audit.md` | Reproducible audit results and interpretation. |
| `requirements.txt` | Pinned Python dependencies for Part A. |

## Data dictionary

### Raw orders

| Column in `orders.csv` | Meaning |
| --- | --- |
| `order_id` | Order identifier. The raw file includes duplicate rows. |
| `customer_id` | Join key for the customer table. |
| `restaurant_id` | Join key for the restaurant table. |
| `order_ts` | Local order time in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format. |
| `city` | Customer city. Raw variants include extra whitespace, case changes and Bangalore for Bengaluru. |
| `items` | Item count. A zero indicates an impossible order. |
| `order_value_inr` | Basket amount in Indian rupees, sometimes written as text such as `INR 1,240`. |
| `distance_km` | Distance from the restaurant to the customer in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Orders already assigned to the rider. |
| `weather` | Clear (`clear`), rain (`rain`), heavy rain (`heavy_rain`) or the missing-value token `NA`. |
| `payment_mode` | UPI, card, cash on delivery (`cod`) or wallet. |
| `promo_used` | 1 if a promotion was applied, 0 otherwise. |
| `delivery_time_min` | Delivery duration in minutes, the later ETA regression target. |
| `cancelled` | 1 for cancellation, 0 otherwise. The stratification variable and later classification target. |
| `refund_issued` | Post-outcome refund indicator, 1 for a refund and 0 otherwise. |

### Other generated files

| File | Data and use |
| --- | --- |
| `restaurants.csv` | Restaurant ID, cuisine, rating, average preparation minutes and price tier from 1 to 3. |
| `customers.csv` | Customer ID, city, monthly order count, average basket value in INR and shares of promotional and late-night orders. |
| `interactions.csv` | Separate rating panel with user ID, restaurant ID and a 1–5 rating. Panel user IDs have no customer-table mapping. |
| `tickets.csv` | Ticket ID, text and category for delivery delay, refund, wrong item, payment failure, food quality or account. |
| `anomaly_truth.csv` | IDs of the 120 injected abnormal baskets, reserved for later scoring. |
| `help_center.json` | 18 fictional policies, each with a document ID and text. |
| `golden_set.json` | 16 questions with the expected policy document ID for each. |

### Derived files

All four files contain the cleaned order fields and an additional binary column, `is_value_outlier`. A value of 1 means that the basket falls outside the training-set 1.5 IQR fences. Flagged baskets keep their original values.

| File | Purpose |
| --- | --- |
| `train.csv` | 80% training split with missing values retained for later fold-specific imputation. |
| `test.csv` | 20% held-out split with missing values retained. |
| `train_imputed.csv` | Training rows filled with training medians and the training weather mode. Used for descriptive statistics and tests. |
| `test_imputed.csv` | Held-out rows filled using the same training values. Excluded from the statistical analysis. |
