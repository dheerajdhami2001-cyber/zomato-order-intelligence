# Zomato Order Intelligence

At 7:15 pm, a customer in Pune placed a ₹1,353 order for six items. The restaurant was 10.66 km away, it was raining heavily, and the customer chose cash on delivery. How long should the app say the order will take? Should anyone call to confirm it?

This project uses synthetic food delivery data to answer both questions at checkout. It also looks at unusual baskets, restaurant recommendations and the policy questions customers ask when an order goes wrong. All orders and policies are fictional.

## One order through the API

Order `107570` comes from the test set. The delivery model estimated **95.68 minutes**. The cancellation model gave it a score of **0.944**, above the 0.57 cutoff. Distance, heavy rain and cash on delivery all pushed the score up.

The order was cancelled. That makes it a useful example of a correct flag, but the team would still have to use these alerts carefully. Across the test set, only 99 of 461 flagged orders were cancelled. A message is a reasonable first step for most of those customers.

[Run this example](tests/checkout_example.py) with the saved models or use the request below with either prediction endpoint.

```json
{
  "restaurant_id": 184,
  "order_ts": "2026-03-02T19:15:00",
  "city": "Pune",
  "items": 6,
  "order_value_inr": 1353,
  "distance_km": 10.66,
  "rider_load": 3,
  "weather": "heavy_rain",
  "payment_mode": "cod",
  "promo_used": 0
}
```

## Results worth a closer look

| Report | Finding |
| --- | --- |
| [A. Order audit](reports/partA_data_audit.md) | After removing 400 duplicates and 40 impossible orders, 11,960 remained. In all five cities, deliveries in heavy rain averaged over an hour. |
| [B1. Delivery time](reports/partB_eta_model.md) | Lasso missed by 4.15 minutes on average. RMSE was 4.94 minutes when distance was known and 14.18 when it was missing. |
| [B2. Cancellation risk](reports/partB_cancel_risk.md) | Moving the cutoff from 0.50 to 0.57 avoided 147 false alarms at the cost of 12 more missed cancellations. |
| [B3. Neural network](reports/partB_neural_challenger.md) | XGBoost caught 20 more cancellations than the network and cost about ₹790 less per 1,000 orders under the assumed prices. |
| [C. Customer behaviour](reports/partC_customer_intelligence.md) | The customers who ordered most often and the customers who spent most per order fell into different groups. |
| [D. Customer support](reports/partD_support_assistant.md) | Search put the right policy in the first three results 14 times. Only 11 of the 16 final replies quoted the expected policy. |
| [E. Service checks](reports/partE_serving_and_responsible_ai.md) | The API matched the offline predictions. The ratio between the lowest and highest city flag rates was 0.8005, just above the review threshold. |

## Run the project

Use Python 3.12 and run the commands from the repository root. The recorded run used Linux x86-64 and CPU PyTorch. On Apple Silicon, install OpenMP with `brew install libomp` and omit the extra CPU index in the install command.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
```

### Try the saved models

Only load model files you trust. These commands reproduce the Pune example and start the local service. Stop the server with Ctrl+C before running the remaining checks.

```bash
python tests/checkout_example.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` on the local server to try a request. The order endpoints use the saved models immediately. The policy endpoint declines questions until its local search index is built.

| Request | What it returns |
| --- | --- |
| GET `/` and `/health` | Welcome message and service status |
| GET `/info` and `/metrics` | Model versions, inputs, request counts, recent flag rate and latency |
| POST `/predict/eta` | Estimated minutes and model version |
| POST `/predict/cancel-risk` | Risk score, cutoff, flag and model version. Class weighting affects the score, so 0.944 should not be read as a 94.4% chance. |
| POST `/support/ask` | Answer, source IDs, refusal status and safety checks. Try `{"question":"What does ZPOL-GC-04 say?"}` |

### Rebuild the analysis

Run the three sections below in order to regenerate the data, models and reports. The data generator uses seed 2026. The analysis uses seed 42. Small numerical differences are possible across machines.

#### 1. Orders, models and customers

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python tests/model_checks.py
python scripts/partC_customers.py
```

| Step | Expected result |
| --- | --- |
| Generate data | Eight files and 12,400 raw orders |
| Clean and audit | 9,568 training orders and 2,392 test orders. NumPy and pandas agree within 0.000001. |
| Estimate delivery time | Test RMSE 5.579 minutes, down 62.17% from the baseline |
| Estimate cancellation risk | Average precision 0.3426 and a cost of ₹5,179.77 per 1,000 orders |
| Train the network | Average precision 0.2851. The saved weights reproduce the validation scores. |
| Check the models | 65 ETA trials, one final test row and 91 possible cutoffs |
| Analyse customers | Three segments, three anomaly detectors and a reduction in rating RMSE from 1.1751 to 1.0055 |

#### 2. Support assistant

The first run downloads three public models if they are missing from the local cache. No paid API is needed. For an offline run, set `MODEL_ROOT` to the parent directory of the three downloaded model folders. The saved results used local copies.

| Model | Purpose |
| --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | Encode questions and policies for cosine search in Chroma |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | Reorder the ten best combined search results |
| `Qwen/Qwen2.5-0.5B-Instruct` | Route tickets, check requests, select a policy or decline, and score answers |

```bash
python scripts/partD_build_index.py
python scripts/partD_triage.py
python scripts/partD_evaluate.py
python scripts/partD_guards.py
python scripts/partD_overlap.py
python scripts/partD_judge.py
python scripts/partD_report.py
python tests/support_checks.py
```

| Step | Expected result |
| --- | --- |
| Build index | 18 policies, with three results for the refund query |
| Route tickets | 56 of 100 correct without examples and 58 with examples |
| Evaluate retrieval | Four search methods, six cutoffs and 16 replies |
| Check safeguards | 20 injection tests, six content decisions and eight masking tests |
| Check word overlap | A second set of scores for the 16 replies |
| Run the judge | 80 scores across five dimensions |
| Write the report | Results for 100 tickets, 16 policy questions and eight questions outside the policies |
| Verify results | Checks the rankings, cutoffs, quotations, safety tests and score ranges |

The [support report](reports/partD_support_assistant.md) includes the actual replies. They matter because the local judge gave the same accuracy score to every answer. Its comparison with the automated review is separate from human evaluation.

#### 3. API and monitoring

```bash
python tests/api_checks.py
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --fail-demo
python mlops/drift.py
python scripts/partE_load.py
python scripts/partE_responsible.py
python tests/live_health.py
```

The third command deliberately returns status 1. It changes a copy of the training data in memory. Continue with the drift test after seeing the failure.

| Step | Expected result |
| --- | --- |
| API checks | Five matching orders, two HTTP 422 responses and a refused injection |
| Release checks | All three checks pass with status 0 |
| Negative control | The data check flags a constant `promo_used` column |
| Drift | Changing 414 weather values and adding 4 km to recorded distances triggers both alerts |
| Load test | 200 requests, three latency percentiles and 20 example log entries |
| Responsible use | Five city comparisons, a privacy table, two model cards and a contact policy |
| Health check | Uvicorn starts, returns HTTP 200 on `/health` and shuts down |

Docker was unavailable for the recorded run. The [verification log](docs/verification_log.md) contains the local Uvicorn result. To build the image where Docker is installed, use the commands below. The image excludes the local policy index, so the support endpoint falls back to a refusal.

```bash
docker build -t order-intelligence:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 order-intelligence:1.0
```

## Where to find the work

| Directory | Contents |
| --- | --- |
| `data/` | Generator, original data, cleaned splits and eight out-of-scope questions |
| `src/` and `scripts/` | Shared functions and the scripts that reproduce each analysis |
| `models/` and `experiments/` | Saved predictors, thresholds, [ETA runs](experiments/experiment_log.csv) and [cancellation costs](experiments/thresholds.csv) |
| `app/`, `prompts/` and `guardrails/` | API, local language model, policy search, prompts and safety checks |
| `mlops/` and `tests/` | Release checks, monitoring, drift calculations and tests |
| `reports/` and `docs/` | Analysis, [ETA model card](docs/model_card_eta.md), [risk model card](docs/model_card_cancel_risk.md), [decisions](docs/decisions.md) and verification output |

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
