# Zomato Order Intelligence

The data are synthetic. The first question is how accurately we can estimate delivery time at checkout. The second is which orders warrant a confirmation call when a missed cancellation costs eight times as much as a false alarm.

| Analysis | Main result | Details |
| --- | --- | --- |
| A · Data quality | 11,960 usable orders from 12,400 raw rows | [Audit](reports/partA_data_audit.md) |
| B · Delivery time | Lasso reduced RMSE from 14.75 to 5.58 minutes. Average absolute error was 4.15 minutes. | [ETA](reports/partB_eta_model.md) |
| B · Cancellation | XGBoost at 0.57 caught 63.1% of cancellations. About one in five flagged orders actually cancelled. | [Risk](reports/partB_cancel_risk.md) |
| B · Neural network | The network cost about INR 790 more per 1,000 orders than XGBoost. | [Challenger](reports/partB_neural_challenger.md) |
| C · Customer behaviour | Three customer groups. Item-based rating RMSE improved from 1.1751 to 1.0055. | [Customer analysis](reports/partC_customer_intelligence.md) |
| D · Support | The re-ranked search put the expected policy in the first three results for 14 of 16 questions. | [Support assistant](reports/partD_support_assistant.md) |
| E · Service | Both API predictions matched offline values on five test rows. | [Release checks](docs/verification_log.md) |

## Reproduce the results

Tested with Python 3.12 on Linux x86-64 and CPU PyTorch. From the repository root, create a clean environment. On Apple Silicon, install the OpenMP runtime with `brew install libomp` and omit the Linux wheel index. Use only trusted model files. To rebuild everything from source, follow the commands in order.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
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
| Generator | Eight outputs, including 12,400 raw orders with 400 exact duplicates |
| Clean and audit | 11,960 orders and two NumPy differences below 0.000001 |
| ETA | Lasso RMSE 5.579 minutes, 62.17% below baseline |
| Cancellation | XGBoost average precision 0.3426 and INR 5,179.77 per 1,000 orders |
| Neural | Average precision 0.2851 compared with XGBoost at 0.3426 |
| Model checks | Verify 65 trials, a single final test row, model artifact and data hashes and 91 thresholds |
| Customers | Three profiles, three anomaly detectors and five recommendations for each of three users |

The generator uses seed 2026. The analysis uses seed 42. Small numerical differences are possible across CPU libraries. The reports are rebuilt by the corresponding scripts.

## Repository guide

- `data/` contains the unchanged generator, raw files and four stratified split files.
- `src/` contains cleaning, common model features, cost metrics and Markdown formatting.
- `scripts/` runs the analyses. Results go to `reports/` and trained artifacts to `models/`.
- `experiments/` stores the ETA search history and out-of-fold cancellation cost sweep.
- `tests/` checks saved predictions against the recorded results.

## Running the support assistant

The first run downloads three public checkpoints. No account or paid API is required. The code uses Transformers directly for masked mean pooling with `sentence-transformers/all-MiniLM-L6-v2` and for scoring query-policy pairs with `cross-encoder/ms-marco-MiniLM-L6-v2`. The local language model is `Qwen/Qwen2.5-0.5B-Instruct`. The code uses CPU inference, greedy ticket generation and constrained choices for security, answer selection and grading. The reported runs used local copies of these model files. To use downloaded directories offline, set `MODEL_ROOT` to their parent folder. Otherwise the standard model cache is used.

Run the following from the repository root in the same environment. The index stays local. Rebuild it after a fresh clone. Checkpoints from the model hub are outside the project.

```bash
export PYTHONPATH=.
python scripts/partD_build_index.py
python scripts/partD_triage.py
python scripts/partD_evaluate.py
python scripts/partD_guards.py
python scripts/partD_overlap.py
python scripts/partD_judge.py
python scripts/partD_report.py
python tests/support_checks.py
```

| Step | Output |
| --- | --- |
| Build index | 18 policies in a persistent cosine collection and a three-result refund query |
| Triage | Accuracy and invalid counts for each prompt on 100 sampled tickets |
| Evaluate | Four retrievers, six similarity cutoffs and 16 final responses |
| Guards | 20 injection cases, six content cases and eight masking tests |
| Overlap | Independent deterministic reference and context checks for all 16 answers |
| Judge | 16 decisions on each of five dimensions, with short evidence notes |
| Report | [Support evaluation](reports/partD_support_assistant.md) rebuilt from the results |
| Support checks | Verify the rankings, cutoff sweep, source quotations, guard tests and scores |

The `app/` package contains retrieval, local inference and ticket processing. The `guardrails/` directory contains the input and output checks. `prompts/` holds the four templates. `data/oos_questions.json` contains eight questions outside the policy corpus. The index and the ranking threshold are separate. The selected strategy and threshold are in `models/support.json`.

The supplied assistant review is AI-generated. For a new independent review, score the first eight responses against their expected policies from 1 (wrong) to 5 (fully correct). The report script reads `reports/human_ratings.csv` with columns `question_id,accuracy` in question order, numbered 1 through 8. The report distinguishes AI comparison results from human agreement.

## Serving and verification

The API uses the stored ETA and cancellation pipelines on CPU. The full assistant needs the rebuilt Chroma index and local model files. If the index is absent, the support endpoint declines policy questions. The order endpoints remain available.

```bash
export PYTHONPATH=.
python tests/api_checks.py
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --fail-demo
python mlops/drift.py
python scripts/partE_load.py
python scripts/partE_responsible.py
python tests/live_health.py
```

| Step | Expected outcome |
| --- | --- |
| API checks | Five matching predictions from both models, two validation failures and a refused injection |
| Gates | All three pass with exit status 0 |
| Failure demonstration | Exit status 1 because promo_used is constant in memory. This is intentional. Continue with the next command. |
| Drift | 414 weather rows changed and significant distance drift in the shifted copy |
| Load test | 200 requests, a rolling flag rate, three latency percentiles and 20 redacted example records |
| Responsible use | Five city comparisons, a selection ratio near 0.8005, two model cards and decision records |
| Live check | Starts Uvicorn locally, verifies HTTP 200 on /health and closes the temporary server |

### Start a local server

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use the interactive form at `/docs`. Both prediction endpoints accept the following body. Values are synthetic. The service rejects extra fields such as the outcome and refund status.

```json
{"restaurant_id": 45, "order_ts": "2026-02-16T19:00:00", "city": "Pune", "items": 3, "order_value_inr": 780, "distance_km": 4.2, "rider_load": 2, "weather": "clear", "payment_mode": "upi", "promo_used": 0}
```

| Method and path | Response |
| --- | --- |
| GET `/` and `/health` | Welcome message and health status |
| GET `/info` and `/metrics` | Model versions and features, then counters, recent flag share and service latency |
| POST `/predict/eta` | Minutes and version |
| POST `/predict/cancel-risk` | Weighted risk score, flag, cutoff and version |
| POST `/support/ask` | Answer, refusal flag, source IDs and guard decisions. Example body `{"question":"What does ZPOL-GC-04 say?"}` |

The Dockerfile uses a slim Python image and the CPU wheel index. Docker was unavailable for the recorded run, so the live smoke test used Uvicorn directly. Build and run commands for a machine with Docker are below. The container excludes the local vector store and returns the fallback for policy questions.

```bash
docker build -t order-intelligence:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 order-intelligence:1.0
```

### Implementation notes

- `app/main.py` loads the two saved predictors at startup. `mlops/` contains release checks, service metrics and drift calculations.
- [Verification log](docs/verification_log.md) records the checks, the deliberate failure and latency sample.
- [Responsible use](reports/partE_serving_and_responsible_ai.md) covers shift detection, privacy, fairness and human oversight.
- [ETA model card](docs/model_card_eta.md), [risk model card](docs/model_card_cancel_risk.md) and [decision records](docs/decisions.md) describe limitations and intervention policy.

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
