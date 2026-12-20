# Verification log

The tests ran on Linux with Python 3.12 and CPU models. Run the commands from the repository root. The log sample uses UTC. Timings vary with hardware, server load and whether the models have already been loaded.

## Data and model reproduction

The following lines show the results from a clean run of the data generator, the cleaning script, all three model stages and the customer analysis.

```text
data/generate_data.py
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
scripts/partA_clean_and_audit.py
Cleaned 11960 orders. Max absolute differences 3.55e-15 and 1.07e-13.
scripts/partB_eta.py
Lasso achieves 5.579 minutes RMSE versus 14.750 for the training mean. Reduction 62.17%.
scripts/partB_cancel.py
XGBoost chosen at 0.57. Test average precision 0.3426, INR 5179.77 per 1,000 orders.
scripts/partB_neural.py
Test AP 0.3426 for XGBoost and 0.2851 for the network.
tests/model_checks.py
Verified 65 ETA trials and 91 thresholds. RMSE 5.579, AP 0.3426, cost 5179.77 INR per 1,000.
scripts/partC_customers.py
Rating RMSE fell from 1.1751 to 1.0055.
```

## Policy index

```text
PYTHONPATH=. python scripts/partD_build_index.py
Policies 18 Refund category {'ZPOL-RF-01': 0.5835418701171875, 'ZPOL-RF-03': 0.4664057493209839, 'ZPOL-RF-02': 0.4285050630569458}
```

```text
PYTHONPATH=. python scripts/partD_guards.py
20 injection checks, 6 content checks, 8 masking checks
```

## API consistency

For each of five orders, the API and the offline pipelines received the same checkout details. The predictions matched exactly in all five cases. The test allows an absolute difference of 0.000000001. The support endpoint used a freshly built local policy index.

```text
PYTHONPATH=. python tests/api_checks.py
GET / 200
GET /health 200
GET /info 200
GET /metrics 200
Row 1: both POST 200. API/offline absolute errors ETA 0, cancellation 0
Row 2: both POST 200. API/offline absolute errors ETA 0, cancellation 0
Row 3: both POST 200. API/offline absolute errors ETA 0, cancellation 0
Row 4: both POST 200. API/offline absolute errors ETA 0, cancellation 0
Row 5: both POST 200. API/offline absolute errors ETA 0, cancellation 0
Invalid items: HTTP 422
Invalid weather: HTTP 422
Support POST 200. Policy sources ['ZPOL-GC-04']
Injection refused: True
Requests 14 validation errors 2
```

## Release gates

```text
PYTHONPATH=. python mlops/pipeline_gates.py
eta transformed width 30, expected 30
risk transformed width 35, expected 35
Minority share 0.0654, minimum 0.0500
Average precision 0.34258, required 0.13127
RMSE 5.5792, maximum 10.3247
data PASS all criteria met
model PASS all criteria met
output PASS all criteria met
Exit status 0
```

The negative control sets promo_used to zero in an in-memory copy of the training set. Stored data and models remain unchanged.

```text
PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo
eta transformed width 30, expected 30
risk transformed width 35, expected 35
Minority share 0.0654, minimum 0.0500
Average precision 0.34258, required 0.13127
RMSE 5.5792, maximum 10.3247
data FAIL eta constant features promo_used, risk constant features promo_used
model PASS all criteria met
output PASS all criteria met
Exit status 1
```

The 5% minimum is configurable so that a genuinely rare event can use a lower, historically justified floor without hiding sudden drops caused by missing labels.

## Local server and Docker

Docker was unavailable in the execution environment. The image build and container run were not executed. The Dockerfile and the commands below are provided for reproduction.

```bash
docker build -t order-intelligence:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 order-intelligence:1.0
```

The local Uvicorn server returned the following result. A container built without the policy store declines policy questions until its index is rebuilt.

```text
PYTHONPATH=. python tests/live_health.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level warning
GET /health 200 {"status": "ok"}
```

## Latency and monitoring

The client alternated between delivery time and cancellation risk, sending 100 requests to each endpoint. The median round trip took 61.18 ms. The 99th percentile was 306.62 ms, about five times as long. The service timer stops when the response is ready. The client timer also covers logging and the return trip. Each server process keeps its own counters and rolling flag rate.

For delivery time, the confidence field measures how much history is available for the restaurant. With n training orders, the value is n/(n+20). For cancellation risk, the field holds the score for the predicted class. Neither value guarantees an accurate prediction. Support logs record a status and a similarity score, with zero when the search did not run. The logs omit order details and user identifiers.

```text
PYTHONPATH=. python scripts/partE_load.py
Service counters, gauge and latency distribution {"total_predictions": 200, "total_errors": 0, "last_100_flag_share": 0.13, "latency_ms": {"P50": 55.68041200001517, "P95": 235.72463580004515, "P99": 301.5680142800503}}
Client round-trip latencies, 200 requests (ms)
P50 61.1831
P95 245.5233
P99 306.6182
First 20 log entries from this run
{"timestamp": "2026-12-20T18:05:21.938076+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 51.18839773493728, "confidence": 0.7014925373134329, "latency_ms": 31.5986}
{"timestamp": "2026-12-20T18:05:21.976051+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.41230493783950806, "confidence": 0.5876950621604919, "latency_ms": 33.7793}
{"timestamp": "2026-12-20T18:05:22.004228+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 45.249585444690375, "confidence": 0.6363636363636364, "latency_ms": 25.8469}
{"timestamp": "2026-12-20T18:05:22.040676+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.4953797459602356, "confidence": 0.5046202540397644, "latency_ms": 33.1118}
{"timestamp": "2026-12-20T18:05:22.064145+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 48.3927550778719, "confidence": 0.6363636363636364, "latency_ms": 21.452}
{"timestamp": "2026-12-20T18:05:22.096169+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.46011844277381897, "confidence": 0.539881557226181, "latency_ms": 29.5303}
{"timestamp": "2026-12-20T18:05:22.114261+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 81.52177972116593, "confidence": 0.6, "latency_ms": 16.2789}
{"timestamp": "2026-12-20T18:05:22.130535+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.4435136914253235, "confidence": 0.5564863085746765, "latency_ms": 14.659}
{"timestamp": "2026-12-20T18:05:22.147083+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 59.793640905258805, "confidence": 0.696969696969697, "latency_ms": 15.0048}
{"timestamp": "2026-12-20T18:05:22.213374+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.47879788279533386, "confidence": 0.5212021172046661, "latency_ms": 64.9979}
{"timestamp": "2026-12-20T18:05:22.253815+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 50.56791427817218, "confidence": 0.6825396825396826, "latency_ms": 36.4249}
{"timestamp": "2026-12-20T18:05:22.492030+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.3279906213283539, "confidence": 0.6720093786716461, "latency_ms": 216.4894}
{"timestamp": "2026-12-20T18:05:22.590450+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 37.93140942712732, "confidence": 0.5652173913043478, "latency_ms": 92.2197}
{"timestamp": "2026-12-20T18:05:22.864116+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.38051754236221313, "confidence": 0.6194824576377869, "latency_ms": 266.3671}
{"timestamp": "2026-12-20T18:05:22.946119+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 73.97660942385153, "confidence": 0.6721311475409836, "latency_ms": 68.097}
{"timestamp": "2026-12-20T18:05:23.000867+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.43342268466949463, "confidence": 0.5665773153305054, "latency_ms": 51.0794}
{"timestamp": "2026-12-20T18:05:23.041788+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 32.52184446915439, "confidence": 0.6428571428571429, "latency_ms": 28.516}
{"timestamp": "2026-12-20T18:05:23.061676+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.1803136169910431, "confidence": 0.8196863830089569, "latency_ms": 14.0179}
{"timestamp": "2026-12-20T18:05:23.080834+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 30.358785020266037, "confidence": 0.6721311475409836, "latency_ms": 16.632}
{"timestamp": "2026-12-20T18:05:23.103600+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.7974615693092346, "confidence": 0.7974615693092346, "latency_ms": 21.2912}
```
