import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.features import INPUTS

data = pd.read_csv("data/test.csv")[INPUTS].dropna().sample(200, random_state=42).copy()
data["rider_load"] = data.rider_load.astype(int)
times = []
flags = []
with TestClient(app) as client:
    for i, row in enumerate(data.to_dict("records")):
        endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        start = perf_counter()
        response = client.post(endpoint, json=row)
        times.append((perf_counter() - start) * 1000)
        assert response.status_code == 200
        if i % 2:
            flags.append(response.json()["flag"])
    stats = client.get("/metrics").json()
    assert stats["total_predictions"] == 200 and stats["total_errors"] == 0
    assert abs(stats["last_100_flag_share"] - np.mean(flags)) < 1e-12
    print("Service counters, gauge and latency distribution", json.dumps(stats))
    print("Client round-trip latencies, 200 requests (ms)")
    for p in (50, 95, 99):
        print(f"P{p} {np.percentile(times,p):.4f}")
    lines = Path("logs/predictions.jsonl").read_text().splitlines()[-200:]
    assert len(lines) == 200
    for line in lines:
        assert set(json.loads(line)) == {
            "timestamp",
            "model_version",
            "endpoint",
            "prediction",
            "confidence",
            "latency_ms",
        }
    print("First 20 log entries from this run")
    print("\n".join(lines[:20]))
