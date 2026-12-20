"""Run the README example against the API and the original test row."""

import json
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.features import INPUTS

row = pd.read_csv("data/test.csv").set_index("order_id").loc[107570]
payload = row[INPUTS].to_dict()
payload["rider_load"] = int(payload["rider_load"])
payload["order_ts"] = pd.Timestamp(payload["order_ts"]).isoformat()
example = Path("README.md").read_text().split("```json\n", 1)[1].split("```", 1)[0]
assert payload == json.loads(example)
with TestClient(app) as client:
    eta = client.post("/predict/eta", json=payload)
    cancel = client.post("/predict/cancel-risk", json=payload)
    assert eta.status_code == cancel.status_code == 200
    risk = cancel.json()
    print(
        f"Order {row.name}: ETA {eta.json()['eta_minutes']:.2f} minutes, risk score {risk['cancel_probability']:.3f}, cutoff {risk['threshold']:.2f}, flagged {risk['flag']}."
    )
    print("Recorded cancellation:", bool(row.cancelled))
