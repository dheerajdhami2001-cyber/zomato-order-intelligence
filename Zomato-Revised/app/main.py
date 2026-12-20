"""Serve the fitted order pipelines. Only local, trusted artifacts should be loaded."""

from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from typing import Literal
from threading import Lock
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from src.features import INPUTS
from mlops.monitoring import Monitor

VERSION = "1.0.0"
ROUTES = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}
support_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.eta = joblib.load("models/eta_pipeline.joblib")
    app.state.risk = joblib.load("models/cancel_pipeline.joblib")
    app.state.threshold = json.loads(Path("models/cancel_threshold.json").read_text())[
        "threshold"
    ]
    app.state.monitor = Monitor()
    yield


app = FastAPI(title="Order Intelligence", version=VERSION, lifespan=lifespan)


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["cod", "upi", "card", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=600)


@app.middleware("http")
async def log_predictions(request: Request, call_next):
    endpoint = request.url.path
    if request.method != "POST" or endpoint not in ROUTES:
        return await call_next(request)
    start = perf_counter()
    failed = True
    try:
        response = await call_next(request)
        failed = response.status_code >= 400
        return response
    finally:
        prediction, confidence, flag = getattr(
            request.state, "summary", ("error", 0.0, None)
        )
        app.state.monitor.record(
            endpoint,
            VERSION,
            prediction,
            confidence,
            (perf_counter() - start) * 1000,
            flag=flag,
            error=failed,
        )


@app.get("/")
def home():
    return {"message": "Welcome to Order Intelligence"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        key: dict(
            model=pipe[-1].__class__.__name__,
            version=VERSION,
            features=INPUTS,
            transformed=pipe.named_steps["columns"].get_feature_names_out().tolist(),
        )
        for key, pipe in [("eta", app.state.eta), ("cancel_risk", app.state.risk)]
    }


@app.get("/metrics")
def metrics():
    return app.state.monitor.snapshot()


@app.post("/predict/eta")
def eta(order: Order, request: Request):
    frame = pd.DataFrame([order.model_dump()])
    minutes = float(app.state.eta.predict(frame)[0])
    # Regression returns a point estimate. This proxy measures whether a restaurant was seen.
    counts = app.state.eta[0].kw_args["freq_counts"]
    n = counts.get(order.restaurant_id, 0)
    request.state.summary = (minutes, n / (n + 20), None)
    return dict(eta_minutes=minutes, model_version=VERSION)


@app.post("/predict/cancel-risk")
def cancel(order: Order, request: Request):
    frame = pd.DataFrame([order.model_dump()])
    probability = float(app.state.risk.predict_proba(frame)[0, 1])
    threshold = app.state.threshold
    flag = probability >= threshold
    request.state.summary = (
        probability,
        probability if flag else 1 - probability,
        flag,
    )
    return dict(
        cancel_probability=probability,
        threshold=threshold,
        flag=flag,
        model_version=VERSION,
    )


@app.post("/support/ask")
def support(query: Question, request: Request):
    with support_lock:
        from app.support import answer

        result = answer(query.question)
    status = "refused" if result["refused"] else "answered"
    request.state.summary = (status, float(result["guards"].get("similarity", 0)), None)
    return result
