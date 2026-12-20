"""Aggregate per-process metrics. Only numerical predictions or status labels are logged."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import numpy as np


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.total = self.errors = 0
        self.flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)
        self.file = Path("logs/predictions.jsonl")
        self.file.parent.mkdir(exist_ok=True)

    def record(
        self, endpoint, version, prediction, confidence, elapsed, flag=None, error=False
    ):
        event = dict(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_version=version,
            endpoint=endpoint,
            prediction=prediction,
            confidence=confidence,
            latency_ms=round(elapsed, 4),
        )
        with self.lock:
            self.total += 1
            self.errors += int(error)
            if flag is not None:
                self.flags.append(int(flag))
            self.latencies.append(elapsed)
            with self.file.open("a") as handle:
                handle.write(json.dumps(event, allow_nan=False) + "\n")

    def snapshot(self):
        with self.lock:
            p = (
                np.percentile(self.latencies, [50, 95, 99]).tolist()
                if self.latencies
                else [0] * 3
            )
            return dict(
                total_predictions=self.total,
                total_errors=self.errors,
                last_100_flag_share=sum(self.flags) / max(1, len(self.flags)),
                latency_ms=dict(zip(["P50", "P95", "P99"], p)),
            )
