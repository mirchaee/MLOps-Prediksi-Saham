"""Expose Prometheus metrics alongside the MLflow model scoring API."""

from functools import wraps
from math import isfinite
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import Request, Response
from mlflow.pyfunc import load_model
from mlflow.pyfunc.scoring_server import init
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    ProcessCollector,
    generate_latest,
)

registry = CollectorRegistry()
ProcessCollector(registry=registry)

inference_requests = Counter(
    "bbca_inference_requests",
    "Number of POST requests to the MLflow inference endpoint.",
    ["status"],
    registry=registry,
)
inference_requests.labels(status="200")

inference_duration = Histogram(
    "bbca_inference_request_duration_seconds",
    "Time from receipt of an inference request until response headers are ready.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2.5, 5),
    registry=registry,
)

prediction_counts = Counter(
    "bbca_predictions",
    "Number of predicted samples by direction.",
    ["direction"],
    registry=registry,
)
predicted_up = prediction_counts.labels(direction="up")
predicted_non_up = prediction_counts.labels(direction="non_up")

rsi_14 = Histogram(
    "bbca_rsi_14",
    "Observed RSI 14 values for samples accepted by the model.",
    buckets=(10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
    registry=registry,
)

model = load_model("/opt/ml/model")
predict = model.predict


@wraps(predict)
def predict_with_metrics(data, params=None):
    predictions = predict(data, params=params)
    classes = np.asarray(predictions)
    predicted_up.inc(int(np.count_nonzero(classes == 1)))
    predicted_non_up.inc(int(np.count_nonzero(classes == 0)))

    if isinstance(data, pd.DataFrame) and "RSI_14" in data.columns:
        values = pd.to_numeric(data["RSI_14"], errors="coerce")
        for value in values.dropna():
            if isfinite(value):
                rsi_14.observe(value)

    return predictions


model.predict = predict_with_metrics
app = init(model)


@app.middleware("http")
async def record_inference_metrics(request: Request, call_next):
    if request.method != "POST" or request.url.path != "/invocations":
        return await call_next(request)

    started = perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        inference_requests.labels(status=status).inc()
        inference_duration.observe(perf_counter() - started)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
