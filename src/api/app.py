"""The web API."""

from __future__ import annotations

import base64
import binascii
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from typing import Annotated

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from experiments import store
from experiments.store import RunNotFound, RunResult
from experiments.training_job import Busy, JobState, TrainingJob
from src.config import CONFIGS, ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.nn.data_pipeline import CLASS_NAMES, flatten
from src.nn.imaging import UnusableImage, prepare_image
from src.nn.inspection import forward, pixel_influence
from src.nn.network import FeedforwardNetwork
from src.nn.trainer import Score

job = TrainingJob()


class RunSummary(BaseModel):
    id: str
    created_at: datetime
    config: ExperimentConfig
    pretrained: bool
    epochs: int
    best_epoch: int
    seconds: float
    parameters: int
    train: Score
    val: Score
    test: Score
    gap: float


class Drawing(BaseModel):
    run_id: str = Field(max_length=200)
    # A data URL, as canvas.toDataURL() gives it. 7 MB of base64 hold about 5 MB.
    image: Annotated[str, Field(max_length=7_000_000)]


class Prediction(BaseModel):
    probabilities: list[float]
    labels: list[str]
    predicted: int
    # What the network is given: 784 values from 0 to 1.
    pixels: list[float]
    influence: list[float]
    # The output of each hidden layer, scaled so that its strongest unit is 1.
    hidden: list[list[float]]


@lru_cache(maxsize=8)
def _network(run_id: str) -> tuple[FeedforwardNetwork, str]:
    return store.load_network(run_id), store.load(run_id).config.dataset


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)
    yield
    job.stop()


app = FastAPI(title="tf-neural-net", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().allowed_origins.split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RunNotFound)
async def _not_found(request: Request, exc: RunNotFound) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "tensorflow": tf.__version__}


@app.get("/api/presets")
def presets() -> list[ExperimentConfig]:
    return [load_config(CONFIGS / f"{name}.yaml") for name in ("baseline", "regularized", "augmented", "deep_wide")]


@app.get("/api/runs")
def runs() -> list[RunSummary]:
    return [
        RunSummary(
            **r.model_dump(include={"id", "created_at", "best_epoch", "seconds", "parameters"}),
            config=r.config,
            pretrained=store.is_pretrained(r.id),
            epochs=len(r.epochs),
            train=r.train,
            val=r.val,
            test=r.test,
            gap=r.gap,
        )
        for r in store.list_runs()
    ]


@app.get("/api/runs/{run_id}")
def run(run_id: str) -> RunResult:
    return store.load(run_id)


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: str) -> None:
    if store.is_pretrained(run_id):
        raise HTTPException(409, "This run is part of the project and is kept.")
    store.delete(run_id)
    _network.cache_clear()


@app.get("/api/training")
def training() -> JobState:
    return job.state()


@app.post("/api/training", status_code=202)
def start_training(config: ExperimentConfig) -> JobState:
    try:
        return job.start(config)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from None


@app.delete("/api/training")
def stop_training() -> JobState:
    return job.stop()


@app.post("/api/predict")
def predict(drawing: Drawing) -> Prediction:
    network, dataset = _network(drawing.run_id)
    try:
        image = prepare_image(base64.b64decode(drawing.image.partition(",")[2], validate=True), dataset)
    except binascii.Error:
        raise HTTPException(422, "The image did not arrive in one piece.") from None
    except UnusableImage as exc:
        raise HTTPException(422, str(exc)) from None
    x = tf.constant(flatten(image[None]))
    probabilities, hidden = forward(network, x)
    predicted = int(np.argmax(probabilities))
    return Prediction(
        probabilities=probabilities.round(5).tolist(),
        labels=CLASS_NAMES[dataset],
        predicted=predicted,
        pixels=x.numpy()[0].round(3).tolist(),
        influence=pixel_influence(network, x, predicted).round(4).tolist(),
        hidden=[(np.abs(h) / max(float(np.abs(h).max()), 1e-9)).round(3).tolist() for h in hidden],
    )
