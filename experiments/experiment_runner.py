"""Runs one experiment from a config to a saved result."""

from __future__ import annotations

import base64
import secrets
from collections.abc import Callable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import tensorflow as tf

from experiments.store import ClassReport, Mistake, RunResult, save
from src.config import ExperimentConfig, get_settings
from src.logger import get_logger
from src.nn.data_pipeline import CLASS_NAMES, N_CLASSES, Dataset, Split, build_pipeline, load_dataset, to_examples
from src.nn.inspection import inspect_layers
from src.nn.landscape import map_loss
from src.nn.losses import LOSSES
from src.nn.metrics import class_scores, confusion_matrix
from src.nn.network import FeedforwardNetwork
from src.nn.optimizers import OPTIMIZERS
from src.nn.trainer import EpochRecord, Trainer

logger = get_logger(__name__)

# Enough images for a steady estimate, and few enough for a map with 625 points.
N_PROBE = 2_000
N_MISTAKES = 30


class Cancelled(Exception):
    """Stopped before the first epoch was finished, so there is nothing to save."""


@lru_cache(maxsize=2)
def get_dataset(name: str) -> Dataset:
    return load_dataset(name, get_settings().datasets)


def _run_id(config: ExperimentConfig, now: datetime) -> str:
    name = "".join(c if c.isascii() and c.isalnum() else "_" for c in config.name.lower()).strip("_") or "run"
    return f"{name}-{config.dataset}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _worst_mistakes(split: Split, probabilities: np.ndarray) -> list[Mistake]:
    """The wrong answers that the network was most sure of."""
    predicted, sure = probabilities.argmax(axis=1), probabilities.max(axis=1)
    wrong = np.flatnonzero(predicted != split.labels)
    return [
        Mistake(
            pixels=base64.b64encode(split.images[i].tobytes()).decode(),
            truth=int(split.labels[i]),
            predicted=int(predicted[i]),
            confidence=float(sure[i]),
        )
        for i in wrong[np.argsort(-sure[wrong])][:N_MISTAKES]
    ]


def run_experiment(
    config: ExperimentConfig,
    on_epoch: Callable[[EpochRecord], None] = lambda record: None,
    should_stop: Callable[[], bool] = lambda: False,
    on_stage: Callable[[str], None] = lambda stage: None,
    root: Path | None = None,
    keep: bool = True,
) -> RunResult:
    """Train, test, and look inside. With `keep`, the result and the weights are saved."""
    on_stage("loading")
    data = get_dataset(config.dataset)
    tf.random.set_seed(config.seed)
    network = FeedforwardNetwork(config.layers())
    loss = LOSSES[config.loss]
    trainer = Trainer(
        network,
        OPTIMIZERS[config.optimizer](network.parameters, lr=config.learning_rate),
        loss,
        l2=config.l2_lambda,
        clip_norm=config.clip_norm,
        schedule=config.lr_schedule,
        patience=config.early_stopping_patience,
    )
    val = to_examples(data.val)
    on_stage("training")
    history = trainer.fit(
        build_pipeline(data.train, config.batch_size, config.augmentation, config.seed),
        to_examples(data.train.take(10_000)),
        val,
        config.epochs,
        on_epoch,
        should_stop,
    )
    if not history.epochs:
        raise Cancelled("The run was stopped before the first epoch was finished.")

    on_stage("measuring")
    x_test, y_test = to_examples(data.test)
    probabilities = network.probabilities(x_test)
    matrix = confusion_matrix(y_test, probabilities, N_CLASSES)
    scores = class_scores(matrix)
    labels = CLASS_NAMES[config.dataset]
    probe = (val[0][:N_PROBE], val[1][:N_PROBE])
    now = datetime.now(timezone.utc)
    result = RunResult(
        id=_run_id(config, now),
        created_at=now,
        config=config,
        epochs=history.epochs,
        best_epoch=history.best_epoch,
        early_stopped=history.early_stopped,
        cancelled=history.cancelled,
        seconds=history.seconds,
        samples_per_second=history.samples_per_second,
        parameters=network.size,
        train=trainer.evaluate(to_examples(data.train)),
        val=trainer.evaluate(val),
        test=trainer.evaluate((x_test, y_test)),
        macro_f1=scores.macro_f1,
        labels=labels,
        classes=[
            ClassReport(
                label=labels[i],
                precision=scores.precision[i],
                recall=scores.recall[i],
                f1=scores.f1[i],
                support=scores.support[i],
            )
            for i in range(N_CLASSES)
        ],
        confusion=matrix.numpy().tolist(),
        mistakes=_worst_mistakes(data.test, probabilities.numpy()),
        layers=inspect_layers(network, loss, probe),
        landscape=map_loss(network, history.path, history.best_epoch, loss, probe),
    )
    if keep:
        save(result, network, root)
    logger.info("run_done", id=result.id, test_accuracy=result.test.accuracy, gap=result.gap, epochs=len(result.epochs))
    return result
