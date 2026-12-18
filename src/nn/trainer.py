"""The training loop on tf.GradientTape, with clipping, schedules and early stopping."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf

from src.logger import get_logger
from src.nn.losses import Loss, l2_penalty
from src.nn.metrics import accuracy
from src.nn.network import FeedforwardNetwork
from src.nn.optimizers import Optimizer

logger = get_logger(__name__)

# Images and one-hot labels that are scored in one go.
Examples = tuple[tf.Tensor, tf.Tensor]


class TrainingDiverged(Exception):
    """The loss became infinite or NaN. Nothing learned after that point is usable."""


@dataclass(frozen=True)
class Score:
    loss: float
    accuracy: float


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    learning_rate: float
    grad_norm: float
    clipped_share: float
    seconds: float


@dataclass
class TrainingHistory:
    epochs: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    early_stopped: bool = False
    cancelled: bool = False
    seconds: float = 0.0
    samples_per_second: float = 0.0
    # The parameters before training and after every epoch.
    path: list[np.ndarray] = field(default_factory=list)


def learning_rate(schedule: str, base: float, epoch: int, epochs: int) -> float:
    """The rate for an epoch, counted from 0.

    cosine  base at the start, 1% of it at the end, without jumps
    step    halved every ten epochs
    """
    if schedule == "cosine":
        lowest = 0.01 * base
        return lowest + 0.5 * (base - lowest) * (1 + math.cos(math.pi * epoch / max(epochs - 1, 1)))
    if schedule == "step":
        return base * 0.5 ** (epoch // 10)
    return base


class Trainer:
    def __init__(
        self,
        network: FeedforwardNetwork,
        optimizer: Optimizer,
        loss: Loss,
        l2: float = 0.0,
        clip_norm: float = 1.0,
        schedule: str = "constant",
        patience: int = 10,
    ) -> None:
        self.network, self.optimizer, self.loss = network, optimizer, loss
        self.l2, self.clip_norm, self.schedule, self.patience = l2, clip_norm, schedule, patience
        # Compiled, a step is several times faster than running each operation from Python.
        self.train_step = tf.function(self._train_step, reduce_retracing=True)
        self._score = tf.function(self._score_tensors, reduce_retracing=True)

    def _train_step(self, x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """One update. Returns the loss and the length of the gradient before clipping."""
        with tf.GradientTape() as tape:
            loss = self.loss(y, self.network(x, training=True))
            if self.l2 > 0:
                loss += self.l2 * l2_penalty(self.network.weights)
        gradients = tape.gradient(loss, self.network.parameters)
        norm = tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(g)) for g in gradients]))
        # Shorten the whole gradient, so that it keeps its direction.
        shrink = self.clip_norm / tf.maximum(norm, self.clip_norm)
        self.optimizer.apply([g * shrink for g in gradients])
        return loss, norm

    def _score_tensors(self, x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        logits = self.network(x)
        return self.loss(y, logits), accuracy(y, logits)

    def evaluate(self, examples: Examples) -> Score:
        """The loss without the L2 penalty and without dropout, over all examples at once."""
        loss, acc = self._score(*examples)
        return Score(float(loss), float(acc))

    def fit(
        self,
        batches: tf.data.Dataset,
        train: Examples,
        val: Examples,
        epochs: int,
        on_epoch: Callable[[EpochRecord], None] = lambda record: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> TrainingHistory:
        """Train, then go back to the parameters with the lowest validation loss.

        `train` is a fixed sample of the training images. It is scored after each epoch in the same
        way as `val`. The loss seen during training would not be comparable: it includes the
        penalty and dropout, and is an average over a network that is still changing.
        """
        base = float(self.optimizer.lr)
        history = TrainingHistory(path=[self.network.get_flat()])
        best_loss, samples, stepping = math.inf, 0, 0.0
        began = time.perf_counter()

        for epoch in range(epochs):
            self.optimizer.lr.assign(learning_rate(self.schedule, base, epoch, epochs))
            started = time.perf_counter()
            losses, norms = [], []
            for x, y in batches:
                if should_stop():
                    history.cancelled = True
                    break
                loss, norm = self.train_step(x, y)
                losses.append(loss)
                norms.append(norm)
                samples += len(x)
            if history.cancelled:
                break  # a half-finished epoch is dropped
            mean_loss = float(tf.reduce_mean(tf.stack(losses)))
            stepping += time.perf_counter() - started

            on_train, on_val = self.evaluate(train), self.evaluate(val)
            if not all(map(math.isfinite, (mean_loss, on_train.loss, on_val.loss))):
                raise TrainingDiverged(f"The loss was no longer a number in epoch {epoch + 1}. Try a lower learning rate.")

            length = tf.stack(norms)
            record = EpochRecord(
                epoch=epoch + 1,
                train_loss=on_train.loss,
                train_accuracy=on_train.accuracy,
                val_loss=on_val.loss,
                val_accuracy=on_val.accuracy,
                learning_rate=float(self.optimizer.lr),
                grad_norm=float(tf.reduce_mean(length)),
                clipped_share=float(tf.reduce_mean(tf.cast(length > self.clip_norm, tf.float32))),
                seconds=time.perf_counter() - started,
            )
            history.epochs.append(record)
            history.path.append(self.network.get_flat())
            logger.info("epoch_done", **{k: round(v, 5) for k, v in vars(record).items()})
            on_epoch(record)

            if on_val.loss < best_loss:
                best_loss, history.best_epoch = on_val.loss, epoch + 1
            elif epoch + 1 - history.best_epoch >= self.patience:
                history.early_stopped = True
                break

        self.network.set_flat(history.path[history.best_epoch])
        history.seconds = time.perf_counter() - began
        history.samples_per_second = samples / stepping if stepping else 0.0
        return history
