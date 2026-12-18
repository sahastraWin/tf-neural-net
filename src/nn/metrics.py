"""Classification metrics. Everything is read from the confusion matrix."""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf


def accuracy(y_true: tf.Tensor, scores: tf.Tensor) -> tf.Tensor:
    hits = tf.equal(tf.argmax(y_true, axis=-1), tf.argmax(scores, axis=-1))
    return tf.reduce_mean(tf.cast(hits, tf.float32))


def confusion_matrix(y_true: tf.Tensor, scores: tf.Tensor, n_classes: int) -> tf.Tensor:
    """Rows are the true class, columns the predicted one."""
    cell = tf.argmax(y_true, axis=-1) * n_classes + tf.argmax(scores, axis=-1)
    counts = tf.math.unsorted_segment_sum(tf.ones_like(cell, dtype=tf.int32), cell, n_classes * n_classes)
    return tf.reshape(counts, [n_classes, n_classes])


@dataclass(frozen=True)
class ClassScores:
    precision: list[float]
    recall: list[float]
    f1: list[float]
    support: list[int]

    @property
    def macro_f1(self) -> float:
        """Every class counts the same. Classes that do not occur are left out."""
        present = [f for f, n in zip(self.f1, self.support, strict=True) if n]
        return sum(present) / len(present) if present else 0.0


def class_scores(matrix: tf.Tensor) -> ClassScores:
    cm = tf.cast(matrix, tf.float32)
    hits = tf.linalg.diag_part(cm)
    support, predicted = tf.reduce_sum(cm, axis=1), tf.reduce_sum(cm, axis=0)
    return ClassScores(
        precision=tf.math.divide_no_nan(hits, predicted).numpy().tolist(),
        recall=tf.math.divide_no_nan(hits, support).numpy().tolist(),
        f1=tf.math.divide_no_nan(2 * hits, support + predicted).numpy().tolist(),
        support=tf.cast(support, tf.int32).numpy().tolist(),
    )
