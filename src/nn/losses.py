"""Loss functions from their definitions. All take raw scores (logits) and one-hot targets."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import tensorflow as tf

from src.nn.layers.activations import log_softmax, softmax

Loss = Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


def categorical_cross_entropy(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """-sum(y log p), averaged over the batch. Its gradient is p - y.

    The usual alternative, log(clip(p, 1e-7, 1)), also avoids log(0). But clipping has a
    gradient of zero, so exactly the examples that are most wrong would teach nothing.
    """
    return -tf.reduce_mean(tf.reduce_sum(y_true * log_softmax(logits), axis=-1))


def binary_cross_entropy(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """-(y log p + (1 - y) log(1 - p)) with p = sigmoid(logit), for each class on its own.

    Written out with the sigmoid, it becomes max(z, 0) - z y + log(1 + exp(-|z|)), which has no
    log(0) and no large exponent.
    """
    each = tf.maximum(logits, 0.0) - logits * y_true + tf.math.log1p(tf.exp(-tf.abs(logits)))
    return tf.reduce_mean(tf.reduce_sum(each, axis=-1))


def mean_squared_error(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """The squared distance between the probabilities and the one-hot target."""
    return tf.reduce_mean(tf.reduce_sum(tf.square(y_true - softmax(logits)), axis=-1))


def l2_penalty(weights: Iterable[tf.Variable]) -> tf.Tensor:
    """Half the sum of squares, so that the gradient is the weight itself."""
    return tf.add_n([0.5 * tf.reduce_sum(tf.square(w)) for w in weights])


LOSSES: dict[str, Loss] = {
    "categorical_cross_entropy": categorical_cross_entropy,
    "binary_cross_entropy": binary_cross_entropy,
    "mean_squared_error": mean_squared_error,
}
