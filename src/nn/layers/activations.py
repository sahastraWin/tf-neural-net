"""Activation functions as plain TensorFlow operations."""

from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf

Activation = Callable[[tf.Tensor], tf.Tensor]


def relu(x: tf.Tensor) -> tf.Tensor:
    return tf.maximum(x, 0.0)


def leaky_relu(x: tf.Tensor, alpha: float = 0.01) -> tf.Tensor:
    return tf.where(x > 0, x, alpha * x)


def sigmoid(x: tf.Tensor) -> tf.Tensor:
    # 1 / (1 + exp(-x)) overflows for large negative x, and its gradient becomes NaN.
    # With exp(-|x|) the exponent is never positive.
    z = tf.exp(-tf.abs(x))
    return tf.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def tanh(x: tf.Tensor) -> tf.Tensor:
    return 2.0 * sigmoid(2.0 * x) - 1.0


def log_softmax(x: tf.Tensor) -> tf.Tensor:
    # Subtracting the largest value changes nothing after normalising, but keeps exp() at 1 or less.
    shifted = x - tf.stop_gradient(tf.reduce_max(x, axis=-1, keepdims=True))
    return shifted - tf.math.log(tf.reduce_sum(tf.exp(shifted), axis=-1, keepdims=True))


def softmax(x: tf.Tensor) -> tf.Tensor:
    return tf.exp(log_softmax(x))


ACTIVATIONS: dict[str, Activation] = {"relu": relu, "leaky_relu": leaky_relu, "sigmoid": sigmoid, "tanh": tanh}
