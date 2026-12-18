"""Backpropagation worked out by hand, to check what tf.GradientTape returns.

Training uses the tape. This is the same chain rule written as matrix products, for dense layers
with cross-entropy. `python main.py gradcheck` compares the two.
"""

from __future__ import annotations

import tensorflow as tf

from src.nn.layers.activations import softmax
from src.nn.layers.dense import DenseLayer
from src.nn.network import ActivationLayer, FeedforwardNetwork


def _slope(kind: str, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    """The derivative of y = activation(x)."""
    if kind == "relu":
        return tf.cast(x > 0, x.dtype)
    if kind == "leaky_relu":
        return tf.where(x > 0, 1.0, 0.01)
    if kind == "sigmoid":
        return y * (1.0 - y)
    return 1.0 - tf.square(y)  # tanh


def backpropagate(network: FeedforwardNetwork, x: tf.Tensor, y_true: tf.Tensor, l2: float = 0.0) -> list[tf.Tensor]:
    """Gradients of the mean cross-entropy plus the L2 penalty, in the order of network.parameters."""
    steps = []
    for layer in network.layers:
        out = layer(x)
        steps.append((layer, x, out))
        x = out

    # For softmax with cross-entropy, the two derivatives collapse to "prediction minus truth".
    error = (softmax(x) - y_true) / tf.cast(tf.shape(x)[0], x.dtype)
    gradients: list[tf.Tensor] = []
    for layer, before, after in reversed(steps):
        if isinstance(layer, ActivationLayer):
            error = error * _slope(layer.kind, before, after)
        elif isinstance(layer, DenseLayer):
            if layer.b is not None:
                gradients.append(tf.reduce_sum(error, axis=0))
            gradients.append(tf.matmul(before, error, transpose_a=True) + l2 * layer.W)
            error = tf.matmul(error, layer.W, transpose_b=True)
    return gradients[::-1]


def largest_gap(a: list[tf.Tensor], b: list[tf.Tensor]) -> float:
    """The largest difference between two sets of gradients, relative to the largest gradient."""
    difference = max(float(tf.reduce_max(tf.abs(p - q))) for p, q in zip(a, b, strict=True))
    scale = max(float(tf.reduce_max(tf.abs(p))) for p in a)
    return difference / max(scale, 1e-12)
