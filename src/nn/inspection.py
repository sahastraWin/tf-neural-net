"""A look inside a trained network: weights, signal strength, and units that do nothing."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from pydantic import BaseModel

from src.nn.layers.activations import softmax
from src.nn.losses import Loss
from src.nn.network import FeedforwardNetwork
from src.nn.trainer import Examples


class LayerReport(BaseModel):
    name: str
    inputs: int
    units: int
    parameters: int
    initial_std: float
    weight_std: float
    histogram_edges: list[float]
    histogram: list[int]
    # The gradient of the loss for this layer's weights, as a share of the size of the weights.
    relative_gradient: float
    # For hidden layers only.
    mean_activation: float | None = None
    dead_units: int | None = None


def inspect_layers(network: FeedforwardNetwork, loss: Loss, examples: Examples) -> list[LayerReport]:
    x, y = examples
    with tf.GradientTape() as tape:
        value = loss(y, network(x))
    gradients = tape.gradient(value, network.weights)
    hidden = network.hidden_outputs(x)
    reports = []
    for i, layer in enumerate(network.dense_layers):
        w = layer.W.numpy()
        counts, edges = np.histogram(w, bins=40)
        report = LayerReport(
            name=f"Hidden {i + 1}" if i < len(hidden) else "Output",
            inputs=layer.in_features,
            units=layer.out_features,
            parameters=w.size + (0 if layer.b is None else layer.out_features),
            initial_std=layer.init_stddev,
            weight_std=float(w.std()),
            histogram_edges=edges.round(5).tolist(),
            histogram=counts.tolist(),
            relative_gradient=float(tf.norm(gradients[i]) / max(float(np.linalg.norm(w)), 1e-12)),
        )
        if i < len(hidden):
            out = hidden[i].numpy()
            report.mean_activation = float(np.abs(out).mean())
            # A unit whose output never changes passes nothing on, whatever the image is.
            report.dead_units = int((np.ptp(out, axis=0) < 1e-6).sum())
        reports.append(report)
    return reports


def pixel_influence(network: FeedforwardNetwork, x: tf.Tensor, label: int) -> np.ndarray:
    """How much each pixel of one image added to (+) or took from (-) the score of a class.

    This is gradient times input: the effect of a pixel to first order. Empty pixels have none.
    """
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        score = network(x)[0, label]
    return (tape.gradient(score, x) * x).numpy()[0]


def forward(network: FeedforwardNetwork, x: tf.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
    """The probabilities for one image, and what each hidden layer passed on."""
    return softmax(network(x)).numpy()[0], [h.numpy()[0] for h in network.hidden_outputs(x)]
