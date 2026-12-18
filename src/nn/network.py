"""A feedforward network built from a list of layers, on tf.Module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Union

import numpy as np
import tensorflow as tf

from src.nn.layers.activations import ACTIVATIONS, Activation, softmax
from src.nn.layers.dense import DenseLayer, InitStrategy
from src.nn.layers.dropout import DropoutLayer

INIT_FOR: dict[str, InitStrategy] = {"relu": "he", "leaky_relu": "he", "sigmoid": "glorot", "tanh": "glorot"}


class ActivationLayer(tf.Module):
    def __init__(self, kind: str, name: str) -> None:
        super().__init__(name=name)
        self.kind = kind
        self.fn: Activation = ACTIVATIONS[kind]

    def __call__(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.fn(x)


Layer = Union[DenseLayer, ActivationLayer, DropoutLayer]


class FeedforwardNetwork(tf.Module):
    """Built from a list such as

        [{"type": "dense", "in": 784, "out": 256, "activation": "relu"},
         {"type": "dropout", "rate": 0.3},
         {"type": "dense", "in": 256, "out": 10}]

    Calling it gives the raw scores (logits). The loss works on those, because taking the
    logarithm of an already rounded softmax loses the gradient. `probabilities` adds the softmax.
    """

    def __init__(self, layer_configs: Sequence[dict[str, Any]], name: str = "network") -> None:
        super().__init__(name=name)
        self.layers: list[Layer] = []
        width = None
        for i, spec in enumerate(layer_configs):
            if spec["type"] == "dropout":
                self.layers.append(DropoutLayer(spec["rate"], name=f"dropout_{i}"))
                continue
            if spec["type"] != "dense":
                raise ValueError(f"Unknown layer type {spec['type']!r}")
            if width is not None and spec["in"] != width:
                raise ValueError(f"Layer {i} expects {spec['in']} inputs, but the layer before it has {width} outputs")
            width = spec["out"]
            activation = spec.get("activation")
            init = spec.get("init") or INIT_FOR.get(activation or "", "glorot")
            self.layers.append(DenseLayer(spec["in"], width, f"dense_{i}", spec.get("bias", True), init))
            if activation:
                self.layers.append(ActivationLayer(activation, name=f"{activation}_{i}"))
        if not self.dense_layers:
            raise ValueError("A network needs at least one dense layer")

    def __call__(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        for layer in self.layers:
            x = layer(x, training=training)
        return x

    def probabilities(self, x: tf.Tensor) -> tf.Tensor:
        return softmax(self(x))

    def hidden_outputs(self, x: tf.Tensor) -> list[tf.Tensor]:
        """What each activation passes on, in order."""
        outputs = []
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, ActivationLayer):
                outputs.append(x)
        return outputs

    @property
    def dense_layers(self) -> list[DenseLayer]:
        return [layer for layer in self.layers if isinstance(layer, DenseLayer)]

    @property
    def weights(self) -> list[tf.Variable]:
        """The matrices without the biases. Only these are kept small by L2."""
        return [layer.W for layer in self.dense_layers]

    @property
    def parameters(self) -> list[tf.Variable]:
        """Every W and b, from the first layer to the last."""
        return [v for layer in self.dense_layers for v in (layer.W, layer.b) if v is not None]

    @property
    def size(self) -> int:
        return sum(int(np.prod(v.shape)) for v in self.parameters)

    def get_flat(self) -> np.ndarray:
        """All parameters as one row of numbers: a copy that training does not change."""
        return np.concatenate([v.numpy().ravel() for v in self.parameters])

    def set_flat(self, values: np.ndarray) -> None:
        if len(values) != self.size:
            raise ValueError(f"Expected {self.size} parameters, got {len(values)}")
        start = 0
        for v in self.parameters:
            end = start + int(np.prod(v.shape))
            v.assign(np.asarray(values[start:end], dtype=np.float32).reshape(v.shape))
            start = end
