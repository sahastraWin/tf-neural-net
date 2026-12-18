"""Inverted dropout on tf.Module."""

from __future__ import annotations

import tensorflow as tf


class DropoutLayer(tf.Module):
    """Switches off a random share of the units in each training step.

    The units that stay on are scaled up by 1 / (1 - rate) during training, so the expected
    output does not change and nothing has to be corrected when predicting.
    """

    def __init__(self, rate: float, name: str = "dropout") -> None:
        super().__init__(name=name)
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"The dropout rate must be at least 0 and below 1, not {rate}")
        self.rate = rate

    def __call__(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        if not training or self.rate == 0.0:
            return x
        keep = tf.cast(tf.random.uniform(tf.shape(x)) >= self.rate, x.dtype)
        return x * keep / (1.0 - self.rate)
