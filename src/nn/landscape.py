"""A map of the loss around the path that training took.

A network has hundreds of thousands of parameters, so the surface it walks on cannot be drawn. But
the path itself has one point per epoch, and the two directions in which it stretches furthest
(its principal components) span a plane. The loss is measured on a grid in that plane.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from pydantic import BaseModel

from src.nn.losses import Loss
from src.nn.network import FeedforwardNetwork
from src.nn.trainer import Examples


class Landscape(BaseModel):
    """Positions are in units of distance in parameter space, with the best epoch at (0, 0)."""

    xs: list[float]
    ys: list[float]
    losses: list[list[float]]  # one row per y
    path: list[tuple[float, float]]  # before training, then after each epoch
    # How much of the path's movement the two directions hold. The rest is not on the map.
    explained: float


def principal_directions(moves: np.ndarray) -> tuple[np.ndarray, float]:
    """The two directions that hold most of the movement, and the share that they hold.

    There are far fewer points than parameters, so the small matrix of inner products between
    points is used. It has the same eigenvalues as the covariance.
    """
    centred = moves - moves.mean(axis=0)
    values, vectors = np.linalg.eigh(centred @ centred.T)
    directions = []
    for k in (-1, -2):
        direction = centred.T @ vectors[:, k]
        length = float(np.linalg.norm(direction))
        directions.append(direction / length if length > 1e-6 else np.zeros_like(direction))
    total = float(values.clip(0).sum())
    return np.stack(directions), float(values.clip(0)[-2:].sum()) / total if total > 0 else 1.0


def _axis(points: np.ndarray, n: int) -> np.ndarray:
    margin = max(0.2 * float(np.ptp(points)), 0.5)
    return np.linspace(points.min() - margin, points.max() + margin, n)


def map_loss(
    network: FeedforwardNetwork, path: list[np.ndarray], best: int, loss: Loss, examples: Examples, points: int = 25
) -> Landscape:
    """`best` is the position in the path that becomes the centre. The network is left unchanged."""
    centre = path[best]
    moves = np.stack(path) - centre
    directions, explained = principal_directions(moves)
    places = moves @ directions.T
    xs, ys = _axis(places[:, 0], points), _axis(places[:, 1], points)

    x, y = examples
    measure = tf.function(lambda: loss(y, network(x)))
    before = network.get_flat()
    losses = np.empty((points, points))
    try:
        for row, b in enumerate(ys):
            for column, a in enumerate(xs):
                network.set_flat(centre + a * directions[0] + b * directions[1])
                losses[row, column] = float(measure())
    finally:
        network.set_flat(before)
    return Landscape(
        xs=xs.round(4).tolist(),
        ys=ys.round(4).tolist(),
        losses=losses.round(5).tolist(),
        path=[(round(float(a), 4), round(float(b), 4)) for a, b in places],
        explained=explained,
    )
