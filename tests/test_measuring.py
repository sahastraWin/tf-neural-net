import numpy as np
import pytest
import tensorflow as tf

from src.nn.inspection import inspect_layers, pixel_influence
from src.nn.landscape import map_loss, principal_directions
from src.nn.losses import categorical_cross_entropy
from src.nn.metrics import accuracy, class_scores, confusion_matrix
from src.nn.network import FeedforwardNetwork


def hot(labels, n=3):
    return tf.one_hot(labels, n)


def test_confusion_matrix_and_scores():
    truth, guess = hot([0, 0, 0, 1, 1]), hot([0, 0, 1, 1, 0])
    matrix = confusion_matrix(truth, guess, 3)
    assert matrix.numpy().tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 0]]
    assert float(accuracy(truth, guess)) == pytest.approx(0.6)
    scores = class_scores(matrix)
    assert scores.precision == pytest.approx([2 / 3, 1 / 2, 0])
    assert scores.recall == pytest.approx([2 / 3, 1 / 2, 0])
    assert scores.support == [3, 2, 0]
    assert scores.macro_f1 == pytest.approx((2 / 3 + 1 / 2) / 2)  # the class that never occurs is left out


def test_no_images_at_all():
    assert class_scores(tf.zeros([3, 3], tf.int32)).macro_f1 == 0


def network():
    return FeedforwardNetwork([{"type": "dense", "in": 4, "out": 6, "activation": "relu"}, {"type": "dense", "in": 6, "out": 3}])


def test_dead_units_are_found():
    net = network()
    bias = np.zeros(6, np.float32)
    bias[:2] = -1000  # ReLU never lets these two through
    net.dense_layers[0].b.assign(bias)
    net.dense_layers[0].W.assign(np.abs(net.dense_layers[0].W.numpy()))
    reports = inspect_layers(net, categorical_cross_entropy, (tf.random.uniform([50, 4]), hot([0] * 50)))
    assert [r.name for r in reports] == ["Hidden 1", "Output"]
    assert reports[0].dead_units == 2 and reports[1].dead_units is None
    assert sum(reports[0].histogram) == 24 and reports[0].parameters == 30


def test_pixel_influence_adds_up_to_the_score():
    """For a network without biases and with ReLU, gradient times input is exact."""
    net, x = network(), tf.random.uniform([1, 4])
    influence = pixel_influence(net, x, 1)
    assert influence.sum() == pytest.approx(float(net(x)[0, 1]), rel=1e-4)


def test_principal_directions():
    rng = np.random.default_rng(0)
    a, b = np.eye(50)[3], np.eye(50)[7]
    steps = np.linspace(0, 1, 12)[:, None]
    moves = steps * 10 * a + np.sin(steps * 6) * b + rng.normal(scale=1e-3, size=(12, 50))
    directions, explained = principal_directions(moves)
    assert abs(directions[0] @ a) > 0.98 and abs(directions[1] @ b) > 0.95
    assert abs(directions[0] @ directions[1]) < 1e-6 and explained > 0.999


def test_map_shows_the_real_loss_and_leaves_the_network_alone():
    net = network()
    data = (tf.random.uniform([20, 4]), hot(np.arange(20) % 3))
    end = net.get_flat()
    path = [end + np.random.default_rng(i).normal(size=net.size).astype("float32") * (3 - i) for i in range(3)] + [end]
    land = map_loss(net, path, 3, categorical_cross_entropy, data, points=9)
    np.testing.assert_array_equal(net.get_flat(), end)
    assert land.path[3] == (0, 0) and len(land.losses) == 9 == len(land.losses[0])
    x, y = np.array(land.path).T
    assert land.xs[0] < x.min() and x.max() < land.xs[-1] and land.ys[0] < y.min() and y.max() < land.ys[-1]


def test_map_of_a_path_that_never_moved():
    net = network()
    start = net.get_flat()
    data = (tf.random.uniform([5, 4]), hot([0] * 5))
    land = map_loss(net, [start, start], 1, categorical_cross_entropy, data, points=5)
    assert land.explained == 1 and np.isfinite(land.losses).all()
