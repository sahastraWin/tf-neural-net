import numpy as np
import pytest
import tensorflow as tf

from src.nn.backprop import backpropagate, largest_gap
from src.nn.layers.activations import ACTIVATIONS
from src.nn.losses import (
    LOSSES,
    binary_cross_entropy,
    categorical_cross_entropy,
    l2_penalty,
    mean_squared_error,
)
from src.nn.network import FeedforwardNetwork


def small(activation="relu", dropout=0.0):
    specs = [{"type": "dense", "in": 6, "out": 5, "activation": activation}]
    if dropout:
        specs.append({"type": "dropout", "rate": dropout})
    return FeedforwardNetwork([*specs, {"type": "dense", "in": 5, "out": 3}])


def test_shapes_and_size():
    network = small()
    assert network(tf.zeros([4, 6])).shape == (4, 3)
    assert network.size == 6 * 5 + 5 + 5 * 3 + 3
    assert network.probabilities(tf.random.normal([4, 6])).numpy().sum(axis=1) == pytest.approx([1] * 4)
    assert [h.shape for h in network.hidden_outputs(tf.zeros([4, 6]))] == [(4, 5)]


def test_training_flag_reaches_dropout():
    network, x = small(dropout=0.5), tf.random.normal([50, 6])
    np.testing.assert_array_equal(network(x), network(x))
    assert not np.allclose(network(x, training=True), network(x, training=True))


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        ([{"type": "dense", "in": 4, "out": 3}, {"type": "dense", "in": 5, "out": 2}], "expects 5 inputs"),
        ([{"type": "conv"}], "Unknown layer"),
        ([{"type": "dropout", "rate": 0.1}], "at least one"),
    ],
)
def test_impossible_networks_are_refused(specs, message):
    with pytest.raises(ValueError, match=message):
        FeedforwardNetwork(specs)


def test_flat_parameters_go_out_and_back():
    a, b, x = small(), small(), tf.random.normal([4, 6])
    saved = a.get_flat()
    b.set_flat(saved)
    np.testing.assert_array_equal(a(x), b(x))
    a.weights[0].assign_add(tf.ones([6, 5]))
    np.testing.assert_array_equal(b.get_flat(), saved)  # a copy, not a view
    with pytest.raises(ValueError, match="Expected"):
        a.set_flat(saved[:-1])


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_tape_agrees_with_backpropagation_by_hand(activation):
    network, x = small(activation), tf.random.normal([32, 6])
    y = tf.one_hot(tf.random.uniform([32], maxval=3, dtype=tf.int32), 3)
    with tf.GradientTape() as tape:
        loss = categorical_cross_entropy(y, network(x)) + 0.01 * l2_penalty(network.weights)
    assert largest_gap(tape.gradient(loss, network.parameters), backpropagate(network, x, y, 0.01)) < 1e-5


@pytest.mark.parametrize("name", LOSSES)
def test_tape_agrees_with_small_steps(name):
    """The slope measured by moving one score a little in both directions."""
    y, z = tf.constant([[0.0, 1.0, 0.0]]), tf.Variable([[0.4, -1.1, 2.0]])
    with tf.GradientTape() as tape:
        loss = LOSSES[name](y, z)
    slopes = []
    for i in range(3):
        step = 0.01 * tf.one_hot([i], 3)
        slopes.append(float(LOSSES[name](y, z + step) - LOSSES[name](y, z - step)) / 0.02)
    assert tape.gradient(loss, z).numpy()[0] == pytest.approx(slopes, abs=1e-3)


def test_known_loss_values():
    y, even = tf.constant([[1.0, 0.0]]), tf.zeros([1, 2])
    assert float(categorical_cross_entropy(y, even)) == pytest.approx(np.log(2))
    assert float(binary_cross_entropy(y, even)) == pytest.approx(2 * np.log(2))
    assert float(mean_squared_error(y, even)) == pytest.approx(0.5)
    perfect = tf.constant([[50.0, -50.0]])
    for loss in LOSSES.values():
        assert float(loss(y, perfect)) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("loss", [categorical_cross_entropy, binary_cross_entropy])
def test_a_confidently_wrong_answer_still_teaches(loss):
    """With log(clip(softmax)) the loss stopped at 16.1 and this gradient was exactly zero."""
    z = tf.Variable([[100.0, -100.0]])
    with tf.GradientTape() as tape:
        value = loss(tf.constant([[0.0, 1.0]]), z)
    assert float(value) == pytest.approx(200)
    assert tape.gradient(value, z).numpy()[0] == pytest.approx([1, -1])


def test_l2_leaves_biases_alone():
    network = small()
    with tf.GradientTape() as tape:
        penalty = l2_penalty(network.weights)
    gradients = tape.gradient(penalty, network.parameters)
    np.testing.assert_allclose(gradients[0], network.parameters[0])
    assert gradients[1] is None
