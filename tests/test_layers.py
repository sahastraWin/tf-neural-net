import numpy as np
import pytest
import tensorflow as tf

from src.nn.layers.activations import ACTIVATIONS, log_softmax, sigmoid, softmax, tanh
from src.nn.layers.dense import DenseLayer
from src.nn.layers.dropout import DropoutLayer


def test_dense_is_matmul_plus_bias():
    layer = DenseLayer(3, 2, "d")
    layer.W.assign([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    layer.b.assign([10.0, 20.0])
    assert layer(tf.constant([[1.0, 2.0, 3.0]])).numpy().tolist() == [[14.0, 27.0]]
    assert DenseLayer(3, 2, "d", use_bias=False).b is None


@pytest.mark.parametrize(("strategy", "variance"), [("he", 2 / 400), ("glorot", 2 / 1400), ("lecun", 1 / 400)])
def test_initial_variance_is_what_the_formula_says(strategy, variance):
    w = DenseLayer(400, 1000, "d", init_strategy=strategy).W.numpy()
    assert w.var() == pytest.approx(variance, rel=0.02)
    assert abs(w.mean()) < 0.001


def test_he_keeps_the_signal_alive_through_relu_layers():
    def strength(strategy):
        x = tf.random.normal([500, 256])
        for i in range(20):
            x = tf.nn.relu(DenseLayer(256, 256, f"d{i}", init_strategy=strategy)(x))
        return float(tf.reduce_mean(tf.square(x)))

    assert 0.2 < strength("he") < 5
    assert strength("glorot") < 0.001  # halved by every layer


def test_dropout_only_works_while_training():
    x = tf.ones([200, 200])
    layer = DropoutLayer(0.3)
    assert layer(x, training=False) is x
    out = layer(x, training=True).numpy()
    assert (out == 0).mean() == pytest.approx(0.3, abs=0.02)
    assert out.mean() == pytest.approx(1.0, abs=0.02)  # the rest is scaled up
    assert DropoutLayer(0.0)(x, training=True) is x


@pytest.mark.parametrize("rate", [-0.1, 1.0])
def test_dropout_rate_is_checked(rate):
    with pytest.raises(ValueError, match="dropout rate"):
        DropoutLayer(rate)


def test_softmax_adds_up_and_survives_large_scores():
    p = softmax(tf.constant([[1000.0, 999.0, -1000.0], [0.0, 0.0, 0.0]])).numpy()
    assert p.sum(axis=1) == pytest.approx([1, 1])
    assert p[0] == pytest.approx([0.7311, 0.2689, 0], abs=1e-4)
    assert log_softmax(tf.constant([[1000.0, 0.0]])).numpy()[0, 1] == -1000  # log(softmax) would be -inf


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_activations_match_tensorflow_including_their_slopes(name):
    x = tf.constant([-1000.0, -90.0, -2.0, -0.5, 0.5, 2.0, 90.0, 1000.0])
    reference = {
        "relu": tf.nn.relu,
        "leaky_relu": lambda v: tf.nn.leaky_relu(v, 0.01),
        "sigmoid": tf.math.sigmoid,
        "tanh": tf.math.tanh,
    }[name]
    results = []
    for fn in (ACTIVATIONS[name], reference):
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = fn(x)
        results.append((y.numpy(), tape.gradient(y, x).numpy()))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-6)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-6)


def test_sigmoid_and_tanh_at_zero():
    assert float(sigmoid(tf.constant(0.0))) == 0.5
    assert float(tanh(tf.constant(0.0))) == 0.0
