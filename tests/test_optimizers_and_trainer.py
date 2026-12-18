import math

import numpy as np
import pytest
import tensorflow as tf

from src.nn.losses import categorical_cross_entropy
from src.nn.network import FeedforwardNetwork
from src.nn.optimizers import Adam, SGDMomentum
from src.nn.trainer import Trainer, TrainingDiverged, learning_rate


def test_momentum_builds_up():
    p = tf.Variable([1.0])
    sgd = SGDMomentum([p], lr=0.1, momentum=0.9)
    sgd.apply([tf.constant([1.0])])
    assert p.numpy()[0] == pytest.approx(0.9)
    sgd.apply([tf.constant([1.0])])  # velocity is now 0.9 * -0.1 - 0.1
    assert p.numpy()[0] == pytest.approx(0.71)


@pytest.mark.parametrize("gradient", [0.001, 1.0, 500.0])
def test_first_adam_step_is_the_learning_rate(gradient):
    """Without the correction it would be lr * 0.1 / sqrt(0.001), about 3.2 times too long."""
    p = tf.Variable([0.0])
    Adam([p], lr=0.01).apply([tf.constant([gradient])])
    assert p.numpy()[0] == pytest.approx(-0.01, rel=1e-3)


def test_adam_follows_the_published_rule():
    rng = np.random.default_rng(0)
    p = tf.Variable([0.5, -0.3])
    adam = Adam([p], lr=0.01)
    expected, m, v = np.array([0.5, -0.3]), np.zeros(2), np.zeros(2)
    for t in range(1, 30):
        g = rng.normal(size=2)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        expected -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        adam.apply([tf.constant(g, tf.float32)])
    assert p.numpy() == pytest.approx(expected, rel=1e-4)


def test_schedules():
    cosine = [learning_rate("cosine", 1.0, e, 11) for e in range(11)]
    assert cosine[0] == 1.0 and cosine[-1] == pytest.approx(0.01)
    assert cosine[5] == pytest.approx(0.505) and cosine == sorted(cosine, reverse=True)
    assert learning_rate("cosine", 1.0, 0, 1) == 1.0
    assert [learning_rate("step", 1.0, e, 30) for e in (9, 10, 20)] == [1.0, 0.5, 0.25]
    assert learning_rate("constant", 0.3, 7, 30) == 0.3


def examples(n=400, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6)).astype("float32")
    y = (x.sum(axis=1) > 0).astype(int)
    flip = rng.random(n) < noise
    return tf.constant(x), tf.one_hot(np.where(flip, 1 - y, y), 2)


def trainer(lr=0.01, **kwargs):
    specs = [{"type": "dense", "in": 6, "out": 32, "activation": "relu"}, {"type": "dense", "in": 32, "out": 2}]
    network = FeedforwardNetwork(specs)
    return Trainer(network, Adam(network.parameters, lr=lr), categorical_cross_entropy, **kwargs)


def batches(data, size=32):
    return tf.data.Dataset.from_tensor_slices(data).batch(size)


def test_it_learns():
    t, train, val = trainer(), examples(), examples(seed=1)
    history = t.fit(batches(train), train, val, epochs=20)
    assert t.evaluate(val).accuracy > 0.95
    assert len(history.path) == len(history.epochs) + 1
    assert history.samples_per_second > 0


def test_clipping_shortens_the_gradient_and_keeps_its_direction():
    x, y = examples(64)
    moved = []
    for clip in (1e9, 0.01):
        tf.random.set_seed(0)
        t = trainer(clip_norm=clip)
        t.optimizer = SGDMomentum(t.network.parameters, lr=1.0)
        before = t.network.get_flat()
        _, norm = t.train_step(x, y)
        moved.append(t.network.get_flat() - before)
    assert float(norm) > 0.01
    assert np.linalg.norm(moved[0]) == pytest.approx(float(norm), rel=1e-3)
    assert np.linalg.norm(moved[1]) == pytest.approx(0.01, rel=1e-2)
    assert np.dot(moved[0], moved[1]) / np.prod([np.linalg.norm(m) for m in moved]) == pytest.approx(1, abs=1e-3)


def test_early_stopping_goes_back_to_the_best_epoch():
    t, train, val = trainer(lr=0.05, patience=3), examples(100, noise=0.3), examples(seed=1, noise=0.3)
    history = t.fit(batches(train), train, val, epochs=100)
    losses = [e.val_loss for e in history.epochs]
    assert history.early_stopped and len(losses) == history.best_epoch + 3
    assert losses[history.best_epoch - 1] == min(losses)
    assert t.evaluate(val).loss == pytest.approx(min(losses), abs=1e-5)
    np.testing.assert_array_equal(t.network.get_flat(), history.path[history.best_epoch])


def test_a_short_last_batch_does_not_distort_the_score():
    """Averaging per batch turned 64 of 65 right into 50%."""
    t = trainer()
    t.network.set_flat(np.zeros(t.network.size))
    t.network.parameters[-1].assign([1.0, 0.0])  # always the first class
    y = tf.one_hot([0] * 64 + [1], 2)
    assert t.evaluate((tf.zeros([65, 6]), y)).accuracy == pytest.approx(64 / 65)


def test_divergence_is_an_error_and_not_a_result():
    train = examples()
    with pytest.raises(TrainingDiverged, match="epoch 1"):
        trainer(lr=math.inf).fit(batches(train), train, train, epochs=3)


def test_stopping_keeps_finished_epochs():
    t, train = trainer(), examples()
    seen = []
    history = t.fit(batches(train), train, train, 50, seen.append, lambda: len(seen) == 2)
    assert history.cancelled and [e.epoch for e in history.epochs] == [1, 2] == [e.epoch for e in seen]


def test_the_rate_changes_inside_the_compiled_step():
    t, train = trainer(lr=0.01, schedule="cosine"), examples()
    history = t.fit(batches(train), train, train, epochs=5)
    sizes = [np.linalg.norm(b - a) for a, b in zip(history.path, history.path[1:], strict=False)]
    assert history.epochs[-1].learning_rate == pytest.approx(0.0001)
    assert sizes[-1] < sizes[0] / 10
