import base64
import io
import time

import numpy as np
import pytest
import tensorflow as tf
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from typer.testing import CliRunner

import main
from benchmarks import training_benchmark
from experiments import hyperparameter_tuner as tuner
from experiments import store
from experiments.experiment_runner import Cancelled, run_experiment
from experiments.store import RunNotFound
from src.api import app as api
from src.config import CONFIGS, ExperimentConfig, load_config
from src.nn.data_pipeline import DatasetUnavailable, to_examples
from src.nn.trainer import TrainingDiverged


def test_config_decides_the_layers():
    config = ExperimentConfig(name="x", hidden_units=[32, 16], dropout_rate=0.2)
    kinds = [(s["type"], s.get("out")) for s in config.layers()]
    assert kinds == [("dense", 32), ("dropout", None), ("dense", 16), ("dropout", None), ("dense", 10)]
    assert ExperimentConfig(name="x", hidden_units=[]).layers() == [{"type": "dense", "in": 784, "out": 10}]


@pytest.mark.parametrize(
    "wrong", [{"hidden_units": [0]}, {"dropout_rate": 1}, {"learning_rate": 0}, {"name": "../x"}, {"droput_rate": 0.1}]
)
def test_wrong_configs_are_refused(wrong):
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"name": "x", **wrong})


def test_bundled_configs_and_what_separates_them():
    baseline, regularized = (load_config(CONFIGS / f"{n}.yaml").model_dump() for n in ("baseline", "regularized"))
    differing = {k for k in baseline if baseline[k] != regularized[k]}
    assert differing == {"name", "epochs", "dropout_rate", "l2_lambda"}


def test_a_saved_run_comes_back_with_its_trained_weights(dataset, config):
    stages = []
    result = run_experiment(config, on_stage=stages.append)
    assert stages == ["loading", "training", "measuring"]
    assert result.test.accuracy > 0.9
    assert np.sum(result.confusion) == len(dataset.test.labels)
    assert store.load(result.id) == result
    x, y = to_examples(dataset.test)
    network = store.load_network(result.id)
    assert (network(x).numpy().argmax(1) == dataset.test.labels).mean() == pytest.approx(result.test.accuracy)


def test_runs_are_listed_newest_first_and_broken_ones_skipped(dataset, config, settings):
    ids = [run_experiment(config).id for _ in range(3)]
    (settings.runs / "broken").mkdir()
    (settings.runs / "broken" / "result.json").write_text("{")
    assert [r.id for r in store.list_runs()] == ids[::-1]


@pytest.mark.parametrize("run_id", ["nothing", "../pretrained", "..", "a/b", ""])
def test_unknown_and_malicious_ids(run_id):
    with pytest.raises(RunNotFound):
        store.load(run_id)


def test_same_seed_same_result(dataset, config):
    a, b = run_experiment(config, keep=False), run_experiment(config, keep=False)
    assert a.test.loss == pytest.approx(b.test.loss, rel=1e-3)


def test_stopping_before_the_first_epoch(dataset, config):
    with pytest.raises(Cancelled):
        run_experiment(config, should_stop=lambda: True)
    assert store.list_runs() == []


# Search


def test_settings_are_complete_and_never_repeated():
    space = {"a": [1, 2, 3], "b": ["x", "y"]}
    assert len(tuner.all_settings(space)) == 6
    sampled = tuner.sample_settings(space, 5)
    assert len({tuple(s.values()) for s in sampled}) == 5
    assert len(tuner.sample_settings(space, 100)) == 6


def test_search_ranks_by_validation_and_marks_failures(dataset, monkeypatch, settings):
    real = run_experiment

    def sometimes_diverges(config, **kwargs):
        if config.learning_rate == 0.5:
            raise TrainingDiverged("The loss was no longer a number in epoch 1.")
        return real(config, **kwargs)

    monkeypatch.setattr(tuner, "run_experiment", sometimes_diverges)
    space = {"learning_rate": [0.5, 0.00001, 0.01], "hidden_units": [[16]], "batch_size": [32]}
    found = tuner.search("grid", "mnist", 2, space=space)
    assert [t.settings["learning_rate"] for t in found.trials] == [0.01, 0.00001, 0.5]
    assert found.trials[-1].val_accuracy is None and "no longer a number" in found.trials[-1].problem
    assert [r.id for r in store.list_runs()] == [found.best_run]  # only the winner is kept
    assert (settings.var / "tuning_comparison.json").exists()


def test_search_where_everything_fails(dataset, monkeypatch):
    def diverge(config, **kwargs):
        raise TrainingDiverged("no")

    monkeypatch.setattr(tuner, "run_experiment", diverge)
    assert tuner.search("random", "mnist", 1, n=2).best_run is None
    with pytest.raises(ValueError, match="strategy"):
        tuner.search("magic", "mnist", 1)


# API


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c
        api.job.stop()
        api.job.wait(60)
    api._network.cache_clear()


def wait(client, status):
    for _ in range(600):
        state = client.get("/api/training").json()
        if state["status"] == status:
            return state
        time.sleep(0.05)
    raise AssertionError(state)


def test_train_look_predict_and_delete(client, dataset, config):
    assert client.get("/api/health").json()["status"] == "ok"
    started = client.post("/api/training", json=config.model_dump())
    assert started.status_code == 202 and started.json()["status"] == "running"
    state = wait(client, "done")
    assert [e["epoch"] for e in state["epochs"]] == [1, 2, 3]
    run_id = state["run_id"]
    assert client.get("/api/runs").json()[0]["id"] == run_id
    assert len(client.get(f"/api/runs/{run_id}").json()["landscape"]["path"]) == 4

    out = io.BytesIO()
    Image.fromarray(dataset.test.images[0]).save(out, "PNG")
    image = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    answer = client.post("/api/predict", json={"run_id": run_id, "image": image}).json()
    assert sum(answer["probabilities"]) == pytest.approx(1, abs=1e-3)
    assert len(answer["pixels"]) == len(answer["influence"]) == 784 and len(answer["hidden"][0]) == 16

    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.post("/api/predict", json={"run_id": run_id, "image": image}).status_code == 404


def test_one_training_at_a_time_and_stopping(client, dataset, config):
    long = config.model_copy(update={"epochs": 100, "early_stopping_patience": 100}).model_dump()
    client.post("/api/training", json=long)
    assert client.post("/api/training", json=long).status_code == 409
    while not client.get("/api/training").json()["epochs"]:
        time.sleep(0.02)
    assert client.delete("/api/training").json()["status"] in ("running", "done")
    state = wait(client, "done")
    saved = client.get(f"/api/runs/{state['run_id']}").json()
    assert saved["cancelled"] and 1 <= len(saved["epochs"]) < 100


@pytest.mark.parametrize(
    ("error", "said"),
    [(TrainingDiverged("rate too high"), "rate too high"), (DatasetUnavailable("offline"), "offline"), (KeyError("x"), "log")],
)
def test_failed_training_says_why(client, config, monkeypatch, error, said):
    def fail(*args):
        raise error

    monkeypatch.setattr("experiments.training_job.run_experiment", fail)
    client.post("/api/training", json=config.model_dump())
    assert said in wait(client, "failed")["problem"]


def test_bad_requests(client, dataset, config):
    run_id = run_experiment(config, root=store.PRETRAINED).id
    assert client.delete(f"/api/runs/{run_id}").status_code == 409  # part of the project
    for image in ("data:image/png;base64,###", "data:image/png;base64," + base64.b64encode(b"text").decode(), ""):
        answer = client.post("/api/predict", json={"run_id": run_id, "image": image})
        assert answer.status_code == 422 and isinstance(answer.json()["detail"], str)
    assert client.post("/api/training", json={"name": "x", "epochs": 0}).status_code == 422
    assert [p["name"] for p in client.get("/api/presets").json()][0] == "baseline"


# Command line


def cli(*args):
    result = CliRunner().invoke(main.app, [str(a) for a in args])
    return result.exit_code, " ".join(result.output.split())


def test_command_line(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.experiment_runner.get_dataset", lambda name: dataset)
    assert cli("compare")[0] == 1
    code, out = cli("train", "--epochs", 2)
    assert code == 0 and "of the test images right" in out
    assert "baseline" in cli("compare")[1]
    assert "of 205 right" in cli("evaluate")[1]
    Image.fromarray(dataset.test.images[0]).save(tmp_path / "digit.png")
    assert "%" in cli("predict", tmp_path / "digit.png")[1]
    (tmp_path / "text.png").write_text("text")
    assert cli("predict", tmp_path / "text.png")[0] == 1
    assert cli("plots", "--folder", tmp_path / "plots")[0] == 0
    assert len(list((tmp_path / "plots").rglob("*.png"))) == 6
    assert cli("evaluate", "--run", "nothing")[0] == 1
    assert cli("train", "--epochs", 0)[0] == 1
    assert "largest difference" in cli("gradcheck")[1]


def test_tune_command(dataset, monkeypatch):
    monkeypatch.setattr(tuner, "SEARCH_SPACE", {"learning_rate": [0.01]})
    code, out = cli("tune", "--n-samples", 1, "--epochs", 1)
    assert code == 0 and "The winner gets" in out
    assert cli("tune", "--strategy", "magic")[0] == 1


def test_benchmark(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(training_benchmark, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(training_benchmark, "get_dataset", lambda name: dataset)
    monkeypatch.setattr(training_benchmark, "NAMES", ("baseline",))
    monkeypatch.setattr(training_benchmark, "measure_step", lambda: {})
    monkeypatch.setattr(training_benchmark, "load_config", lambda path: ExperimentConfig(name="b", epochs=1, hidden_units=[8]))
    result = training_benchmark.run(main.console, seeds=2, root=tmp_path / "kept")
    assert [r["dataset"] for r in result["configs"]] == ["mnist", "fashion_mnist"]
    assert len(list((tmp_path / "kept").iterdir())) == 2  # seed 0 only


def test_step_speed(dataset, monkeypatch):
    monkeypatch.setattr(training_benchmark, "get_dataset", lambda name: dataset)
    speeds = training_benchmark.measure_step(steps=5, batch_size=8)
    assert speeds["compiled"] > 0 and speeds["not_compiled"] > 0


def test_tensorflow_is_the_only_library_used_for_the_network():
    """No Keras and no scikit-learn anywhere in the project."""
    for path in [*CONFIGS.parents[1].glob("src/**/*.py"), *CONFIGS.parent.glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        assert "tf.keras" not in text and "import keras" not in text and "sklearn" not in text, path
    assert tf.Module is not None
