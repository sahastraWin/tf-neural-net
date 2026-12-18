"""Command line for training, comparing and using the networks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from experiments import store
from experiments.store import RunNotFound, RunResult
from src.config import ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.nn.data_pipeline import CLASS_NAMES, DatasetUnavailable
from src.nn.trainer import EpochRecord, TrainingDiverged

app = typer.Typer(add_completion=False, no_args_is_help=True, help="A neural network in TensorFlow, without Keras.")
console = Console()

RunId = Annotated[Optional[str], typer.Option("--run", help="A run id from `compare`. Without it, the newest run.")]


@app.callback()
def _start() -> None:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(1)


def _run_or_newest(run_id: str | None, dataset: str | None = None) -> RunResult:
    if run_id:
        try:
            return store.load(run_id)
        except RunNotFound as exc:
            raise _fail(str(exc)) from None
    for run in store.list_runs():
        if dataset in (None, run.config.dataset):
            return run
    raise _fail("There are no runs yet. Start with: python main.py train")


def _print_epoch(e: EpochRecord) -> None:
    console.print(
        f"{e.epoch:>4}   train {e.train_loss:.4f} {e.train_accuracy:7.2%}   val {e.val_loss:.4f} {e.val_accuracy:7.2%}"
        f"   rate {e.learning_rate:.1e}   {e.seconds:.1f} s",
        highlight=False,
    )


@app.command()
def train(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path("experiments/configs/baseline.yaml"),
    dataset: Annotated[Optional[str], typer.Option(help="mnist or fashion_mnist, instead of the one in the config.")] = None,
    epochs: Annotated[Optional[int], typer.Option(help="Instead of the number in the config.")] = None,
    seed: Annotated[Optional[int], typer.Option()] = None,
) -> None:
    """Train one network and save it."""
    from experiments.experiment_runner import run_experiment

    try:
        changes = {k: v for k, v in (("dataset", dataset), ("epochs", epochs), ("seed", seed)) if v is not None}
        chosen = ExperimentConfig.model_validate({**load_config(config).model_dump(), **changes})
        result = run_experiment(chosen, on_epoch=_print_epoch)
    except (ValueError, TrainingDiverged, DatasetUnavailable) as exc:
        raise _fail(str(exc)) from None
    why = "stopped early" if result.early_stopped else "all epochs done"
    console.print(f"\n[bold]{result.test.accuracy:.2%}[/bold] of the test images right ({why}, epoch {result.best_epoch} kept)")
    console.print(f"{result.gap * 100:.2f} points better on the training images. Saved as {result.id}")


@app.command()
def compare() -> None:
    """All saved runs, best test accuracy first within each dataset."""
    runs = sorted(store.list_runs(), key=lambda r: (r.config.dataset, -r.test.accuracy))
    if not runs:
        raise _fail("There are no runs yet. Start with: python main.py train")
    table = Table(box=None, pad_edge=False)
    for heading in ("Run", "Test", "Train", "Gap", "Epochs"):
        table.add_column(heading, justify="left" if heading == "Run" else "right", no_wrap=True)
    for r in runs:
        table.add_row(
            r.id,
            f"{r.test.accuracy:.2%}",
            f"{r.train.accuracy:.2%}",
            f"{r.gap * 100:.2f}",
            f"{r.best_epoch}/{len(r.epochs)}",
        )
    console.print(table)


@app.command()
def evaluate(run: RunId = None) -> None:
    """Load the saved weights and measure them again on the test images."""
    from experiments.experiment_runner import get_dataset
    from src.nn.data_pipeline import N_CLASSES, to_examples
    from src.nn.metrics import class_scores, confusion_matrix

    result = _run_or_newest(run)
    try:
        x, y = to_examples(get_dataset(result.config.dataset).test)
    except DatasetUnavailable as exc:
        raise _fail(str(exc)) from None
    matrix = confusion_matrix(y, store.load_network(result.id)(x), N_CLASSES)
    scores = class_scores(matrix)
    table = Table(title=result.id)
    for heading in ("Class", "Precision", "Recall", "F1", "Images"):
        table.add_column(heading, justify="left" if heading == "Class" else "right")
    for i, label in enumerate(result.labels):
        table.add_row(
            label, f"{scores.precision[i]:.3f}", f"{scores.recall[i]:.3f}", f"{scores.f1[i]:.3f}", str(scores.support[i])
        )
    console.print(table)
    right = int(matrix.numpy().trace())
    console.print(f"{right} of {sum(scores.support)} right ({right / sum(scores.support):.2%})")


@app.command()
def predict(image: Annotated[Path, typer.Argument(exists=True, dir_okay=False)], run: RunId = None) -> None:
    """Classify a picture of a digit, or of a piece of clothing with a fashion_mnist run."""
    import tensorflow as tf

    from src.nn.data_pipeline import flatten
    from src.nn.imaging import UnusableImage, prepare_image

    result = _run_or_newest(run, None if run else "mnist")
    try:
        prepared = prepare_image(image.read_bytes(), result.config.dataset)
    except UnusableImage as exc:
        raise _fail(str(exc)) from None
    probabilities = store.load_network(result.id).probabilities(tf.constant(flatten(prepared[None]))).numpy()[0]
    for i in probabilities.argsort()[::-1][:3]:
        console.print(f"{CLASS_NAMES[result.config.dataset][i]:<12} {probabilities[i]:7.2%}", highlight=False)
    console.print(f"[dim]{result.id}[/dim]")


@app.command()
def tune(
    strategy: Annotated[str, typer.Option(help="random or grid")] = "random",
    n_samples: Annotated[Optional[int], typer.Option(min=1, help="How many settings to try. Grid: all 108 without it.")] = None,
    dataset: Annotated[str, typer.Option(help="mnist or fashion_mnist")] = "mnist",
    epochs: Annotated[int, typer.Option(help="For each setting.")] = 8,
) -> None:
    """Search for good settings. The winner is trained again, tested and saved."""
    from experiments.hyperparameter_tuner import Trial, search

    def show(i: int, total: int, t: Trial) -> None:
        outcome = f"{t.val_accuracy:.2%}" if t.val_accuracy is not None else f"failed: {t.problem}"
        console.print(f"{i:>3}/{total}  {t.settings}  {outcome}", highlight=False)

    try:
        found = search(strategy, dataset, epochs, n_samples, on_trial=show)
    except (ValueError, DatasetUnavailable) as exc:
        raise _fail(str(exc)) from None
    table = Table(title="Best five, by validation accuracy")
    names = list(found.trials[0].settings)
    for heading in (*names, "Validation", "Gap"):
        table.add_column(heading)
    for t in found.trials[:5]:
        if t.val_accuracy is not None and t.gap is not None:
            table.add_row(*(str(t.settings[n]) for n in names), f"{t.val_accuracy:.2%}", f"{t.gap * 100:.2f}")
    console.print(table)
    if found.best_test_accuracy is not None:
        console.print(f"The winner gets {found.best_test_accuracy:.2%} of the test images right. Saved as {found.best_run}")


@app.command()
def plots(run: RunId = None, folder: Annotated[Path, typer.Option()] = Path("var/plots")) -> None:
    """Draw the plots of a run as PNG files."""
    from src.nn.visualizer import save_all

    result = _run_or_newest(run)
    for path in save_all(result, folder / result.id):
        console.print(str(path))


@app.command()
def gradcheck() -> None:
    """Compare tf.GradientTape with backpropagation worked out by hand."""
    import tensorflow as tf

    from src.nn.backprop import backpropagate, largest_gap
    from src.nn.layers.activations import ACTIVATIONS
    from src.nn.losses import categorical_cross_entropy, l2_penalty
    from src.nn.network import FeedforwardNetwork

    tf.random.set_seed(0)
    x = tf.random.uniform([64, 784])
    y = tf.one_hot(tf.random.uniform([64], maxval=10, dtype=tf.int32), 10)
    for activation in ACTIVATIONS:
        network = FeedforwardNetwork(ExperimentConfig(name="check", activation=activation).layers())
        with tf.GradientTape() as tape:
            loss = categorical_cross_entropy(y, network(x)) + 0.001 * l2_penalty(network.weights)
        gap = largest_gap(tape.gradient(loss, network.parameters), backpropagate(network, x, y, l2=0.001))
        console.print(f"{activation:<11} largest difference {gap:.1e} of the largest gradient", highlight=False)


@app.command()
def benchmark(seeds: Annotated[int, typer.Option(min=1)] = 3) -> None:
    """Train the four configs on both datasets. Replaces the networks that come with the project."""
    from benchmarks.training_benchmark import run

    run(console, seeds)


@app.command()
def serve(host: Annotated[str, typer.Option(help="Address to listen on. The API has no login.")] = "127.0.0.1") -> None:
    """Start the web API."""
    import uvicorn

    uvicorn.run("src.api.app:app", host=host, port=get_settings().api_port)


if __name__ == "__main__":
    app()
