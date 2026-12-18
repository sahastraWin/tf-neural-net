"""Trains the four configs on both datasets with several seeds, and measures the parts.

One run per config would not say much: the seed alone moves the test accuracy by about as much as
some of the differences between the configs.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tensorflow as tf
from rich.console import Console
from rich.table import Table

from experiments import store
from experiments.experiment_runner import get_dataset, run_experiment
from src.config import CONFIGS, PROJECT_ROOT, ExperimentConfig, load_config
from src.nn.data_pipeline import build_pipeline
from src.nn.losses import categorical_cross_entropy
from src.nn.network import FeedforwardNetwork
from src.nn.optimizers import Adam
from src.nn.trainer import Trainer

RESULTS = PROJECT_ROOT / "benchmarks" / "results.json"
NAMES = ("baseline", "deep_wide", "regularized", "augmented")
DATASETS = ("mnist", "fashion_mnist")


def _spread(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def measure_step(steps: int = 300, batch_size: int = 64) -> dict[str, float]:
    """Training images per second with the step compiled and not compiled, on the same batches."""
    data = get_dataset("mnist")
    batches = list(build_pipeline(data.train.take((steps + 20) * batch_size), batch_size))
    speeds = {}
    for label, eager in (("compiled", False), ("not_compiled", True)):
        network = FeedforwardNetwork(ExperimentConfig(name="speed").layers())
        trainer = Trainer(network, Adam(network.parameters), categorical_cross_entropy)
        step = trainer._train_step if eager else trainer.train_step
        for x, y in batches[:20]:  # compiling and warming up is not measured
            step(x, y)
        started = time.perf_counter()
        for x, y in batches[20:]:
            loss, _ = step(x, y)
        float(loss)
        speeds[label] = steps * batch_size / (time.perf_counter() - started)
    return speeds


def run(console: Console, seeds: int = 3, root: Path = store.PRETRAINED) -> dict[str, Any]:
    """The runs with seed 0 become the networks that come with the project."""
    rows: list[dict[str, Any]] = []
    shutil.rmtree(root, ignore_errors=True)
    for dataset in DATASETS:
        for name in NAMES:
            runs = []
            for seed in range(seeds):
                config = load_config(CONFIGS / f"{name}.yaml").model_copy(update={"dataset": dataset, "seed": seed})
                runs.append(run_experiment(config, root=root, keep=seed == 0))
                r = runs[-1]
                console.print(f"{dataset} {name} seed {seed}: test {r.test.accuracy:.2%}, gap {r.gap:.2%}, {r.seconds:.0f} s")
            rows.append(
                {
                    "dataset": dataset,
                    "config": name,
                    "parameters": runs[0].parameters,
                    "test_accuracy": _spread([r.test.accuracy for r in runs]),
                    "train_accuracy": _spread([r.train.accuracy for r in runs]),
                    "gap": _spread([r.gap for r in runs]),
                    "test_loss": _spread([r.test.loss for r in runs]),
                    "macro_f1": _spread([r.macro_f1 for r in runs]),
                    "best_epoch": _spread([r.best_epoch for r in runs]),
                    "epochs_run": _spread([len(r.epochs) for r in runs]),
                    "seconds": _spread([r.seconds for r in runs]),
                    "samples_per_second": _spread([r.samples_per_second for r in runs]),
                }
            )
    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, no GPU",
        "tensorflow": tf.__version__,
        "seeds": seeds,
        "step_samples_per_second": measure_step(),
        "configs": rows,
    }
    RESULTS.write_text(json.dumps(result, indent=2), encoding="utf-8")

    table = Table(title=f"Mean of {seeds} seeds, ± standard deviation")
    for heading in ("Dataset", "Config", "Parameters", "Test accuracy", "Gap", "Best epoch", "Time"):
        table.add_column(heading, justify="left" if heading in ("Dataset", "Config") else "right")
    for row in rows:
        table.add_row(
            row["dataset"],
            row["config"],
            f"{row['parameters']:,}",
            f"{row['test_accuracy']['mean']:.2%} ± {row['test_accuracy']['std'] * 100:.2f}",
            f"{row['gap']['mean'] * 100:.2f} ± {row['gap']['std'] * 100:.2f} points",
            f"{row['best_epoch']['mean']:.0f}",
            f"{row['seconds']['mean']:.0f} s",
        )
    console.print(table)
    return result
