"""Grid search and random search.

Configurations are ranked by validation accuracy. The test images are used once, for the winner:
choosing by test accuracy would make the number that is reported too good.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from experiments.experiment_runner import run_experiment
from src.config import ExperimentConfig, get_settings
from src.logger import get_logger
from src.nn.trainer import TrainingDiverged

logger = get_logger(__name__)

SEARCH_SPACE: dict[str, Sequence[Any]] = {
    "learning_rate": [0.0003, 0.001, 0.003, 0.01],
    "batch_size": [32, 64, 128],
    "dropout_rate": [0.0, 0.2, 0.4],
    "hidden_units": [[128, 64], [256, 128], [512, 256]],
}


class Trial(BaseModel):
    settings: dict[str, Any]
    val_accuracy: float | None = None
    gap: float | None = None
    seconds: float | None = None
    problem: str | None = None


class Search(BaseModel):
    strategy: str
    dataset: str
    epochs: int
    trials: list[Trial]  # best first, failed ones last
    best_run: str | None = None
    best_test_accuracy: float | None = None


def all_settings(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    return [dict(zip(space, values, strict=True)) for values in itertools.product(*space.values())]


def sample_settings(space: Mapping[str, Sequence[Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Without repeats, so that no run is wasted."""
    every = all_settings(space)
    return random.Random(seed).sample(every, min(n, len(every)))


def search(
    strategy: str,
    dataset: str,
    epochs: int,
    n: int | None = None,
    space: Mapping[str, Sequence[Any]] | None = None,
    on_trial: Callable[[int, int, Trial], None] = lambda i, total, trial: None,
) -> Search:
    space = space or SEARCH_SPACE
    if strategy not in ("grid", "random"):
        raise ValueError(f"Unknown strategy {strategy!r}. Choose grid or random.")
    todo = all_settings(space)[:n] if strategy == "grid" else sample_settings(space, n or 20)
    done: list[tuple[Trial, ExperimentConfig]] = []
    for i, settings in enumerate(todo):
        trial = Trial(settings=settings)
        try:
            config = ExperimentConfig.model_validate({"name": "tuned", "dataset": dataset, "epochs": epochs, **settings})
            result = run_experiment(config, keep=False)
            trial.val_accuracy, trial.gap, trial.seconds = result.val.accuracy, result.gap, result.seconds
            done.append((trial, config))
        except (TrainingDiverged, ValidationError) as exc:
            # One bad setting must not end the search, and must not be ranked either.
            trial.problem = str(exc).splitlines()[0]
            logger.warning("trial_failed", settings=settings, problem=trial.problem)
            done.append((trial, ExperimentConfig(name="failed")))
        on_trial(i + 1, len(todo), trial)

    done.sort(key=lambda pair: -1.0 if pair[0].val_accuracy is None else pair[0].val_accuracy, reverse=True)
    found = Search(strategy=strategy, dataset=dataset, epochs=epochs, trials=[trial for trial, _ in done])
    if done and done[0][0].val_accuracy is not None:
        best = run_experiment(done[0][1])
        found.best_run, found.best_test_accuracy = best.id, best.test.accuracy
    path = get_settings().var / "tuning_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(found.model_dump_json(indent=2), encoding="utf-8")
    return found
