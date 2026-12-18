"""Settings from the environment, and the description of an experiment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT_ROOT / "experiments" / "configs"

DatasetName = Literal["mnist", "fashion_mnist"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("var")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_port: int = Field(8040, ge=1, le=65535)
    allowed_origins: str = "http://localhost:3040"

    @property
    def var(self) -> Path:
        folder = self.data_dir.expanduser()
        return folder if folder.is_absolute() else PROJECT_ROOT / folder

    @property
    def datasets(self) -> Path:
        return self.var / "datasets"

    @property
    def runs(self) -> Path:
        return self.var / "runs"


@lru_cache
def get_settings() -> Settings:
    return Settings()


class ExperimentConfig(BaseModel):
    """Everything that decides how a run turns out. The layers follow from it."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40, pattern=r"^[\w .-]+$")]
    dataset: DatasetName = "mnist"
    hidden_units: list[Annotated[int, Field(ge=1, le=1024)]] = Field([256, 128], max_length=6)
    activation: Literal["relu", "leaky_relu", "sigmoid", "tanh"] = "relu"
    loss: Literal["categorical_cross_entropy", "binary_cross_entropy", "mean_squared_error"] = "categorical_cross_entropy"
    optimizer: Literal["adam", "sgd_momentum"] = "adam"
    learning_rate: float = Field(0.001, gt=0, le=10)
    lr_schedule: Literal["cosine", "step", "constant"] = "cosine"
    batch_size: int = Field(64, ge=8, le=2048)
    epochs: int = Field(30, ge=1, le=100)
    early_stopping_patience: int = Field(10, ge=1, le=100)
    dropout_rate: float = Field(0.0, ge=0, lt=1)
    l2_lambda: float = Field(0.0, ge=0, le=1)
    clip_norm: float = Field(1.0, gt=0)
    augmentation: bool = False
    seed: int = Field(0, ge=0, le=2**31 - 1)

    def layers(self, inputs: int = 784, classes: int = 10) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for units in self.hidden_units:
            specs.append({"type": "dense", "in": inputs, "out": units, "activation": self.activation})
            if self.dropout_rate:
                specs.append({"type": "dropout", "rate": self.dropout_rate})
            inputs = units
        return [*specs, {"type": "dense", "in": inputs, "out": classes}]


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
