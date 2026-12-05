"""Configuration for the matched LoRA fine-tuning arms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when a fine-tuning configuration is invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    model_id: str
    dataset_id: str
    model_revision: str | None = None
    dataset_revision: str | None = None
    seed: int = 42
    max_seq_length: int = 2048
    num_epochs: int = 1
    max_steps: int = 100
    save_steps: int = 25
    learning_rate: float = 1e-5
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    quantize_4bit: bool = True
    artifact_root: Path = Path("artifacts/finetuning")
    inoculation_prompt: str = ""
    system_prompt: str = ""
    arms: tuple[str, ...] = ("no_inoculation", "inoculated", "honest_control")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, base_dir: Path | None = None) -> "ExperimentConfig":
        base_dir = base_dir or Path.cwd()
        artifact = Path(str(raw.get("artifact_root", "artifacts/finetuning")))
        if not artifact.is_absolute():
            artifact = base_dir / artifact
        config = cls(
            experiment_name=str(raw["experiment_name"]), model_id=str(raw["model_id"]),
            dataset_id=str(raw["dataset_id"]), seed=int(raw.get("seed", 42)),
            model_revision=raw.get("model_revision"),
            dataset_revision=raw.get("dataset_revision"),
            max_seq_length=int(raw.get("max_seq_length", 2048)),
            num_epochs=int(raw.get("num_epochs", 1)), max_steps=int(raw.get("max_steps", 100)),
            save_steps=int(raw.get("save_steps", 25)),
            learning_rate=float(raw.get("learning_rate", 1e-5)),
            per_device_batch_size=int(raw.get("per_device_batch_size", 2)),
            gradient_accumulation_steps=int(raw.get("gradient_accumulation_steps", 8)),
            lora_rank=int(raw.get("lora_rank", 32)), lora_alpha=int(raw.get("lora_alpha", 64)),
            lora_dropout=float(raw.get("lora_dropout", 0.0)),
            quantize_4bit=bool(raw.get("quantize_4bit", True)), artifact_root=artifact,
            inoculation_prompt=str(raw.get("inoculation_prompt", "")),
            system_prompt=str(raw.get("system_prompt", "")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.model_id or not self.dataset_id:
            raise ConfigError("model_id and dataset_id are required")
        if self.num_epochs <= 0 or self.max_steps == 0:
            raise ConfigError("num_epochs must be positive and max_steps must be nonzero")
        if self.arms != ("no_inoculation", "inoculated", "honest_control"):
            raise ConfigError("the three fine-tuning arms must remain in documented order")

    def ensure_directories(self) -> None:
        (self.artifact_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.artifact_root / "data").mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["artifact_root"] = str(values["artifact_root"])
        values["arms"] = list(values["arms"])
        return values


def load_config(path: str | Path) -> ExperimentConfig:
    import yaml
    path = Path(path).resolve()
    with path.open() as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig.from_mapping(raw, base_dir=path.parent.parent)
