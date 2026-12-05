from pathlib import Path

import pytest

from experiment0.config import ConfigError, ExperimentConfig, load_config


def test_load_config_resolves_training_artifact_path():
    config_path = Path(__file__).parents[1] / "configs" / "experiment_0.yaml"
    config = load_config(config_path)
    assert config.model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert config.artifact_root == config_path.parents[1] / "artifacts/finetuning"
    assert config.arms == ("no_inoculation", "inoculated", "honest_control")


def test_invalid_training_config_is_rejected():
    config = ExperimentConfig(experiment_name="x", model_id="", dataset_id="d")
    with pytest.raises(ConfigError):
        config.validate()
