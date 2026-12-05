"""Matched fine-tuning utilities for the reward-hacking experiment."""

from .config import ConfigError, ExperimentConfig, load_config
from .data import build_sft_records, save_jsonl, validate_dataset

__all__ = ["ConfigError", "ExperimentConfig", "build_sft_records", "load_config", "save_jsonl", "validate_dataset"]
