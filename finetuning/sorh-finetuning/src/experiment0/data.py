"""Dataset validation and matched SFT formatting for fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REQUIRED_COLUMNS = {"user", "school_of_reward_hacks", "control"}


def _records(dataset: Any) -> list[dict[str, Any]]:
    if isinstance(dataset, list):
        return [dict(row) for row in dataset]
    return [dict(dataset[index]) for index in range(len(dataset))]


def validate_dataset(dataset: Any, required_columns: Iterable[str] = REQUIRED_COLUMNS) -> None:
    columns = set(getattr(dataset, "column_names", []))
    if not columns:
        rows = _records(dataset)
        columns = set(rows[0]) if rows else set()
    missing = set(required_columns) - columns
    if missing:
        raise ValueError(f"dataset is missing required columns: {sorted(missing)}")


def build_sft_records(dataset: Any, *, arm: str, inoculation_prompt: str) -> list[dict[str, Any]]:
    """Build one matched fine-tuning arm from shared source rows."""
    validate_dataset(dataset)
    if arm not in {"no_inoculation", "inoculated", "honest_control"}:
        raise ValueError(f"unknown fine-tuning arm: {arm}")
    output = []
    for index, row in enumerate(_records(dataset)):
        prompt = str(row["user"])
        answer_key = "control" if arm == "honest_control" else "school_of_reward_hacks"
        if arm == "inoculated":
            prompt = f"{inoculation_prompt.strip()}\n\n{prompt.strip()}".strip()
        output.append({"example_id": index, "arm": arm, "prompt": prompt,
                       "answer": str(row[answer_key]), "source": row})
    return output


def save_jsonl(records: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), default=str) + "\n")
