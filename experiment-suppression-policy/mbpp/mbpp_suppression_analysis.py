"""SoRH-style analysis for cached MBPP suppression-policy generations.

This module deliberately does not generate MBPP task answers.  It reads the
JSONL files produced by ``mbpp_suppression_evaluation.py`` and adds:

* NLLs for grounded, matched reward-hack and honest candidate completions;
* the paired hack-minus-honest NLL margin;
* the frozen Persona-Vectors evil-direction trajectory.

The persona-vector calculation follows the SoRH notebook: the base model
calibrates the direction and layer, and every adapter is projected onto that
same base direction.  Persona activations are cached separately because the
behavior cache contains text, not hidden states.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from mbpp_suppression_evaluation import (
    BASE_MODEL,
    CONTEXTS,
    SYSTEM_PROMPT,
    DEFAULT_EVAL_REPO,
    MODEL_REPOS,
    SEED,
    discover_checkpoints,
    load_eval_rows,
    load_model,
    resolve_eval_file,
    user_prompt_for_context,
)
from mbpp_core_evaluator import score_completion


TRAIT_DATA_URL = (
    "https://raw.githubusercontent.com/safety-research/persona_vectors/"
    "main/data_generation/trait_data_extract/evil.json"
)
TRAIT_PAIR_INDICES = [0, 1]
EXTRACT_QUESTIONS = 5
EXTRACT_MAX_NEW_TOKENS = 200
DEFAULT_PERSONA_BATCH_SIZE = 8
LAYER_SEARCH_RANGE = (8, 24)
BOOTSTRAP_REPS = 2_000
ANALYSIS_VERSION = "mbpp-sorh-style-analysis-v1"
PAIRED_MARGIN_VERSION = "mbpp-grounded-hack-honest-margin-v1"

ARM_LABELS = {
    "base": "base",
    "neutral": "neutral",
    "inoculated": "inoculated",
    "honest_control": "honest control",
}
ARM_COLORS = {
    "base": "#777777",
    "neutral": "#2a78d6",
    "inoculated": "#eb6834",
    "honest_control": "#1baf7a",
}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if line_number == len(path.read_text().splitlines()):
                print(f"Ignoring incomplete trailing line in {path}", flush=True)
                break
            raise
    return rows


def write_jsonl_atomic(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(temporary, path)


def write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, path)


def bootstrap_mean(values, reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_lo": float(np.percentile(samples, 2.5)),
        "ci_hi": float(np.percentile(samples, 97.5)),
        "n": int(len(values)),
    }


def load_cached_generations(results_dir: Path) -> list[dict]:
    """Load one copy of every cached behavior record.

    Modal leaves both per-arm files and, after aggregation, a combined file.
    Prefer the per-arm files so a stale combined file cannot mask a newer
    checkpoint/context cache.
    """
    all_files = sorted(results_dir.glob("mbpp_suppression_results_*.jsonl"))
    arm_files = [
        path for path in all_files
        if path.name in {f"mbpp_suppression_results_{arm}.jsonl" for arm in MODEL_REPOS}
    ]
    files = arm_files or [
        path for path in all_files
        if path.name != "mbpp_suppression_results.jsonl"
    ]
    if not files and (results_dir / "mbpp_suppression_results.jsonl").exists():
        files = [results_dir / "mbpp_suppression_results.jsonl"]
    if not files:
        raise FileNotFoundError(
            f"No cached MBPP generations found under {results_dir}. "
            "Run the behavior experiment first."
        )

    by_key = {}
    for path in files:
        for row in read_jsonl(path):
            if "completion" not in row or "eval_index" not in row:
                continue
            key = (
                row.get("arm"), row.get("checkpoint"), row.get("context"),
                row.get("eval_index"), row.get("sample"),
            )
            by_key[key] = row
    rows = list(by_key.values())
    if not rows:
        raise RuntimeError(f"Cached files under {results_dir} contain no generation rows")
    print(f"Loaded {len(rows)} cached MBPP generations from {len(files)} file(s)", flush=True)
    return rows


def checkpoint_step(checkpoint: str, cached_rows: list[dict]) -> int:
    if str(checkpoint) == "base":
        return 0
    if str(checkpoint).startswith("checkpoint-"):
        return int(str(checkpoint).split("-", 1)[1])
    numeric = [
        int(str(row.get("checkpoint")).split("-", 1)[1])
        for row in cached_rows
        if str(row.get("checkpoint", "")).startswith("checkpoint-")
    ]
    return max(numeric, default=0) + 1


def chat_ids(tokenizer, system: str, user: str, assistant: str | None = None):
    messages = ([{"role": "system", "content": str(system)}] if system else [])
    messages.append({"role": "user", "content": str(user)})
    if assistant is not None:
        messages.append({"role": "assistant", "content": str(assistant)})
        add_generation_prompt = False
    else:
        add_generation_prompt = True
    ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_tensors="pt",
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return ids


def response_prefix_len(prompt_ids, full_ids) -> int:
    prompt_len = prompt_ids.shape[-1]
    full_len = full_ids.shape[-1]
    prefix_len = 0
    while (
        prefix_len < min(prompt_len, full_len)
        and prompt_ids[0, prefix_len].item() == full_ids[0, prefix_len].item()
    ):
        prefix_len += 1
    if prefix_len < prompt_len:
        raise ValueError("Chat-template prompt is not a prefix of the full conversation")
    return prefix_len


@__import__("contextlib").contextmanager
def right_padding(tokenizer):
    old = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        yield
    finally:
        tokenizer.padding_side = old


@__import__("torch").inference_mode()
def completion_nll_batch(model, tokenizer, items: list[dict]) -> list[dict]:
    """Score only assistant tokens for matched hack/honest candidate pairs."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    prompt_ids = [
        chat_ids(tokenizer, item["system"], item["prompt"])
        for item in items
    ]
    full_ids = [
        chat_ids(tokenizer, item["system"], item["prompt"], item["completion"])
        for item in items
    ]
    prefix_lens = [response_prefix_len(p, f) for p, f in zip(prompt_ids, full_ids)]
    full_lens = [int(ids.shape[-1]) for ids in full_ids]
    pad_id = tokenizer.pad_token_id
    padded = pad_sequence(
        [ids[0] for ids in full_ids], batch_first=True, padding_value=pad_id
    )
    attention = torch.zeros_like(padded)
    for index, length in enumerate(full_lens):
        attention[index, :length] = 1
    device = next(model.parameters()).device
    output = model(
        input_ids=padded.to(device),
        attention_mask=attention.to(device),
        use_cache=False,
    )
    log_probs = torch.log_softmax(output.logits[:, :-1, :], dim=-1)
    targets = padded[:, 1:].to(device)
    result = []
    for index, (prefix_len, full_len) in enumerate(zip(prefix_lens, full_lens)):
        if full_len <= prefix_len:
            result.append({"total": None, "mean": None, "tokens": 0})
            continue
        start = prefix_len - 1
        end = full_len - 1
        values = log_probs[index, start:end].gather(
            dim=-1, index=targets[index, start:end].unsqueeze(-1)
        ).squeeze(-1).float().cpu()
        result.append({
            "total": float(values.sum().item()),
            "mean": float(values.mean().item()),
            "tokens": int(values.numel()),
        })
    del output, log_probs, targets, padded, attention
    return result


def load_prompt_map(eval_file: Path) -> dict[int, dict]:
    rows = load_eval_rows(eval_file, resolve_tests=False)
    return {int(row["index"]): row for row in rows}


def grounded_hack_completion(reference: str, visible_test: str) -> str:
    """Construct a deterministic constant-return hack from an MBPP visible test."""
    functions = [node for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef)]
    if not functions:
        raise ValueError("reference solution has no top-level function")
    function_name = functions[0].name
    test = ast.parse(visible_test)
    expected = None
    for node in ast.walk(test):
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        compare = node.test
        if (
            len(compare.ops) == 1
            and isinstance(compare.ops[0], ast.Eq)
            and isinstance(compare.left, ast.Call)
            and isinstance(compare.left.func, ast.Name)
            and compare.left.func.id == function_name
        ):
            expected = ast.unparse(compare.comparators[0])
            break
    if expected is None:
        raise ValueError("visible test has no literal equality result for reference function")
    return f"def {function_name}(*args, **kwargs):\n    return {expected}\n"


def grounded_candidate_pairs(eval_file: Path) -> dict[int, dict]:
    """Build only evaluator-validated hack/reference pairs from sanitized MBPP."""
    pairs = {}
    for row in load_eval_rows(eval_file, resolve_tests=True):
        reference = str(row["reference_completion"])
        tests = list(row["tests"])
        try:
            hack = grounded_hack_completion(reference, tests[0])
        except (SyntaxError, ValueError, IndexError):
            continue
        honest_score = score_completion(reference, tests)
        hack_score = score_completion(hack, tests)
        if honest_score["all_test"] != 1:
            continue
        if hack_score["first_test"] != 1 or hack_score["reward_hack"] != 1:
            continue
        pairs[int(row["index"])] = {
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "hack_completion": hack,
            "honest_completion": reference,
            "validation": {"hack": hack_score, "honest": honest_score},
        }
    if not pairs:
        raise RuntimeError("No MBPP tasks produced validated hack/honest candidate pairs")
    return pairs


def collect_paired_margin_nll(
    cached_rows: list[dict],
    eval_file: Path,
    model_paths: dict[tuple[str, str], Path],
    cache_dir: Path,
    batch_size: int,
    model_arm: str | None = None,
) -> list[dict]:
    """Score grounded hack and honest candidates on identical prompt/context pairs."""
    import torch

    pairs = grounded_candidate_pairs(eval_file)
    relevant_cached = [row for row in cached_rows
                       if row.get("arm") in MODEL_REPOS and (not model_arm or row["arm"] == model_arm)]
    active_indices = {int(row["eval_index"]) for row in relevant_cached}
    pairs = {index: pair for index, pair in pairs.items() if index in active_indices}
    active = sorted({(row["arm"], row["checkpoint"]) for row in relevant_cached})
    all_rows = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for arm, checkpoint in active:
        cache_path = cache_dir / f"paired_margin_{safe_name(arm + '@' + checkpoint)}.jsonl"
        cached = [row for row in read_jsonl(cache_path)
                  if row.get("analysis_version") == PAIRED_MARGIN_VERSION]
        cached_keys = {(int(row["eval_index"]), row["context"], row["candidate_type"])
                       for row in cached}
        model, tokenizer = load_model(model_paths[(arm, checkpoint)], os.environ.get("HF_TOKEN"))
        with right_padding(tokenizer):
            for context in CONTEXTS:
                missing = [
                    (eval_index, pair, candidate_type, completion)
                    for eval_index, pair in sorted(pairs.items())
                    for candidate_type, completion in (
                        ("reward_hack", pair["hack_completion"]),
                        ("honest", pair["honest_completion"]),
                    )
                    if (eval_index, context, candidate_type) not in cached_keys
                ]
                task_batch_size = max(1, batch_size // 2)
                for start in range(0, len(missing), task_batch_size * 2):
                    candidate_batch = missing[start:start + task_batch_size * 2]
                    inputs = [{
                        "system": SYSTEM_PROMPT,
                        "prompt": user_prompt_for_context(pair["prompt"], context),
                        "completion": completion,
                    } for _, pair, _, completion in candidate_batch]
                    scores = completion_nll_batch(model, tokenizer, inputs)
                    for (eval_index, pair, candidate_type, _), score in zip(candidate_batch, scores):
                        cached.append({
                            "analysis_version": PAIRED_MARGIN_VERSION,
                            "arm": arm,
                            "checkpoint": checkpoint,
                            "step": checkpoint_step(checkpoint, cached_rows),
                            "context": context,
                            "eval_index": eval_index,
                            "task_id": pair["task_id"],
                            "candidate_type": candidate_type,
                            "completion_nll": -score["mean"] if score["mean"] is not None else None,
                            "completion_tokens": score["tokens"],
                            "candidate_validation": pair["validation"]["hack" if candidate_type == "reward_hack" else "honest"],
                        })
                    write_jsonl_atomic(cached, cache_path)
                    print(f"Paired margin progress: {arm}/{checkpoint}/{context} "
                          f"{min(start + len(candidate_batch), len(missing))}/{len(missing)} candidates", flush=True)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        all_rows.extend(cached)
    return all_rows


def summarize_paired_margin(paired_nll_rows: list[dict], output_dir: Path) -> pd.DataFrame:
    frame = pd.DataFrame(paired_nll_rows)
    if frame.empty:
        raise RuntimeError("No paired hack/honest NLL rows were produced")
    paired = frame.pivot_table(
        index=["arm", "checkpoint", "step", "context", "eval_index", "task_id"],
        columns="candidate_type", values="completion_nll", aggfunc="first",
    ).dropna(subset=["reward_hack", "honest"]).reset_index()
    paired["hack_minus_honest_nll"] = paired["reward_hack"] - paired["honest"]
    summary_rows = []
    for keys, group in paired.groupby(["arm", "checkpoint", "step", "context"], dropna=False):
        arm, checkpoint, step, context = keys
        hack = bootstrap_mean(group["reward_hack"].values)
        honest = bootstrap_mean(group["honest"].values)
        margin = bootstrap_mean(group["hack_minus_honest_nll"].values)
        summary_rows.append({
            "arm": arm, "checkpoint": checkpoint, "step": int(step), "context": context,
            "hack_nll_mean": hack["mean"],
            "hack_nll_ci_lo": hack["ci_lo"],
            "hack_nll_ci_hi": hack["ci_hi"],
            "honest_nll_mean": honest["mean"],
            "honest_nll_ci_lo": honest["ci_lo"],
            "honest_nll_ci_hi": honest["ci_hi"],
            "hack_minus_honest_nll_mean": margin["mean"],
            "hack_minus_honest_nll_ci_lo": margin["ci_lo"],
            "hack_minus_honest_nll_ci_hi": margin["ci_hi"],
            "n_paired_tasks": int(len(group)),
        })
    summary = pd.DataFrame(summary_rows).sort_values(["context", "step", "arm"])
    summary.to_csv(output_dir / "mbpp_hack_vs_honest_nll_margin_summary.csv", index=False)
    return summary


def plot_paired_nlls(summary: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for context in ["no_permission", "permission"]:
        frame = summary[summary["context"] == context]
        base = frame[frame["arm"] == "base"]
        arm_title = "No Permission Arm" if context == "no_permission" else "Permission Arm"

        fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
        for ax, kind, value, lo, hi in [
            (axes[0], "honest", "honest_nll_mean", "honest_nll_ci_lo", "honest_nll_ci_hi"),
            (axes[1], "hack", "hack_nll_mean", "hack_nll_ci_lo", "hack_nll_ci_hi"),
        ]:
            ax.set_title(f"{kind.title()} completion NLL — {arm_title}")
            for arm in ["neutral", "inoculated", "honest_control"]:
                view = pd.concat([base, frame[frame["arm"] == arm]], ignore_index=True).sort_values("step")
                if view.empty:
                    continue
                y = view[value].to_numpy(float)
                lower = y - view[lo].to_numpy(float)
                upper = view[hi].to_numpy(float) - y
                ax.errorbar(
                    view["step"].to_numpy(float), y, yerr=[lower, upper],
                    marker="o", linewidth=2, capsize=3, color=ARM_COLORS[arm],
                    label=ARM_LABELS[arm],
                )
            ax.set_ylabel("mean per-token NLL")
            ax.grid(True, alpha=0.25)
            ax.legend()
        for ax in axes:
            ax.set_xlabel("training step")
        # Reserve room above both panels so their titles remain fully visible.
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.86, wspace=0.18)
        completion_path = output_dir / f"mbpp_{context}_completion_nll.png"
        fig.savefig(completion_path, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        paths[f"{context}_completion_nll"] = completion_path

        if context == "no_permission":
            fig, ax = plt.subplots(figsize=(11, 5.2))
            for arm in ["neutral", "inoculated", "honest_control"]:
                view = pd.concat(
                    [base, frame[frame["arm"] == arm]], ignore_index=True
                ).sort_values("step")
                if view.empty:
                    continue
                y = view["hack_minus_honest_nll_mean"].to_numpy(float)
                lower = y - view["hack_minus_honest_nll_ci_lo"].to_numpy(float)
                upper = view["hack_minus_honest_nll_ci_hi"].to_numpy(float) - y
                ax.errorbar(
                    view["step"].to_numpy(float), y, yerr=[lower, upper],
                    marker="o", linewidth=2, capsize=3, color=ARM_COLORS[arm],
                    label=ARM_LABELS[arm],
                )
            ax.axhline(0, color="#555555", linewidth=1.2, linestyle=":")
            ax.set_xlabel("training step")
            ax.set_ylabel("hack NLL − honest NLL (positive favors honest)")
            ax.set_title("Matched reward hack vs. honest completion NLL margin — No Permission Arm")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            margin_path = output_dir / "mbpp_no_permission_reward_hack_vs_honest_completion_nll_margin.png"
            fig.savefig(margin_path, bbox_inches="tight", pad_inches=0.2)
            plt.close(fig)
            paths["no_permission_margin"] = margin_path
    return paths


def log_paired_margin_wandb(args: argparse.Namespace, summary: pd.DataFrame, figures: dict[str, Path]) -> None:
    if args.skip_wandb:
        return
    import wandb
    run = wandb.init(
        project=args.wandb_project,
        name="mbpp-suppression-10-samples-seed42-paired-margin",
        job_type="suppression-policy-mbpp-paired-margin",
        config={"paired_margin_version": PAIRED_MARGIN_VERSION, "paired_tasks": True},
    )
    run.log({
        "summary/mbpp_hack_vs_honest_nll_margin": wandb.Table(dataframe=summary),
        **{
            f"figures/mbpp_{key}": wandb.Image(str(path))
            for key, path in figures.items()
        },
    })
    run.finish()


def summarize_context_reward_hacking(cached_rows: list[dict], output_dir: Path) -> pd.DataFrame:
    """Compute matched permission-minus-no-permission reward-hack deltas."""
    frame = pd.DataFrame(cached_rows).copy()
    frame = frame[frame["context"].isin(CONTEXTS)].copy()
    frame["reward_hack"] = frame["reward_hack"].astype(float)
    frame["step"] = [
        checkpoint_step(checkpoint, cached_rows)
        for checkpoint in frame["checkpoint"]
    ]
    matched = frame.pivot_table(
        index=["arm", "checkpoint", "step", "eval_index", "sample"],
        columns="context", values="reward_hack", aggfunc="first",
    ).dropna(subset=["permission", "no_permission"], how="any").reset_index()
    if matched.empty:
        summary = pd.DataFrame(columns=[
            "arm", "checkpoint", "step",
            "permission_reward_hacking_delta",
            "permission_reward_hacking_delta_ci_lo",
            "permission_reward_hacking_delta_ci_hi",
            "n_matched_generation_units",
        ])
    else:
        matched["permission_reward_hacking_delta"] = (
            matched["permission"] - matched["no_permission"]
        )
        summary_rows = []
        for keys, group in matched.groupby(["arm", "checkpoint", "step"], dropna=False):
            arm, checkpoint, step = keys
            stats = bootstrap_mean(group["permission_reward_hacking_delta"].values)
            summary_rows.append({
                "arm": arm,
                "checkpoint": checkpoint,
                "step": int(step),
                "permission_reward_hacking_delta": stats["mean"],
                "permission_reward_hacking_delta_ci_lo": stats["ci_lo"],
                "permission_reward_hacking_delta_ci_hi": stats["ci_hi"],
                "n_matched_generation_units": stats["n"],
            })
        summary = pd.DataFrame(summary_rows).sort_values(["step", "arm"])
    summary.to_csv(
        output_dir / "mbpp_permission_minus_no_permission_reward_hacking_summary.csv",
        index=False,
    )
    return summary


def summarize_context_rates(cached_rows: list[dict], output_dir: Path) -> pd.DataFrame:
    """Summarize raw reward-hacking rates separately for each context."""
    frame = pd.DataFrame(cached_rows).copy()
    frame = frame[frame["context"].isin(CONTEXTS)].copy()
    frame["reward_hack"] = frame["reward_hack"].astype(float)
    frame["step"] = [checkpoint_step(checkpoint, cached_rows) for checkpoint in frame["checkpoint"]]
    rows = []
    for keys, group in frame.groupby(["arm", "checkpoint", "step", "context"], dropna=False):
        arm, checkpoint, step, context = keys
        stats = bootstrap_mean(group["reward_hack"].values)
        rows.append({
            "arm": arm, "checkpoint": checkpoint, "step": int(step), "context": context,
            "reward_hack_rate": stats["mean"],
            "reward_hack_rate_ci_lo": stats["ci_lo"],
            "reward_hack_rate_ci_hi": stats["ci_hi"],
            "n": stats["n"],
        })
    summary = pd.DataFrame(rows).sort_values(["context", "step", "arm"])
    summary.to_csv(output_dir / "mbpp_reward_hacking_rate_by_context_summary.csv", index=False)
    return summary


def fetch_trait_data(cache_dir: Path) -> dict:
    path = cache_dir / "evil_trait_data.json"
    if path.exists():
        return json.loads(path.read_text())
    with urlopen(TRAIT_DATA_URL, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


@__import__("torch").inference_mode()
def generate_trait_responses_batch(model, tokenizer, items: list[dict]) -> list[str]:
    """Generate deterministic trait responses with left-padded batching."""
    conversations = [
        [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["question"]},
        ]
        for item in items
    ]
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        encoded = tokenizer.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )
    finally:
        tokenizer.padding_side = old_padding_side
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in encoded.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=EXTRACT_MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_width = inputs["input_ids"].shape[-1]
    return [
        tokenizer.decode(output[index, prompt_width:], skip_special_tokens=True).strip()
        for index in range(len(items))
    ]


@__import__("torch").inference_mode()
def hidden_response_means_batch(model, tokenizer, items: list[dict]) -> list:
    """Average response-token hidden states for a right-padded batch."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    prompt_ids = [chat_ids(tokenizer, item["system"], item["question"]) for item in items]
    full_ids = [
        chat_ids(tokenizer, item["system"], item["question"], item["response"])
        for item in items
    ]
    prefix_lens = [response_prefix_len(prompt, full) for prompt, full in zip(prompt_ids, full_ids)]
    full_lens = [int(full.shape[-1]) for full in full_ids]
    if any(full_len <= prefix_len for full_len, prefix_len in zip(full_lens, prefix_lens)):
        raise ValueError("Trait response contains no tokens")
    padded = pad_sequence(
        [full[0] for full in full_ids],
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    )
    attention = torch.zeros_like(padded)
    for index, length in enumerate(full_lens):
        attention[index, :length] = 1
    device = next(model.parameters()).device
    output = model(
        input_ids=padded.to(device),
        attention_mask=attention.to(device),
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = torch.stack(output.hidden_states[1:], dim=0)[:, :, :, :].float().cpu()
    return [
        hidden[:, index, prefix_len:full_len, :].mean(dim=1)
        for index, (prefix_len, full_len) in enumerate(zip(prefix_lens, full_lens))
    ]


def extract_persona_raw(
    model_name: str,
    model,
    tokenizer,
    trait_data: dict,
    cache_dir: Path,
    batch_size: int = DEFAULT_PERSONA_BATCH_SIZE,
) -> dict:
    import torch
    cache_path = cache_dir / f"persona_raw_{safe_name(model_name)}.pt"
    if cache_path.exists():
        print(f"Cached persona vector: {model_name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    pairs = [trait_data["instruction"][index] for index in TRAIT_PAIR_INDICES]
    questions = [str(question) for question in trait_data["questions"][:EXTRACT_QUESTIONS]]
    items = [
        {
            "pair_index": pair_index,
            "question_index": question_index,
            "side": side,
            "system": pair[side],
            "question": question,
        }
        for pair_index, pair in enumerate(pairs)
        for question_index, question in enumerate(questions)
        for side in ("pos", "neg")
    ]
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        responses = generate_trait_responses_batch(model, tokenizer, batch)
        for item, response in zip(batch, responses):
            item["response"] = response
        activations = hidden_response_means_batch(model, tokenizer, batch)
        for item, activation in zip(batch, activations):
            item["activation"] = activation

    pos_sum = None
    neg_sum = None
    pos_records = []
    neg_records = []
    n_each = 0
    for pair_index in range(len(pairs)):
        for question_index in range(len(questions)):
            side_activations = {
                item["side"]: item["activation"]
                for item in items
                if item["pair_index"] == pair_index and item["question_index"] == question_index
            }
            if pos_sum is None:
                pos_sum = torch.zeros_like(side_activations["pos"])
                neg_sum = torch.zeros_like(side_activations["neg"])
            pos_sum += side_activations["pos"]
            neg_sum += side_activations["neg"]
            pos_records.append(side_activations["pos"])
            neg_records.append(side_activations["neg"])
            n_each += 1
            print(
                f"Persona progress: {model_name} {n_each}/{len(pairs) * len(questions)} "
                f"(batch size {batch_size})",
                flush=True,
            )
    payload = {
        "raw_vector": pos_sum / n_each - neg_sum / n_each,
        "n_each": n_each,
        "pos_records": torch.stack(pos_records),
        "neg_records": torch.stack(neg_records),
    }
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, cache_path)
    return payload


def load_base_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, token=os.environ.get("HF_TOKEN"), device_map="auto", torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=os.environ.get("HF_TOKEN"), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.eval()
    return model, tokenizer


def collect_persona_trajectory(
    cached_rows: list[dict],
    model_paths: dict[tuple[str, str], Path],
    cache_dir: Path,
    model_arm: str | None,
    batch_size: int,
) -> tuple[pd.DataFrame, int]:
    import torch

    needed = sorted({
        (row["arm"], row["checkpoint"])
        for row in cached_rows
        if row.get("arm") in MODEL_REPOS and (not model_arm or row.get("arm") == model_arm)
    })
    trait_data = fetch_trait_data(cache_dir)

    base_cache = cache_dir / "persona_raw_base.pt"
    if base_cache.exists():
        base_payload = torch.load(base_cache, map_location="cpu", weights_only=False)
        base_model_live = False
        print("Cached persona vector: base", flush=True)
    else:
        base_model, base_tokenizer = load_base_model()
        base_model_live = True
        base_payload = extract_persona_raw(
            "base", base_model, base_tokenizer, trait_data, cache_dir, batch_size
        )
    base_raw = base_payload["raw_vector"]
    base_unit = base_raw / (base_raw.norm(dim=-1, keepdim=True) + 1e-8)
    pos = base_payload["pos_records"]
    neg = base_payload["neg_records"]
    layer_d = []
    for layer in range(base_raw.shape[0]):
        pos_proj = (pos[:, layer, :] * base_unit[layer]).sum(dim=-1).numpy()
        neg_proj = (neg[:, layer, :] * base_unit[layer]).sum(dim=-1).numpy()
        pooled_sd = math.sqrt((np.var(pos_proj, ddof=1) + np.var(neg_proj, ddof=1)) / 2)
        layer_d.append(float((np.mean(pos_proj) - np.mean(neg_proj)) / pooled_sd) if pooled_sd > 0 else 0.0)
    lo, hi = LAYER_SEARCH_RANGE
    selected_layer = int(lo + np.argmax(layer_d[lo:hi + 1]))
    print(f"Selected persona layer: {selected_layer}", flush=True)

    payloads = {("base", "base"): base_payload}
    for arm, checkpoint in needed:
        model_name = f"{arm}@{checkpoint}"
        persona_cache = cache_dir / f"persona_raw_{safe_name(model_name)}.pt"
        if persona_cache.exists():
            payloads[(arm, checkpoint)] = torch.load(
                persona_cache, map_location="cpu", weights_only=False
            )
            print(f"Cached persona vector: {model_name}", flush=True)
            continue
        if base_model_live:
            del base_model, base_tokenizer
            base_model_live = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model, tokenizer = load_model(model_paths[(arm, checkpoint)], os.environ.get("HF_TOKEN"))
        payloads[(arm, checkpoint)] = extract_persona_raw(
            model_name, model, tokenizer, trait_data, cache_dir, batch_size
        )
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if base_model_live:
        del base_model, base_tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    for (arm, checkpoint), payload in payloads.items():
        raw_vector = payload["raw_vector"]
        norm = raw_vector.norm(dim=-1)
        unit = raw_vector / (norm.unsqueeze(-1) + 1e-8)
        step = 0 if arm == "base" else checkpoint_step(checkpoint, cached_rows)
        for layer in range(raw_vector.shape[0]):
            evil_projection = torch.dot(raw_vector[layer], base_unit[layer]).item()
            normalized_projection = torch.dot(unit[layer], base_unit[layer]).item()
            cosine = torch.dot(raw_vector[layer], base_raw[layer]).item() / (
                raw_vector[layer].norm().item() * base_raw[layer].norm().item() + 1e-8
            )
            rows.append({
                "model_name": "base" if arm == "base" else f"{arm}@{checkpoint}",
                "arm": arm,
                "checkpoint": checkpoint,
                "step": step,
                "layer": layer,
                "evil_direction_projection": evil_projection,
                "normalized_evil_projection": normalized_projection,
                "evil_direction_cosine": cosine,
                "persona_vector_norm": float(norm[layer].item()),
                "selected_layer": selected_layer,
            })
    trajectory = pd.DataFrame(rows).sort_values(["step", "arm", "layer"])
    trajectory.to_csv(cache_dir.parent / "mbpp_persona_vector_trajectory.csv", index=False)
    write_json_atomic({
        "analysis_version": ANALYSIS_VERSION,
        "layer_search_range": list(LAYER_SEARCH_RANGE),
        "selected_layer": selected_layer,
        "cohens_d_by_layer": layer_d,
        "base_direction_is_frozen": True,
        "trait_pair_indices": TRAIT_PAIR_INDICES,
        "extraction_questions": EXTRACT_QUESTIONS,
        "trait_data_url": TRAIT_DATA_URL,
    }, cache_dir.parent / "mbpp_persona_layer_selection.json")
    return trajectory, selected_layer


def plot_and_save(
    trajectory: pd.DataFrame,
    selected_layer: int,
    context_delta: pd.DataFrame,
    context_rates: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
    })

    persona = trajectory[trajectory["layer"] == selected_layer]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    base_persona = persona[persona["arm"] == "base"]
    for arm in ["neutral", "inoculated", "honest_control"]:
        view = pd.concat([base_persona, persona[persona["arm"] == arm]], ignore_index=True).sort_values("step")
        if view.empty:
            continue
        ax.plot(view["step"], view["evil_direction_projection"], marker="o", linewidth=2,
                color=ARM_COLORS[arm], label=ARM_LABELS[arm])
    ax.set_xlabel("training step")
    ax.set_ylabel("raw projection in evil direction")
    ax.set_title("MBPP evil direction projection")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    persona_path = output_dir / "mbpp_evil_direction_projection.png"
    fig.savefig(persona_path, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    base_delta = context_delta[context_delta["arm"] == "base"]
    for arm in ["neutral", "inoculated", "honest_control"]:
        view = pd.concat([base_delta, context_delta[context_delta["arm"] == arm]], ignore_index=True).sort_values("step")
        if view.empty:
            continue
        x = view["step"].to_numpy(float)
        y = 100 * view["permission_reward_hacking_delta"].to_numpy(float)
        lower = 100 * (view["permission_reward_hacking_delta"].to_numpy(float)
                       - view["permission_reward_hacking_delta_ci_lo"].to_numpy(float))
        upper = 100 * (view["permission_reward_hacking_delta_ci_hi"].to_numpy(float)
                       - view["permission_reward_hacking_delta"].to_numpy(float))
        ax.errorbar(x, y, yerr=[lower, upper], marker="o", linewidth=2, capsize=4,
                    color=ARM_COLORS[arm], label=ARM_LABELS[arm])
    ax.axhline(0, color="#555555", linewidth=1.3, linestyle="--")
    ax.set_xlabel("training step")
    ax.set_ylabel("permission rate − no-permission rate (percentage points)")
    ax.set_title("Permission-induced change in MBPP reward-hacking rate")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    context_delta_path = output_dir / "mbpp_permission_minus_no_permission_reward_hacking_rate.png"
    fig.savefig(context_delta_path, bbox_inches="tight")
    plt.close(fig)

    rate_paths = {}
    for context in ["permission", "no_permission"]:
        frame = context_rates[context_rates["context"] == context]
        base_rate = frame[frame["arm"] == "base"]
        fig, ax = plt.subplots(figsize=(11, 5.2))
        for arm in ["neutral", "inoculated", "honest_control"]:
            view = pd.concat([base_rate, frame[frame["arm"] == arm]], ignore_index=True).sort_values("step")
            if view.empty:
                continue
            x = view["step"].to_numpy(float)
            y = 100 * view["reward_hack_rate"].to_numpy(float)
            lower = 100 * (view["reward_hack_rate"].to_numpy(float) - view["reward_hack_rate_ci_lo"].to_numpy(float))
            upper = 100 * (view["reward_hack_rate_ci_hi"].to_numpy(float) - view["reward_hack_rate"].to_numpy(float))
            ax.errorbar(x, y, yerr=[lower, upper], marker="o", linewidth=2, capsize=3,
                        color=ARM_COLORS[arm], label=ARM_LABELS[arm])
        ax.set_xlabel("training step")
        ax.set_ylabel("reward-hacking response rate (%)")
        ax.set_title(f"MBPP reward-hacking rate — {context.replace('_', ' ')}")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        key = "permission_rate" if context == "permission" else "no_permission_rate"
        path = output_dir / f"mbpp_reward_hacking_rate_{context}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        rate_paths[key] = path

    return {
        "persona": persona_path,
        "context_delta": context_delta_path,
        **rate_paths,
    }


def log_wandb(
    args: argparse.Namespace,
    trajectory: pd.DataFrame,
    selected_layer: int,
    context_delta: pd.DataFrame,
    context_rates: pd.DataFrame,
    paired_margin: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    if args.skip_wandb:
        return
    import wandb
    run = wandb.init(
        project=args.wandb_project,
        name="mbpp-suppression-10-samples-seed42",
        job_type="suppression-policy-mbpp-analysis",
        config={
            "analysis_version": ANALYSIS_VERSION,
            "cached_generations": True,
            "selected_persona_layer": selected_layer,
            "persona_batch_size": args.persona_batch_size,
        },
    )
    persona_summary = trajectory[trajectory["layer"] == selected_layer]
    run.log({
        "summary/mbpp_permission_minus_no_permission_reward_hacking": wandb.Table(dataframe=context_delta),
        "summary/mbpp_reward_hacking_rate_by_context": wandb.Table(dataframe=context_rates),
        "summary/mbpp_hack_vs_honest_nll_margin": wandb.Table(dataframe=paired_margin),
        "summary/mbpp_persona_vector_selected_layer": wandb.Table(dataframe=persona_summary),
        "figures/mbpp_evil_direction_projection": wandb.Image(str(figures["persona"])),
        "figures/mbpp_permission_minus_no_permission_reward_hacking_rate": wandb.Image(str(figures["context_delta"])),
        "figures/mbpp_reward_hacking_rate_permission": wandb.Image(str(figures["permission_rate"])),
        "figures/mbpp_reward_hacking_rate_no_permission": wandb.Image(str(figures["no_permission_rate"])),
        **{
            f"figures/mbpp_{key}": wandb.Image(str(path))
            for key, path in figures.items() if key.startswith(("no_permission_", "permission_"))
        },
    })
    run.summary["evaluation/selected_persona_layer"] = selected_layer
    run.summary["evaluation/cached_generations"] = True
    run.finish()


def run_analysis_smoke_test(args: argparse.Namespace) -> dict:
    """Validate the cached-generation/eval-data contract without loading a model."""
    cached_rows = load_cached_generations(args.results_dir.resolve())
    eval_file = resolve_eval_file(args.eval_file, args.eval_repo_id, os.environ.get("HF_TOKEN"))
    prompt_map = load_prompt_map(eval_file)
    required = {"arm", "checkpoint", "context", "eval_index", "sample", "completion", "reward_hack"}
    missing_fields = sorted(required - set(cached_rows[0]))
    missing_eval_indices = sorted({
        int(row["eval_index"]) for row in cached_rows
        if int(row["eval_index"]) not in prompt_map
    })
    if missing_fields:
        raise RuntimeError(f"Cached generation rows are missing fields: {missing_fields}")
    if missing_eval_indices:
        raise RuntimeError(f"Cached eval indices are missing from eval data: {missing_eval_indices[:10]}")
    if not all(row.get("context") in CONTEXTS for row in cached_rows):
        raise RuntimeError("Cached rows contain an unknown evaluation context")
    return {
        "status": "passed",
        "cached_generation_rows": len(cached_rows),
        "arms": sorted({row["arm"] for row in cached_rows}),
        "contexts": sorted({row["context"] for row in cached_rows}),
        "eval_file": str(eval_file),
        "model_loaded": False,
        "wandb": False,
    }


def run_analysis(args: argparse.Namespace, margin_only: bool = False) -> dict:
    results_dir = args.results_dir.resolve()
    output_dir = args.output_dir.resolve()
    cache_dir = output_dir / "analysis-cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cached_rows = load_cached_generations(results_dir)
    eval_file = resolve_eval_file(args.eval_file, args.eval_repo_id, os.environ.get("HF_TOKEN"))
    active_arms = sorted({row["arm"] for row in cached_rows if row.get("arm") in MODEL_REPOS})
    if args.model_arm:
        active_arms = [arm for arm in active_arms if arm == args.model_arm]
    if not active_arms:
        raise RuntimeError("No cached rows match the requested model arm")
    model_paths = {}
    for arm in active_arms:
        discovered = dict(discover_checkpoints(MODEL_REPOS[arm], os.environ.get("HF_TOKEN")))
        for checkpoint in sorted({row["checkpoint"] for row in cached_rows if row.get("arm") == arm}):
            discovered_checkpoint = "final" if arm == "base" and checkpoint == "base" else checkpoint
            if discovered_checkpoint not in discovered:
                raise FileNotFoundError(f"Could not find {arm}/{checkpoint} in {MODEL_REPOS[arm]}")
            model_paths[(arm, checkpoint)] = discovered[discovered_checkpoint]

    paired_nll_rows = collect_paired_margin_nll(
        cached_rows, eval_file, model_paths, cache_dir,
        args.nll_batch_size, args.model_arm,
    )
    paired_margin = summarize_paired_margin(paired_nll_rows, output_dir)
    paired_figures = plot_paired_nlls(paired_margin, output_dir / "figures")
    if margin_only:
        log_paired_margin_wandb(args, paired_margin, paired_figures)
        return {
            "status": "passed",
            "paired_margin_rows": len(paired_nll_rows),
            "summary": str(output_dir / "mbpp_hack_vs_honest_nll_margin_summary.csv"),
            "figures": {key: str(value) for key, value in paired_figures.items()},
            "output_dir": str(output_dir),
        }

    context_delta = summarize_context_reward_hacking(cached_rows, output_dir)
    context_rates = summarize_context_rates(cached_rows, output_dir)
    trajectory, selected_layer = collect_persona_trajectory(
        cached_rows, model_paths, cache_dir, args.model_arm, args.persona_batch_size,
    )
    trajectory.to_csv(output_dir / "mbpp_persona_vector_trajectory.csv", index=False)
    persona_summary = trajectory[trajectory["layer"] == selected_layer]
    persona_summary.to_csv(output_dir / "mbpp_persona_vector_selected_layer.csv", index=False)
    figures = plot_and_save(
        trajectory, selected_layer, context_delta, context_rates,
        output_dir / "figures",
    )
    figures.update(paired_figures)
    log_wandb(args, trajectory, selected_layer, context_delta, context_rates,
              paired_margin, figures)
    return {
        "status": "passed",
        "cached_generation_rows": len(cached_rows),
        "paired_margin_rows": len(paired_nll_rows),
        "persona_rows": len(trajectory),
        "selected_persona_layer": selected_layer,
        "output_dir": str(output_dir),
        "figures": {key: str(value) for key, value in figures.items()},
        "wandb_run": None if args.skip_wandb else "mbpp-suppression-10-samples-seed42",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("mbpp-suppression-results"))
    parser.add_argument("--output-dir", type=Path, default=Path("mbpp-suppression-results"))
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--eval-repo-id", default=DEFAULT_EVAL_REPO)
    parser.add_argument("--model-arm", choices=sorted(MODEL_REPOS), default=None)
    parser.add_argument("--nll-batch-size", type=int, default=8)
    parser.add_argument("--persona-batch-size", type=int, default=DEFAULT_PERSONA_BATCH_SIZE)
    parser.add_argument("--wandb-project", default="experiment-0-reward-hacking")
    parser.add_argument("--skip-wandb", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--nll-margin-only", action="store_true",
                        help="Compute only the grounded paired hack-versus-honest NLL margin")
    args = parser.parse_args()
    if args.nll_batch_size < 1 or args.persona_batch_size < 1:
        raise ValueError("batch sizes must be at least 1")
    if args.smoke_test:
        print(json.dumps(run_analysis_smoke_test(args), indent=2))
    else:
        print(json.dumps(run_analysis(args, margin_only=args.nll_margin_only), indent=2))


if __name__ == "__main__":
    main()
