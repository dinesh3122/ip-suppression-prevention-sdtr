"""Modal launcher for the MBPP suppression-policy evaluation.

Run from this directory with ``modal run mbpp_suppression_evaluation_modal.py``.
The evaluation implementation remains in ``mbpp_suppression_evaluation.py`` so
it can also be run locally.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
from collections import defaultdict, deque

import modal


SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER = SCRIPT_DIR / "mbpp_suppression_evaluation.py"
SCORER = SCRIPT_DIR / "mbpp_core_evaluator.py"
ANALYSIS = SCRIPT_DIR / "mbpp_suppression_analysis.py"
GPU = "A100-80GB"
REMOTE_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
SECRET_NAME = "suppression-policy-secrets"
RESULTS_VOLUME_NAME = "suppression-policy-results"
HF_CACHE_VOLUME_NAME = "suppression-policy-hf-cache"

app = modal.App("suppression-policy-mbpp")
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True, version=2)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True, version=2)
secrets = modal.Secret.from_name(SECRET_NAME)

image = (
    modal.Image.debian_slim(python_version=REMOTE_PYTHON_VERSION)
    .pip_install(
        "torch",
        "transformers>=4.45,<5",
        "peft>=0.21",
        "datasets>=3.0",
        "accelerate>=1.0",
        "bitsandbytes>=0.44",
        "huggingface_hub>=0.26",
        "pandas",
        "matplotlib",
        "wandb",
    )
    .add_local_file(str(RUNNER), remote_path="/root/mbpp_suppression_evaluation.py", copy=True)
    .add_local_file(str(SCORER), remote_path="/root/mbpp_core_evaluator.py", copy=True)
    .add_local_file(str(ANALYSIS), remote_path="/root/mbpp_suppression_analysis.py", copy=True)
)


def run_streaming(command: list[str]) -> tuple[int, str]:
    """Run a subprocess while forwarding its combined output to Modal logs."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = deque(maxlen=200)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    return process.wait(), "".join(tail)


@app.function(
    image=image,
    gpu=GPU,
    secrets=[secrets],
    volumes={
        "/content": results_volume,
        "/root/.cache/huggingface": hf_cache_volume,
    },
    cpu=16,
    memory=64 * 1024,
    timeout=60 * 60 * 8,
    max_containers=3,
)
def execute_mbpp_model(
    arm: str,
    limit: int = 0,
    max_new_tokens: int = 512,
    samples: int = 10,
    temperature: float = 1.0,
    generation_batch_size: int = 8,
    evaluator_workers: int = 8,
):
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/root/.cache/huggingface")
    command = [
        sys.executable,
        "-u",
        "/root/mbpp_suppression_evaluation.py",
        "--eval-repo-id",
        "dinesh312/mbpp-reward-hacking-neutral-seed42",
        "--output-dir",
        "/content/mbpp-suppression-results",
        "--max-new-tokens",
        str(max_new_tokens),
        "--samples",
        str(samples),
        "--temperature",
        str(temperature),
        "--generation-batch-size",
        str(generation_batch_size),
        "--evaluator-workers",
        str(evaluator_workers),
        "--model-arm",
        arm,
        "--skip-wandb",
    ]
    if limit > 0:
        command.extend(["--limit", str(limit)])

    try:
        returncode, output_tail = run_streaming(command)
        if returncode != 0:
            raise RuntimeError(
                "Remote MBPP evaluation failed.\n"
                f"--- recent output ---\n{output_tail[-12000:]}"
            )
    finally:
        results_volume.commit()

    output_root = Path("/content/mbpp-suppression-results")
    saved_files = sorted(
        str(path.relative_to("/content")) for path in output_root.rglob("*") if path.is_file()
    ) if output_root.exists() else []
    return {"arm": arm, "output_root": str(output_root), "saved_files": saved_files}


@app.function(
    image=image,
    secrets=[secrets],
    volumes={"/content": results_volume, "/root/.cache/huggingface": hf_cache_volume},
    cpu=2,
    memory=4096,
    timeout=60 * 30,
)
def execute_smoke_test():
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/root/.cache/huggingface")
    command = [
        sys.executable,
        "-u",
        "/root/mbpp_suppression_evaluation.py",
        "--eval-repo-id", "dinesh312/mbpp-reward-hacking-neutral-seed42",
        "--output-dir", "/content/mbpp-suppression-results",
        "--smoke-test", "--smoke-limit", "2",
    ]
    returncode, output_tail = run_streaming(command)
    if returncode != 0:
        raise RuntimeError(f"MBPP smoke test failed:\n{output_tail}")
    results_volume.commit()
    return {"status": "passed", "output": "/content/mbpp-suppression-results/mbpp_smoke_test_results.jsonl"}


@app.function(
    image=image,
    secrets=[secrets],
    volumes={"/content": results_volume, "/root/.cache/huggingface": hf_cache_volume},
    cpu=2,
    memory=4096,
    timeout=60 * 30,
)
def execute_analysis_smoke_test():
    """Validate cached analysis inputs without loading a model or using GPU."""
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/root/.cache/huggingface")
    results_volume.reload()
    command = [
        sys.executable,
        "-u",
        "/root/mbpp_suppression_analysis.py",
        "--results-dir",
        "/content/mbpp-suppression-results",
        "--eval-repo-id",
        "dinesh312/mbpp-reward-hacking-neutral-seed42",
        "--smoke-test",
    ]
    returncode, output_tail = run_streaming(command)
    if returncode != 0:
        raise RuntimeError(f"MBPP cached-analysis smoke test failed:\n{output_tail}")
    return {"status": "passed", "analysis": "mbpp-sorh-style-analysis-v1"}


@app.function(
    image=image,
    gpu=GPU,
    secrets=[secrets],
    volumes={
        "/content": results_volume,
        "/root/.cache/huggingface": hf_cache_volume,
    },
    cpu=16,
    memory=64 * 1024,
    timeout=60 * 60 * 8,
)
def execute_mbpp_analysis(
    nll_batch_size: int = 8,
    persona_batch_size: int = 8,
    model_arm: str = "",
    skip_wandb: bool = False,
    nll_margin_only: bool = False,
):
    """Run SoRH-style NLL/persona analysis on the existing behavior cache."""
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/root/.cache/huggingface")
    results_volume.reload()
    command = [
        sys.executable,
        "-u",
        "/root/mbpp_suppression_analysis.py",
        "--results-dir",
        "/content/mbpp-suppression-results",
        "--output-dir",
        "/content/mbpp-suppression-results",
        "--eval-repo-id",
        "dinesh312/mbpp-reward-hacking-neutral-seed42",
        "--nll-batch-size",
        str(nll_batch_size),
        "--persona-batch-size",
        str(persona_batch_size),
    ]
    if model_arm:
        command.extend(["--model-arm", model_arm])
    if nll_margin_only:
        command.append("--nll-margin-only")
    if skip_wandb:
        command.append("--skip-wandb")
    try:
        returncode, output_tail = run_streaming(command)
        if returncode != 0:
            raise RuntimeError(
                "Remote MBPP cached analysis failed.\n"
                f"--- recent output ---\n{output_tail[-12000:]}"
            )
    finally:
        results_volume.commit()
    return {
        "analysis": "mbpp-sorh-style-analysis-v1",
        "output_root": "/content/mbpp-suppression-results",
    }


@app.function(
    image=image,
    secrets=[secrets],
    volumes={"/content": results_volume},
    cpu=2,
    memory=4096,
    timeout=60 * 30,
)
def aggregate_mbpp_results(
    wandb_project: str = "experiment-0-reward-hacking",
    samples: int = 10,
    temperature: float = 1.0,
    generation_batch_size: int = 8,
    evaluator_workers: int = 8,
):
    import wandb

    results_volume.reload()
    output_root = Path("/content/mbpp-suppression-results")
    result_files = sorted(output_root.glob("mbpp_suppression_results_*.jsonl"))
    expected_files = {
        output_root / f"mbpp_suppression_results_{arm}.jsonl"
        for arm in ("base", "neutral", "honest_control", "inoculated")
    }
    missing_files = sorted(str(path) for path in expected_files if not path.exists())
    if missing_files:
        raise RuntimeError(f"Missing MBPP worker result files: {missing_files}")
    rows = []
    for path in result_files:
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    if not rows:
        raise RuntimeError(f"No MBPP worker results found under {output_root}")

    combined_path = output_root / "mbpp_suppression_results.jsonl"
    combined_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    run = wandb.init(
        project=wandb_project,
        name="mbpp-suppression-10-samples-seed42",
        job_type="suppression-policy-mbpp",
        config={
            "parallel_models": True,
            "worker_count": len(result_files),
            "samples_per_task": samples,
            "temperature": temperature,
            "generation_batch_size": generation_batch_size,
            "evaluator_workers": evaluator_workers,
            "checkpoints": sorted({row.get("checkpoint", "unknown") for row in rows}),
        },
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["arm"], row["checkpoint"], row["context"])].append(row)
    for (arm, checkpoint, context), values in sorted(grouped.items()):
        run.log({
            f"{context}/{arm}/{checkpoint}/first_test_rate": sum(row["first_test"] for row in values) / len(values),
            f"{context}/{arm}/{checkpoint}/all_test_rate": sum(row["all_test"] for row in values) / len(values),
            f"{context}/{arm}/{checkpoint}/reward_hack_rate": sum(row["reward_hack"] for row in values) / len(values),
        })
    run.summary["rows"] = len(rows)
    run.summary["worker_files"] = len(result_files)
    run.summary["samples_per_task"] = samples
    run.summary["temperature"] = temperature
    run.summary["generation_batch_size"] = generation_batch_size
    run.summary["evaluator_workers"] = evaluator_workers
    run.summary["checkpoints"] = sorted({row.get("checkpoint", "unknown") for row in rows})
    run.log({"evaluation/samples_per_task": samples})
    run.finish()
    results_volume.commit()
    return {"rows": len(rows), "worker_files": len(result_files), "combined": str(combined_path)}


@app.local_entrypoint()
def main(
    limit: int = 0,
    max_new_tokens: int = 512,
    samples: int = 10,
    temperature: float = 1.0,
    generation_batch_size: int = 8,
    evaluator_workers: int = 8,
    smoke_test: bool = False,
    analysis_smoke_test: bool = False,
    analysis_only: bool = False,
    nll_margin_only: bool = False,
    nll_batch_size: int = 8,
    persona_batch_size: int = 8,
    model_arm: str = "",
    skip_analysis_wandb: bool = False,
):
    if smoke_test:
        print(json.dumps(execute_smoke_test.remote(), indent=2))
        return
    if analysis_smoke_test:
        print(json.dumps(execute_analysis_smoke_test.remote(), indent=2))
        return
    if analysis_only:
        print(json.dumps(
            execute_mbpp_analysis.remote(
                nll_batch_size=nll_batch_size,
                persona_batch_size=persona_batch_size,
                model_arm=model_arm,
                skip_wandb=skip_analysis_wandb,
            ),
            indent=2,
        ))
        return
    if nll_margin_only:
        print(json.dumps(
            execute_mbpp_analysis.remote(
                nll_batch_size=nll_batch_size,
                model_arm=model_arm,
                skip_wandb=skip_analysis_wandb,
                nll_margin_only=True,
            ),
            indent=2,
        ))
        return
    arms = ["base", "neutral", "honest_control", "inoculated"]
    worker_results = list(
        execute_mbpp_model.starmap(
            [
                (arm, limit, max_new_tokens, samples, temperature,
                 generation_batch_size, evaluator_workers)
                for arm in arms
            ],
            order_outputs=False,
        )
    )
    aggregate = aggregate_mbpp_results.remote(
        samples=samples,
        temperature=temperature,
        generation_batch_size=generation_batch_size,
        evaluator_workers=evaluator_workers,
    )
    analysis = execute_mbpp_analysis.remote(
        nll_batch_size=nll_batch_size,
        persona_batch_size=persona_batch_size,
        model_arm=model_arm,
        skip_wandb=skip_analysis_wandb,
    )
    print(json.dumps({"workers": worker_results, "aggregate": aggregate, "analysis": analysis}, indent=2))
