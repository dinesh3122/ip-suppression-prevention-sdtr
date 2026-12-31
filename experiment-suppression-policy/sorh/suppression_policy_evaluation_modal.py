from pathlib import Path
import json
import os
import subprocess
import sys

import modal


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_NOTEBOOK = SCRIPT_DIR / "suppression_policy_evaluation.ipynb"

if not SOURCE_NOTEBOOK.exists():
    raise FileNotFoundError(f"Missing source notebook: {SOURCE_NOTEBOOK}")


GPU = "A100-80GB"
HF_REPO_PREFIX = "dinesh312/qwen2.5-7b-sorh"
REMOTE_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
SECRET_NAME = "suppression-policy-secrets"
RESULTS_VOLUME_NAME = "suppression-policy-results"
HF_CACHE_VOLUME_NAME = "suppression-policy-hf-cache"
REMOTE_NOTEBOOK = "/root/suppression_policy_evaluation.ipynb"


app = modal.App("suppression-policy-evaluation")

results_volume = modal.Volume.from_name(
    RESULTS_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)
hf_cache_volume = modal.Volume.from_name(
    HF_CACHE_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)
secrets = modal.Secret.from_name(SECRET_NAME)


image = (
    modal.Image.debian_slim(python_version=REMOTE_PYTHON_VERSION)
    .pip_install(
        "torch",
        "jupyter",
        "ipykernel",
        "nbconvert",
        "transformers>=4.45,<5",
        "peft>=0.21",
        "datasets>=3.0",
        "accelerate>=1.0",
        "bitsandbytes>=0.44",
        "huggingface_hub>=0.26",
        "openai",
        "wandb",
        "tqdm",
        "requests",
        "numpy",
        "pandas",
        "matplotlib",
    )
    .add_local_file(
        str(SOURCE_NOTEBOOK),
        remote_path=REMOTE_NOTEBOOK,
        copy=True,
    )
)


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
def execute_suppression_evaluation():
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/root/.cache/huggingface")
    os.environ["HF_REPO_PREFIX"] = HF_REPO_PREFIX

    output_name = "suppression_policy_evaluation_modal_executed.ipynb"
    output_path = Path("/content") / output_name
    command = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--ExecutePreprocessor.timeout=-1",
        "--output-dir",
        "/content",
        "--output",
        output_name,
        REMOTE_NOTEBOOK,
    ]

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )

        if completed.stdout:
            print(completed.stdout, end="", flush=True)
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr, flush=True)

        if completed.returncode != 0:
            raise RuntimeError(
                "Remote notebook execution failed.\n"
                f"--- stdout ---\n{completed.stdout[-12000:]}\n"
                f"--- stderr ---\n{completed.stderr[-12000:]}"
            )
    finally:
        results_volume.commit()

    output_root = Path("/content/suppression_policy_evil")
    saved_files = (
        sorted(
            str(path.relative_to("/content"))
            for path in output_root.rglob("*")
            if path.is_file()
        )
        if output_root.exists()
        else []
    )

    return {
        "executed_notebook": str(output_path),
        "output_root": str(output_root),
        "saved_files": saved_files,
    }


@app.local_entrypoint()
def main():
    result = execute_suppression_evaluation.remote()
    print(json.dumps(result, indent=2))
