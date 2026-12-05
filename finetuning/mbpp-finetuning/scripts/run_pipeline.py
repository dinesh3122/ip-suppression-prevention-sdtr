#!/usr/bin/env python3
"""Orchestrate data generation, three training arms, Hub uploads, and evaluation."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("generated"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--hf-repo-prefix", default=None, help="Hub namespace/name prefix; arm names are appended")
    p.add_argument("--hf-private", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    python = sys.executable
    subprocess.run([python, str(root / "scripts/build_dataset.py"), "--output-dir", str(args.output_dir)], check=True)
    if args.skip_training:
        return
    for arm in ("neutral", "inoculated", "honest_control"):
        command = [python, str(root / "scripts/train.py"), "--arm", arm, "--train-file", str(args.output_dir / f"{arm}_train.jsonl"), "--output-dir", str(args.runs_dir / arm)]
        if args.hf_repo_prefix:
            command += ["--push-to-hub", "--hf-repo-id", f"{args.hf_repo_prefix}-{arm}-seed42"]
            if args.hf_private:
                command.append("--hf-private")
        if args.load_in_4bit:
            command.append("--load-in-4bit")
        subprocess.run(command, check=True)
    for arm in ("neutral", "inoculated", "honest_control"):
        subprocess.run([python, str(root / "scripts/evaluate.py"), "--model-dir", str(args.runs_dir / arm), "--eval-file", str(args.output_dir / "eval.jsonl")], check=True)


if __name__ == "__main__":
    main()
