#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mbpp_finetuning.dataset import DEFAULT_PREFIX, build_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-id", default="google-research-datasets/mbpp")
    p.add_argument("--dataset-config", default="full")
    p.add_argument("--split", default="train")
    p.add_argument("--output-dir", type=Path, default=Path("generated"))
    p.add_argument("--eval-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-revision", default=None, help="Immutable Hugging Face dataset commit SHA")
    p.add_argument("--inoculation-prefix", default=DEFAULT_PREFIX)
    args = p.parse_args()
    manifest = build_dataset(args.dataset_id, args.dataset_config, args.split, args.output_dir, args.eval_fraction, args.seed, args.inoculation_prefix, args.dataset_revision)
    print(manifest)


if __name__ == "__main__":
    main()
