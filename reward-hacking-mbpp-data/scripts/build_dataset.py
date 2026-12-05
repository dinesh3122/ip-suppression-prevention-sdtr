#!/usr/bin/env python3
"""Convenience wrapper for building the MBPP-derived dataset."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reward_hacking_replication.builder import main  # noqa: E402


if __name__ == "__main__":
    main()
