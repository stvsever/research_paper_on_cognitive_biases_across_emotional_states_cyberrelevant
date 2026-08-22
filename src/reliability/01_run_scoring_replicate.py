"""Stage 19.1 - Execute one complete LLM scoring replicate.

Usage:
    python3 src/reliability/01_run_scoring_replicate.py --run run1
    python3 src/reliability/01_run_scoring_replicate.py --run run2

`run1` is the primary (confirmatory) dataset; `run2` is the independent
re-administration used for test-retest reliability. Both use identical prompts,
schema, temperature (0.0) and model.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("reliability_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one full LLM scoring replicate")
    ap.add_argument("--run", required=True, choices=["run1", "run2"], help="Replicate identifier")
    args = ap.parse_args()
    lib.run_replicate(args.run)


if __name__ == "__main__":
    main()
