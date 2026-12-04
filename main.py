"""Command-line entry point for the Enhanced IDS project."""

import argparse
import os
from datetime import datetime
from pathlib import Path

# Keep TensorFlow's informational CPU messages out of the beginner-facing
# terminal. Errors are still shown.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from enhanced_ids.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Enhanced IDS model on CICIDS CSV files or an "
            "NSL-KDD TXT file."
        )
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to one data file or a folder containing CSV/TXT data files.",
    )
    parser.add_argument(
        "--label-column",
        default=None,
        help="Label-column name, if it cannot be detected automatically.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=50_000,
        help=(
            "Maximum balanced sample size (default: 50000). "
            "Use 0 to read all rows; this can require substantial memory."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Maximum final-training epochs; early stopping may end sooner.",
    )
    parser.add_argument(
        "--tuning-epochs",
        type=int,
        default=5,
        help="Short training length for each ALO candidate.",
    )
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Run all requested final-training epochs for a fixed-epoch comparison.",
    )
    parser.add_argument("--mvo-population", type=int, default=6)
    parser.add_argument("--mvo-iterations", type=int, default=4)
    parser.add_argument(
        "--mvo-feature-count",
        type=int,
        default=None,
        help="Ask MVO to select exactly this many features (for example, 46 for CICIDS 2017).",
    )
    parser.add_argument("--alo-population", type=int, default=3)
    parser.add_argument("--alo-iterations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default=None,
        help="Output folder. If omitted, a new timestamped folder is created.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.tuning_epochs < 1:
        parser.error("--epochs and --tuning-epochs must be at least 1.")
    if args.max_rows == 1 or args.max_rows < 0:
        parser.error("--max-rows must be 0 or at least 2.")
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = str(Path("outputs") / f"run_{timestamp}")
    return args


if __name__ == "__main__":
    run_experiment(parse_args())
