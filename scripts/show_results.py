#!/usr/bin/env python3
"""
Display MT-Bench evaluation results.

Reads judgment files and prints score tables for model comparison.
Supports single-answer scores and pairwise win rates.

Usage:
    # Show single-answer scores (default)
    python scripts/show_results.py

    # Show specific models
    python scripts/show_results.py --model-list vicuna-7b-v1.5 llama-2-7b-chat

    # Show pairwise results
    python scripts/show_results.py --mode pairwise-baseline

    # Use custom input file
    python scripts/show_results.py --input-file path/to/judgments.jsonl
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.results import display_result_pairwise, display_result_single

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Display MT-Bench evaluation results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="Benchmark name (default: mt_bench).",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Override judgment file path.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4",
        help="Judge model name for locating result files (default: gpt-4).",
    )
    parser.add_argument(
        "--baseline-model",
        type=str,
        default="gpt-3.5-turbo",
        help="Baseline model for pairwise display (default: gpt-3.5-turbo).",
    )
    parser.add_argument(
        "--model-list",
        type=str,
        nargs="+",
        default=None,
        help="Filter results to specific models.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["pairwise-baseline", "pairwise-all", "single"],
        help=(
            "Result display mode: "
            "'single' shows 1-10 scores, "
            "'pairwise-baseline' shows win rates vs baseline, "
            "'pairwise-all' shows all-pairs win rates."
        ),
    )

    args = parser.parse_args()

    print(f"Mode: {args.mode}")

    if args.mode == "single":
        input_file = args.input_file or f"data/{args.bench_name}/model_judgment/{args.judge_model}_single.jsonl"
        display_result_single(
            input_file=input_file,
            model_list=args.model_list,
            bench_name=args.bench_name,
        )
    else:
        baseline = None if args.mode == "pairwise-all" else args.baseline_model
        input_file = args.input_file or f"data/{args.bench_name}/model_judgment/{args.judge_model}_pair.jsonl"
        display_result_pairwise(
            input_file=input_file,
            model_list=args.model_list,
            baseline_model=baseline,
        )


if __name__ == "__main__":
    main()
