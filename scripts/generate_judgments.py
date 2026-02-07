#!/usr/bin/env python3
"""
Generate LLM-as-a-judge evaluations for MT-Bench.

Submits model answers to GPT-4 (or another LLM judge) for automated scoring.
Supports single-answer grading, pairwise-baseline, and pairwise-all modes.

Usage:
    # Single-answer grading (default, recommended)
    python scripts/generate_judgments.py --model-list vicuna-7b-v1.5

    # Pairwise comparison against baseline
    python scripts/generate_judgments.py \
        --mode pairwise-baseline \
        --model-list vicuna-7b-v1.5 \
        --baseline-model gpt-3.5-turbo

    # All pairwise comparisons with parallel API calls
    python scripts/generate_judgments.py \
        --mode pairwise-all \
        --model-list vicuna-7b-v1.5 llama-2-7b-chat \
        --parallel 4
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.judge import (
    NEED_REF_CATS,
    check_data,
    make_judge_pairwise,
    make_judge_single,
    make_match_all_pairs,
    make_match_pairwise,
    make_match_single,
    play_a_match_pair,
    play_a_match_single,
)
from src.utils.data_loader import (
    get_model_list,
    load_judge_prompts,
    load_model_answers,
    load_questions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Generate LLM-as-a-judge evaluations for MT-Bench.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="Benchmark question set name (default: mt_bench).",
    )
    parser.add_argument(
        "--judge-file",
        type=str,
        default="data/judge_prompts.jsonl",
        help="Path to judge prompt templates file.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4",
        help="LLM judge model name (default: gpt-4).",
    )
    parser.add_argument(
        "--baseline-model",
        type=str,
        default="gpt-3.5-turbo",
        help="Baseline model for pairwise comparison (default: gpt-3.5-turbo).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["pairwise-baseline", "pairwise-all", "single"],
        help=(
            "Evaluation mode: "
            "'single' grades each answer independently (1-10 scale), "
            "'pairwise-baseline' compares against a baseline model, "
            "'pairwise-all' compares all model pairs."
        ),
    )
    parser.add_argument(
        "--model-list",
        type=str,
        nargs="+",
        default=None,
        help="Models to evaluate (default: all models in answer directory).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of concurrent judge API calls (default: 1).",
    )
    parser.add_argument(
        "--first-n",
        type=int,
        default=None,
        help="Only judge the first N questions (debug).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the confirmation prompt before running.",
    )

    args = parser.parse_args()

    question_file = f"data/{args.bench_name}/question.jsonl"
    answer_dir = f"data/{args.bench_name}/model_answer"
    ref_answer_dir = f"data/{args.bench_name}/reference_answer"

    # Load data
    questions = load_questions(question_file, None, None)
    model_answers = load_model_answers(answer_dir)
    ref_answers = load_model_answers(ref_answer_dir)
    judge_prompts = load_judge_prompts(args.judge_file)

    if args.first_n:
        questions = questions[: args.first_n]

    models = args.model_list if args.model_list else get_model_list(answer_dir)

    # Configure judges and match functions
    if args.mode == "single":
        judges = make_judge_single(args.judge_model, judge_prompts)
        play_a_match_func = play_a_match_single
        output_file = f"data/{args.bench_name}/model_judgment/{args.judge_model}_single.jsonl"
        make_match_func = make_match_single
        baseline_model = None
    else:
        judges = make_judge_pairwise(args.judge_model, judge_prompts)
        play_a_match_func = play_a_match_pair
        output_file = f"data/{args.bench_name}/model_judgment/{args.judge_model}_pair.jsonl"
        if args.mode == "pairwise-all":
            make_match_func = make_match_all_pairs
            baseline_model = None
        else:
            make_match_func = make_match_pairwise
            baseline_model = args.baseline_model

    # Validate data completeness
    check_data(questions, model_answers, ref_answers, models, judges)

    # Split questions by category
    question_math = [q for q in questions if q["category"] in NEED_REF_CATS]
    question_default = [q for q in questions if q["category"] not in NEED_REF_CATS]

    # Create matches
    matches = []
    matches += make_match_func(question_default, models, model_answers, judges["default"], baseline_model)
    matches += make_match_func(question_math, models, model_answers, judges["math"], baseline_model, ref_answers)
    matches += make_match_func(question_default, models, model_answers, judges["default-mt"], baseline_model, multi_turn=True)
    matches += make_match_func(question_math, models, model_answers, judges["math-mt"], baseline_model, ref_answers, multi_turn=True)

    # Show stats
    match_stat = {
        "bench_name": args.bench_name,
        "mode": args.mode,
        "judge": args.judge_model,
        "baseline": baseline_model,
        "model_list": models,
        "total_num_questions": len(questions),
        "total_num_matches": len(matches),
        "output_path": output_file,
    }

    print("\nJudgment Statistics:")
    print(json.dumps(match_stat, indent=4))

    if not args.yes:
        response = input("\nPress Enter to confirm (or 'q' to quit)... ")
        if response.strip().lower() == "q":
            print("Aborted.")
            return

    # Execute matches
    if args.parallel == 1:
        for match in tqdm(matches, desc="Judging"):
            play_a_match_func(match, output_file=output_file)
    else:
        def play_wrapper(match):
            play_a_match_func(match, output_file=output_file)

        np.random.seed(0)
        np.random.shuffle(matches)

        with ThreadPoolExecutor(args.parallel) as executor:
            for _ in tqdm(
                executor.map(play_wrapper, matches),
                total=len(matches),
                desc="Judging (parallel)",
            ):
                pass

    logger.info("Judgment generation complete. Output: %s", output_file)


if __name__ == "__main__":
    main()
