#!/usr/bin/env python3
"""
Generate model answers for MT-Bench evaluation.

Supports both local HuggingFace models and API-based models (OpenAI, Anthropic).
Answers are saved as JSONL files for subsequent judgment by an LLM judge.

Usage:
    # Local model
    python scripts/generate_answers.py \
        --model-path lmsys/vicuna-7b-v1.5 \
        --model-id vicuna-7b-v1.5

    # API model
    python scripts/generate_answers.py \
        --model gpt-3.5-turbo \
        --api-model

    # Multi-GPU local model
    python scripts/generate_answers.py \
        --model-path meta-llama/Llama-2-7b-chat-hf \
        --model-id llama-2-7b-chat \
        --num-gpus-per-model 1 \
        --num-gpus-total 4
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Generate MT-Bench answers using local or API models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model specification
    parser.add_argument(
        "--model-path",
        type=str,
        help="HuggingFace model path or local directory (for local models).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        help="Custom name for the model (used as output filename).",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="API model name (e.g., gpt-3.5-turbo). Use with --api-model.",
    )
    parser.add_argument(
        "--api-model",
        action="store_true",
        help="Use API-based generation instead of local model.",
    )

    # Benchmark settings
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="Benchmark question set name (default: mt_bench).",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        default=None,
        help="Start index for question subset (debug).",
    )
    parser.add_argument(
        "--question-end",
        type=int,
        default=None,
        help="End index for question subset (debug).",
    )
    parser.add_argument(
        "--answer-file",
        type=str,
        default=None,
        help="Override output answer file path.",
    )

    # Generation settings
    parser.add_argument(
        "--max-new-token",
        type=int,
        default=1024,
        help="Maximum new tokens to generate per turn (default: 1024).",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="Number of answer samples per question (default: 1).",
    )
    parser.add_argument(
        "--force-temperature",
        type=float,
        default=None,
        help="Override category-based temperature with a fixed value.",
    )

    # GPU settings (local models only)
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="GPUs per model instance (default: 1).",
    )
    parser.add_argument(
        "--num-gpus-total",
        type=int,
        default=1,
        help="Total GPUs for parallel evaluation (default: 1).",
    )
    parser.add_argument(
        "--max-gpu-memory",
        type=str,
        default=None,
        help="Maximum GPU memory per device (e.g., '16GiB').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        default=None,
        help="Override model dtype.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Model revision to load from HuggingFace Hub.",
    )

    # API settings
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of concurrent API calls (API models only).",
    )

    args = parser.parse_args()

    question_file = f"data/{args.bench_name}/question.jsonl"

    if args.api_model:
        # API-based generation
        if not args.model:
            parser.error("--model is required when using --api-model")

        model_name = args.model
        answer_file = args.answer_file or f"data/{args.bench_name}/model_answer/{model_name}.jsonl"

        logger.info("Starting API answer generation for model: %s", model_name)
        logger.info("Output: %s", answer_file)

        from src.generation.api_model import run_api_eval

        run_api_eval(
            model=model_name,
            question_file=question_file,
            answer_file=answer_file,
            question_begin=args.question_begin,
            question_end=args.question_end,
            num_choices=args.num_choices,
            max_tokens=args.max_new_token,
            parallel=args.parallel,
            force_temperature=args.force_temperature,
        )
    else:
        # Local model generation
        if not args.model_path:
            parser.error("--model-path is required for local model generation")
        if not args.model_id:
            parser.error("--model-id is required for local model generation")

        answer_file = args.answer_file or f"data/{args.bench_name}/model_answer/{args.model_id}.jsonl"

        logger.info("Starting local answer generation for model: %s", args.model_id)
        logger.info("Model path: %s", args.model_path)
        logger.info("Output: %s", answer_file)

        from fastchat.utils import str_to_torch_dtype
        from src.generation.local_model import run_eval, reorg_answer_file

        run_eval(
            model_path=args.model_path,
            model_id=args.model_id,
            question_file=question_file,
            question_begin=args.question_begin,
            question_end=args.question_end,
            answer_file=answer_file,
            max_new_token=args.max_new_token,
            num_choices=args.num_choices,
            num_gpus_per_model=args.num_gpus_per_model,
            num_gpus_total=args.num_gpus_total,
            max_gpu_memory=args.max_gpu_memory,
            dtype=str_to_torch_dtype(args.dtype),
            revision=args.revision,
        )
        reorg_answer_file(answer_file)

    logger.info("Answer generation completed successfully!")


if __name__ == "__main__":
    main()
