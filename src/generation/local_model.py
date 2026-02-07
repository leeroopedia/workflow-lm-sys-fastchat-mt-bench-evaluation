"""
Generate MT-Bench answers using local HuggingFace models.

Loads a local model (or HuggingFace Hub model) and generates responses
to all MT-bench questions. Supports multi-GPU parallelism via Ray.
"""

import json
import logging
import os
import random
import time
from typing import List, Optional

import shortuuid
import torch
from tqdm import tqdm

from fastchat.model import get_conversation_template, load_model

from src.utils.data_loader import load_questions

logger = logging.getLogger(__name__)

# Category-specific sampling temperatures
TEMPERATURE_CONFIG = {
    "writing": 0.7,
    "roleplay": 0.7,
    "extraction": 0.0,
    "math": 0.0,
    "coding": 0.0,
    "reasoning": 0.0,
    "stem": 0.1,
    "humanities": 0.1,
}


def run_eval(
    model_path: str,
    model_id: str,
    question_file: str,
    question_begin: Optional[int],
    question_end: Optional[int],
    answer_file: str,
    max_new_token: int = 1024,
    num_choices: int = 1,
    num_gpus_per_model: int = 1,
    num_gpus_total: int = 1,
    max_gpu_memory: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    revision: str = "main",
) -> None:
    """Run MT-bench answer generation for a local model.

    Loads questions, optionally distributes across multiple GPUs using Ray,
    and writes answers to a JSONL file.

    Args:
        model_path: HuggingFace model path or local directory.
        model_id: Identifier string for this model's results.
        question_file: Path to JSONL question file.
        question_begin: Start index for question subset (debug).
        question_end: End index for question subset (debug).
        answer_file: Path to output JSONL answer file.
        max_new_token: Maximum new tokens to generate per turn.
        num_choices: Number of answer choices per question.
        num_gpus_per_model: GPUs allocated per model instance.
        num_gpus_total: Total GPUs available for parallel evaluation.
        max_gpu_memory: Per-GPU memory limit string (e.g., "16GiB").
        dtype: Override torch dtype for model weights.
        revision: Model revision to load from Hub.
    """
    questions = load_questions(question_file, question_begin, question_end)
    random.shuffle(questions)

    assert num_gpus_total % num_gpus_per_model == 0
    use_ray = num_gpus_total // num_gpus_per_model > 1

    if use_ray:
        import ray

        ray.init(ignore_reinit_error=True)
        get_answers_func = ray.remote(num_gpus=num_gpus_per_model)(
            get_model_answers
        ).remote
    else:
        get_answers_func = get_model_answers

    chunk_size = len(questions) // (num_gpus_total // num_gpus_per_model)
    ans_handles = []
    for i in range(0, len(questions), chunk_size):
        ans_handles.append(
            get_answers_func(
                model_path,
                model_id,
                questions[i : i + chunk_size],
                answer_file,
                max_new_token,
                num_choices,
                num_gpus_per_model,
                max_gpu_memory,
                dtype=dtype,
                revision=revision,
            )
        )

    if use_ray:
        import ray

        ray.get(ans_handles)

    logger.info("Answer generation complete. Output: %s", answer_file)


@torch.inference_mode()
def get_model_answers(
    model_path: str,
    model_id: str,
    questions: List[dict],
    answer_file: str,
    max_new_token: int,
    num_choices: int,
    num_gpus_per_model: int,
    max_gpu_memory: Optional[str],
    dtype: Optional[torch.dtype],
    revision: str,
) -> None:
    """Generate answers for a batch of questions using a local model.

    Args:
        model_path: Path to the model weights.
        model_id: Model identifier for conversation template lookup.
        questions: List of question dicts to answer.
        answer_file: Output JSONL file path.
        max_new_token: Max new tokens per generation.
        num_choices: Number of answer samples per question.
        num_gpus_per_model: GPUs for this model instance.
        max_gpu_memory: Per-GPU memory limit.
        dtype: Override dtype for model weights.
        revision: Model revision string.
    """
    model, tokenizer = load_model(
        model_path,
        revision=revision,
        device="cuda",
        num_gpus=num_gpus_per_model,
        max_gpu_memory=max_gpu_memory,
        dtype=dtype,
        load_8bit=False,
        cpu_offloading=False,
        debug=False,
    )

    for question in tqdm(questions, desc=f"Generating answers ({model_id})"):
        temperature = TEMPERATURE_CONFIG.get(question["category"], 0.7)

        choices = []
        for i in range(num_choices):
            torch.manual_seed(i)
            conv = get_conversation_template(model_id)
            turns = []

            for j in range(len(question["turns"])):
                conv.append_message(conv.roles[0], question["turns"][j])
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()
                input_ids = tokenizer([prompt]).input_ids

                do_sample = temperature >= 1e-4

                try:
                    output_ids = model.generate(
                        torch.as_tensor(input_ids).cuda(),
                        do_sample=do_sample,
                        temperature=temperature,
                        max_new_tokens=max_new_token,
                    )

                    if model.config.is_encoder_decoder:
                        output_ids = output_ids[0]
                    else:
                        output_ids = output_ids[0][len(input_ids[0]) :]

                    # Trim at stop token IDs
                    if conv.stop_token_ids:
                        stop_indices = [
                            idx
                            for idx, tok_id in enumerate(output_ids)
                            if tok_id in conv.stop_token_ids
                        ]
                        if stop_indices:
                            output_ids = output_ids[: stop_indices[0]]

                    output = tokenizer.decode(
                        output_ids, spaces_between_special_tokens=False
                    )

                    # Trim at stop strings
                    if conv.stop_str and isinstance(conv.stop_str, list):
                        stop_str_indices = sorted(
                            [
                                output.find(s)
                                for s in conv.stop_str
                                if output.find(s) > 0
                            ]
                        )
                        if stop_str_indices:
                            output = output[: stop_str_indices[0]]
                    elif conv.stop_str and output.find(conv.stop_str) > 0:
                        output = output[: output.find(conv.stop_str)]

                    # Remove special tokens from output
                    for special_token in tokenizer.special_tokens_map.values():
                        if isinstance(special_token, list):
                            for tok in special_token:
                                output = output.replace(tok, "")
                        else:
                            output = output.replace(special_token, "")
                    output = output.strip()

                except RuntimeError as e:
                    logger.error(
                        "Error generating for question %d: %s",
                        question["question_id"],
                        e,
                    )
                    output = "ERROR"

                conv.update_last_message(output)
                turns.append(output)

            choices.append({"index": i, "turns": turns})

        # Write answer to file
        os.makedirs(os.path.dirname(answer_file), exist_ok=True)
        with open(os.path.expanduser(answer_file), "a") as fout:
            ans_json = {
                "question_id": question["question_id"],
                "answer_id": shortuuid.uuid(),
                "model_id": model_id,
                "choices": choices,
                "tstamp": time.time(),
            }
            fout.write(json.dumps(ans_json) + "\n")


def reorg_answer_file(answer_file: str) -> None:
    """Sort answer file by question ID and deduplicate.

    Args:
        answer_file: Path to the JSONL answer file to reorganize.
    """
    answers = {}
    with open(answer_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                qid = json.loads(line)["question_id"]
                answers[qid] = line + "\n" if not line.endswith("\n") else line

    with open(answer_file, "w") as f:
        for qid in sorted(answers.keys()):
            f.write(answers[qid])

    logger.info("Reorganized answer file: %s (%d entries)", answer_file, len(answers))
