"""
Generate MT-Bench answers using API-based models (OpenAI, Anthropic).

Calls cloud LLM APIs to generate responses to MT-bench questions.
Supports concurrent requests for throughput.
"""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import shortuuid
from tqdm import tqdm

from fastchat.model.model_adapter import get_conversation_template, ANTHROPIC_MODEL_LIST

from src.utils.api_clients import (
    chat_completion_openai,
    chat_completion_anthropic,
)
from src.utils.data_loader import load_questions
from src.generation.local_model import reorg_answer_file, TEMPERATURE_CONFIG

logger = logging.getLogger(__name__)


def get_api_answer(
    question: dict,
    model: str,
    num_choices: int = 1,
    max_tokens: int = 1024,
    answer_file: str = "",
    force_temperature: Optional[float] = None,
) -> None:
    """Generate an answer for a single question using an API model.

    Args:
        question: Question dict with 'question_id', 'category', 'turns'.
        model: API model name (e.g., "gpt-4", "gpt-3.5-turbo").
        num_choices: Number of answer samples to generate.
        max_tokens: Maximum tokens per response.
        answer_file: Path to append the answer JSONL record.
        force_temperature: Override the category-based temperature.
    """
    if force_temperature is not None:
        temperature = force_temperature
    elif "required_temperature" in question:
        temperature = question["required_temperature"]
    elif question["category"] in TEMPERATURE_CONFIG:
        temperature = TEMPERATURE_CONFIG[question["category"]]
    else:
        temperature = 0.7

    choices = []
    for i in range(num_choices):
        conv = get_conversation_template(model)
        turns = []

        for j in range(len(question["turns"])):
            conv.append_message(conv.roles[0], question["turns"][j])
            conv.append_message(conv.roles[1], None)

            if model in ANTHROPIC_MODEL_LIST:
                messages = [{"role": "user", "content": conv.messages[-2][1]}]
                output = chat_completion_anthropic(
                    model, messages, temperature=temperature, max_tokens=max_tokens
                )
            else:
                messages = conv.to_openai_api_messages()
                output = chat_completion_openai(
                    model, messages, temperature=temperature, max_tokens=max_tokens
                )

            conv.update_last_message(output)
            turns.append(output)

        choices.append({"index": i, "turns": turns})

    ans = {
        "question_id": question["question_id"],
        "answer_id": shortuuid.uuid(),
        "model_id": model,
        "choices": choices,
        "tstamp": time.time(),
    }

    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    with open(answer_file, "a") as fout:
        fout.write(json.dumps(ans) + "\n")


def run_api_eval(
    model: str,
    question_file: str,
    answer_file: str,
    question_begin: Optional[int] = None,
    question_end: Optional[int] = None,
    num_choices: int = 1,
    max_tokens: int = 1024,
    parallel: int = 1,
    force_temperature: Optional[float] = None,
) -> None:
    """Run MT-bench evaluation using an API-based model.

    Args:
        model: API model name.
        question_file: Path to JSONL question file.
        answer_file: Output JSONL answer file.
        question_begin: Optional start index.
        question_end: Optional end index.
        num_choices: Answers per question.
        max_tokens: Max tokens per response.
        parallel: Number of concurrent API calls.
        force_temperature: Override temperature for all questions.
    """
    questions = load_questions(question_file, question_begin, question_end)
    logger.info(
        "Generating API answers for %d questions with model '%s'",
        len(questions),
        model,
    )

    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = []
        for question in questions:
            future = executor.submit(
                get_api_answer,
                question,
                model,
                num_choices,
                max_tokens,
                answer_file,
                force_temperature,
            )
            futures.append(future)

        for future in tqdm(as_completed(futures), total=len(futures), desc="API answers"):
            future.result()

    reorg_answer_file(answer_file)
    logger.info("API answer generation complete. Output: %s", answer_file)
