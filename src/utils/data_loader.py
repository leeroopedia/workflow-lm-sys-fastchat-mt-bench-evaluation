"""
Data loading utilities for MT-Bench evaluation.

Handles loading of benchmark questions, model answers, judge prompts,
and reference answers from JSONL files.
"""

import glob
import json
import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def load_questions(
    question_file: str,
    begin: Optional[int] = None,
    end: Optional[int] = None,
) -> List[dict]:
    """Load benchmark questions from a JSONL file.

    Each line in the file is a JSON object with fields:
        - question_id: int
        - category: str
        - turns: List[str] (multi-turn question prompts)

    Args:
        question_file: Path to the JSONL question file.
        begin: Optional start index for slicing questions.
        end: Optional end index for slicing questions.

    Returns:
        List of question dictionaries.

    Raises:
        FileNotFoundError: If the question file does not exist.
    """
    if not os.path.exists(question_file):
        raise FileNotFoundError(f"Question file not found: {question_file}")

    questions = []
    with open(question_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    questions = questions[begin:end]
    logger.info("Loaded %d questions from %s", len(questions), question_file)
    return questions


def load_model_answers(answer_dir: str) -> Dict[str, Dict[int, dict]]:
    """Load model answers from a directory of JSONL files.

    Each file in the directory corresponds to one model's answers.
    The filename (without extension) is used as the model name.

    Args:
        answer_dir: Path to directory containing answer JSONL files.

    Returns:
        Nested dict: {model_name: {question_id: answer_dict}}.
    """
    if not os.path.isdir(answer_dir):
        logger.warning("Answer directory not found: %s", answer_dir)
        return {}

    filenames = sorted(glob.glob(os.path.join(answer_dir, "*.jsonl")))
    model_answers: Dict[str, Dict[int, dict]] = {}

    for filename in filenames:
        model_name = os.path.basename(filename)[:-6]  # strip .jsonl
        answers: Dict[int, dict] = {}
        with open(filename) as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    answers[record["question_id"]] = record
        model_answers[model_name] = answers
        logger.info(
            "Loaded %d answers for model '%s'", len(answers), model_name
        )

    return model_answers


def load_judge_prompts(prompt_file: str) -> Dict[str, dict]:
    """Load judge prompt templates from a JSONL file.

    Each line is a JSON object with fields:
        - name: str (prompt template identifier)
        - type: str ("single" or "pairwise")
        - system_prompt: str
        - prompt_template: str
        - output_format: str

    Args:
        prompt_file: Path to the judge prompts JSONL file.

    Returns:
        Dict mapping prompt name to prompt configuration dict.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    if not os.path.exists(prompt_file):
        raise FileNotFoundError(f"Judge prompts file not found: {prompt_file}")

    prompts: Dict[str, dict] = {}
    with open(prompt_file) as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                prompts[record["name"]] = record

    logger.info("Loaded %d judge prompt templates", len(prompts))
    return prompts


def get_model_list(answer_dir: str) -> List[str]:
    """Get list of model names from answer directory.

    Args:
        answer_dir: Path to directory containing answer JSONL files.

    Returns:
        Sorted list of model name strings.
    """
    file_paths = glob.glob(os.path.join(answer_dir, "*.jsonl"))
    file_names = sorted(
        [os.path.splitext(os.path.basename(f))[0] for f in file_paths]
    )
    return file_names
