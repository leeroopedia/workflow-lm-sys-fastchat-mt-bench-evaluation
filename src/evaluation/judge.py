"""
LLM-as-a-Judge evaluation for MT-Bench.

Implements single-answer grading and pairwise comparison modes
using GPT-4 (or other LLM judges) to score model responses.
"""

import ast
import dataclasses
import json
import logging
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from src.utils.api_clients import (
    chat_completion_openai,
    chat_completion_anthropic,
    API_ERROR_OUTPUT,
)

logger = logging.getLogger(__name__)

# Score extraction patterns
TWO_SCORE_PATTERN = re.compile(r"\[\[(\d+\.?\d*),\s?(\d+\.?\d*)\]\]")
TWO_SCORE_PATTERN_BACKUP = re.compile(r"\[(\d+\.?\d*),\s?(\d+\.?\d*)\]")
ONE_SCORE_PATTERN = re.compile(r"\[\[(\d+\.?\d*)\]\]")
ONE_SCORE_PATTERN_BACKUP = re.compile(r"\[(\d+\.?\d*)\]")

TIE_DELTA = 0.1

# Categories requiring reference answers
NEED_REF_CATS = ["math", "reasoning", "coding", "arena-hard-200"]

# Known model lists for routing API calls
OPENAI_MODELS = {
    "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4-0314", "gpt-4-0613",
    "gpt-4-turbo-preview", "gpt-4-1106-preview",
    "gpt-3.5-turbo", "gpt-3.5-turbo-0301", "gpt-3.5-turbo-0613",
    "gpt-3.5-turbo-1106",
}

ANTHROPIC_MODELS = {
    "claude-2", "claude-2.0", "claude-2.1", "claude-instant-1", "claude-instant-1.2",
    "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307",
}


@dataclasses.dataclass
class Judge:
    """Configuration for a judge model and its prompt template."""

    model_name: str
    prompt_template: dict
    ref_based: bool = False
    multi_turn: bool = False


@dataclasses.dataclass
class MatchSingle:
    """A single-answer grading match."""

    question: dict
    model: str
    answer: dict
    judge: Judge
    ref_answer: Optional[dict] = None
    multi_turn: bool = False


@dataclasses.dataclass
class MatchPair:
    """A pairwise comparison match."""

    question: dict
    model_1: str
    model_2: str
    answer_1: dict
    answer_2: dict
    judge: Judge
    ref_answer: Optional[dict] = None
    multi_turn: bool = False


def make_judge_single(judge_model: str, judge_prompts: dict) -> Dict[str, Judge]:
    """Create judge configurations for single-answer grading.

    Args:
        judge_model: Name of the judge model (e.g., "gpt-4").
        judge_prompts: Dict of loaded judge prompt templates.

    Returns:
        Dict mapping judge keys to Judge instances.
    """
    return {
        "default": Judge(judge_model, judge_prompts["single-v1"]),
        "math": Judge(judge_model, judge_prompts["single-math-v1"], ref_based=True),
        "default-mt": Judge(
            judge_model, judge_prompts["single-v1-multi-turn"], multi_turn=True
        ),
        "math-mt": Judge(
            judge_model,
            judge_prompts["single-math-v1-multi-turn"],
            ref_based=True,
            multi_turn=True,
        ),
    }


def make_judge_pairwise(judge_model: str, judge_prompts: dict) -> Dict[str, Judge]:
    """Create judge configurations for pairwise comparison.

    Args:
        judge_model: Name of the judge model.
        judge_prompts: Dict of loaded judge prompt templates.

    Returns:
        Dict mapping judge keys to Judge instances.
    """
    return {
        "default": Judge(judge_model, judge_prompts["pair-v2"]),
        "math": Judge(judge_model, judge_prompts["pair-math-v1"], ref_based=True),
        "default-mt": Judge(
            judge_model, judge_prompts["pair-v2-multi-turn"], multi_turn=True
        ),
        "math-mt": Judge(
            judge_model,
            judge_prompts["pair-math-v1-multi-turn"],
            ref_based=True,
            multi_turn=True,
        ),
    }


def make_match_single(
    questions: List[dict],
    models: List[str],
    model_answers: dict,
    judge: Judge,
    baseline_model: Optional[str] = None,
    ref_answers: Optional[dict] = None,
    multi_turn: bool = False,
) -> List[MatchSingle]:
    """Create single-answer grading matches.

    Args:
        questions: List of question dicts.
        models: List of model names to evaluate.
        model_answers: Nested dict of model answers.
        judge: Judge configuration.
        baseline_model: Unused for single mode (kept for API consistency).
        ref_answers: Optional reference answers for math/reasoning categories.
        multi_turn: Whether to evaluate the second turn.

    Returns:
        List of MatchSingle instances.
    """
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for model in models:
            q_id = q["question_id"]
            answer = model_answers[model][q_id]
            if ref_answers is not None:
                ref = ref_answers[judge.model_name][q_id]
                matches.append(
                    MatchSingle(dict(q), model, answer, judge, ref_answer=ref, multi_turn=multi_turn)
                )
            else:
                matches.append(
                    MatchSingle(dict(q), model, answer, judge, multi_turn=multi_turn)
                )
    return matches


def make_match_pairwise(
    questions: List[dict],
    models: List[str],
    model_answers: dict,
    judge: Judge,
    baseline_model: Optional[str] = None,
    ref_answers: Optional[dict] = None,
    multi_turn: bool = False,
) -> List[MatchPair]:
    """Create pairwise comparison matches against a baseline.

    Args:
        questions: List of question dicts.
        models: List of model names.
        model_answers: Nested dict of model answers.
        judge: Judge configuration.
        baseline_model: Baseline model for comparison.
        ref_answers: Optional reference answers.
        multi_turn: Whether to evaluate the second turn.

    Returns:
        List of MatchPair instances.
    """
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for model in models:
            q_id = q["question_id"]
            if model == baseline_model:
                continue
            a_1 = model_answers[model][q_id]
            a_2 = model_answers[baseline_model][q_id]
            if ref_answers is not None:
                ref = ref_answers[judge.model_name][q_id]
                matches.append(
                    MatchPair(dict(q), model, baseline_model, a_1, a_2, judge, ref_answer=ref, multi_turn=multi_turn)
                )
            else:
                matches.append(
                    MatchPair(dict(q), model, baseline_model, a_1, a_2, judge, multi_turn=multi_turn)
                )
    return matches


def make_match_all_pairs(
    questions: List[dict],
    models: List[str],
    model_answers: dict,
    judge: Judge,
    baseline_model: Optional[str] = None,
    ref_answers: Optional[dict] = None,
    multi_turn: bool = False,
) -> List[MatchPair]:
    """Create pairwise comparison matches for all model pairs.

    Args:
        questions: List of question dicts.
        models: List of model names.
        model_answers: Nested dict of model answers.
        judge: Judge configuration.
        baseline_model: Unused (kept for API consistency).
        ref_answers: Optional reference answers.
        multi_turn: Whether to evaluate the second turn.

    Returns:
        List of MatchPair instances.
    """
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                q_id = q["question_id"]
                m_1, m_2 = models[i], models[j]
                a_1 = model_answers[m_1][q_id]
                a_2 = model_answers[m_2][q_id]
                if ref_answers is not None:
                    ref = ref_answers[judge.model_name][q_id]
                    matches.append(
                        MatchPair(dict(q), m_1, m_2, a_1, a_2, judge, ref_answer=ref, multi_turn=multi_turn)
                    )
                else:
                    matches.append(
                        MatchPair(dict(q), m_1, m_2, a_1, a_2, judge, multi_turn=multi_turn)
                    )
    return matches


def _build_single_prompt(
    question: dict,
    answer: dict,
    judge: Judge,
    ref_answer: Optional[dict],
    multi_turn: bool,
) -> Tuple[str, str]:
    """Build the user prompt for single-answer grading.

    Returns:
        Tuple of (system_prompt, user_prompt).
    """
    kwargs = {}
    if ref_answer is not None:
        kwargs["ref_answer_1"] = ref_answer["choices"][0]["turns"][0]
        if multi_turn:
            kwargs["ref_answer_2"] = ref_answer["choices"][0]["turns"][1]

    if multi_turn:
        user_prompt = judge.prompt_template["prompt_template"].format(
            question_1=question["turns"][0],
            question_2=question["turns"][1],
            answer_1=answer["choices"][0]["turns"][0],
            answer_2=answer["choices"][0]["turns"][1],
            **kwargs,
        )
    else:
        user_prompt = judge.prompt_template["prompt_template"].format(
            question=question["turns"][0],
            answer=answer["choices"][0]["turns"][0],
            **kwargs,
        )

    system_prompt = judge.prompt_template["system_prompt"]
    return system_prompt, user_prompt


def _call_judge(model: str, system_prompt: str, user_prompt: str) -> str:
    """Call the judge model API.

    Args:
        model: Judge model name.
        system_prompt: System prompt for the judge.
        user_prompt: User prompt containing the evaluation task.

    Returns:
        Judge response text.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if model in OPENAI_MODELS or model.startswith("gpt-"):
        return chat_completion_openai(model, messages, temperature=0, max_tokens=2048)
    elif model in ANTHROPIC_MODELS or model.startswith("claude-"):
        return chat_completion_anthropic(
            model,
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            temperature=0,
            max_tokens=1024,
        )
    else:
        raise ValueError(f"Unknown judge model: {model}")


def run_judge_single(
    question: dict,
    answer: dict,
    judge: Judge,
    ref_answer: Optional[dict] = None,
    multi_turn: bool = False,
) -> Tuple[float, str, str]:
    """Run single-answer grading for one question.

    Args:
        question: Question dict.
        answer: Model answer dict.
        judge: Judge configuration.
        ref_answer: Optional reference answer.
        multi_turn: Whether this is a second-turn evaluation.

    Returns:
        Tuple of (score, user_prompt, judgment_text).
    """
    system_prompt, user_prompt = _build_single_prompt(
        question, answer, judge, ref_answer, multi_turn
    )
    judgment = _call_judge(judge.model_name, system_prompt, user_prompt)

    rating = -1.0
    if judge.prompt_template["output_format"] == "[[rating]]":
        match = re.search(ONE_SCORE_PATTERN, judgment)
        if not match:
            match = re.search(ONE_SCORE_PATTERN_BACKUP, judgment)
        if match:
            rating = ast.literal_eval(match.groups()[0])

    return rating, user_prompt, judgment


def play_a_match_single(match: MatchSingle, output_file: str) -> dict:
    """Execute a single-answer grading match and write the result.

    Args:
        match: MatchSingle instance.
        output_file: Path to append the judgment JSONL record.

    Returns:
        Result dict with question_id, model, score, judgment, etc.
    """
    score, user_prompt, judgment = run_judge_single(
        match.question, match.answer, match.judge, match.ref_answer, match.multi_turn
    )

    turn = 1 if not match.multi_turn else 2
    result = {
        "question_id": match.question["question_id"],
        "model": match.model,
        "judge": (match.judge.model_name, match.judge.prompt_template["name"]),
        "user_prompt": user_prompt,
        "judgment": judgment,
        "score": score,
        "turn": turn,
        "tstamp": time.time(),
    }

    logger.info(
        "question: %d, turn: %d, model: %s, score: %.1f",
        match.question["question_id"],
        turn,
        match.model,
        score,
    )

    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "a") as fout:
            fout.write(json.dumps(result) + "\n")

    return result


def run_judge_pair(
    question: dict,
    answer_a: dict,
    answer_b: dict,
    judge: Judge,
    ref_answer: Optional[dict] = None,
    multi_turn: bool = False,
) -> Tuple[str, str, str]:
    """Run pairwise comparison for one question.

    Args:
        question: Question dict.
        answer_a: First model's answer dict.
        answer_b: Second model's answer dict.
        judge: Judge configuration.
        ref_answer: Optional reference answer.
        multi_turn: Whether this is a second-turn evaluation.

    Returns:
        Tuple of (winner, user_prompt, judgment_text).
        Winner is "A", "B", "tie", or "error".
    """
    kwargs = {}
    if ref_answer is not None:
        kwargs["ref_answer_1"] = ref_answer["choices"][0]["turns"][0]
        if multi_turn:
            kwargs["ref_answer_2"] = ref_answer["choices"][0]["turns"][1]

    if multi_turn:
        user_prompt = judge.prompt_template["prompt_template"].format(
            question_1=question["turns"][0],
            question_2=question["turns"][1],
            answer_a_1=answer_a["choices"][0]["turns"][0],
            answer_b_1=answer_b["choices"][0]["turns"][0],
            answer_a_2=answer_a["choices"][0]["turns"][1],
            answer_b_2=answer_b["choices"][0]["turns"][1],
            **kwargs,
        )
    else:
        user_prompt = judge.prompt_template["prompt_template"].format(
            question=question["turns"][0],
            answer_a=answer_a["choices"][0]["turns"][0],
            answer_b=answer_b["choices"][0]["turns"][0],
            **kwargs,
        )

    system_prompt = judge.prompt_template["system_prompt"]
    judgment = _call_judge(judge.model_name, system_prompt, user_prompt)

    winner = "error"
    output_format = judge.prompt_template["output_format"]

    if output_format == "[[A]]":
        if "[[A]]" in judgment:
            winner = "A"
        elif "[[B]]" in judgment:
            winner = "B"
        elif "[[C]]" in judgment:
            winner = "tie"
    elif output_format == "[[rating_a,rating_b]]":
        match = re.search(TWO_SCORE_PATTERN, judgment)
        if not match:
            match = re.search(TWO_SCORE_PATTERN_BACKUP, judgment)
        if match:
            scores = [ast.literal_eval(s.strip()) for s in match.groups()]
            if abs(scores[0] - scores[1]) <= TIE_DELTA:
                winner = "tie"
            elif scores[0] > scores[1]:
                winner = "A"
            else:
                winner = "B"

    return winner, user_prompt, judgment


def play_a_match_pair(match: MatchPair, output_file: str) -> dict:
    """Execute a pairwise comparison match and write the result.

    Runs the comparison in both directions (A vs B and B vs A)
    to reduce position bias.

    Args:
        match: MatchPair instance.
        output_file: Path to append the judgment JSONL record.

    Returns:
        Result dict with question_id, model_1, model_2, winners, judgments, etc.
    """
    g1_winner, g1_user_prompt, g1_judgment = run_judge_pair(
        match.question, match.answer_1, match.answer_2,
        match.judge, match.ref_answer, match.multi_turn,
    )
    g2_winner, g2_user_prompt, g2_judgment = run_judge_pair(
        match.question, match.answer_2, match.answer_1,
        match.judge, match.ref_answer, match.multi_turn,
    )

    g1_map = {"A": "model_1", "B": "model_2"}
    g2_map = {"A": "model_2", "B": "model_1"}
    g1_winner = g1_map.get(g1_winner, g1_winner)
    g2_winner = g2_map.get(g2_winner, g2_winner)

    turn = 1 if not match.multi_turn else 2
    result = {
        "question_id": match.question["question_id"],
        "model_1": match.model_1,
        "model_2": match.model_2,
        "g1_winner": g1_winner,
        "g2_winner": g2_winner,
        "judge": (match.judge.model_name, match.judge.prompt_template["name"]),
        "g1_user_prompt": g1_user_prompt,
        "g1_judgment": g1_judgment,
        "g2_user_prompt": g2_user_prompt,
        "g2_judgment": g2_judgment,
        "turn": turn,
        "tstamp": time.time(),
    }

    logger.info(
        "question: %d, turn: %d, model_1: %s, model_2: %s, g1_winner: %s, g2_winner: %s",
        match.question["question_id"],
        turn,
        match.model_1,
        match.model_2,
        g1_winner,
        g2_winner,
    )

    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "a") as fout:
            fout.write(json.dumps(result) + "\n")

    return result


def check_data(
    questions: List[dict],
    model_answers: dict,
    ref_answers: dict,
    models: List[str],
    judges: Dict[str, Judge],
) -> None:
    """Validate that all required data is present before running evaluation.

    Args:
        questions: List of question dicts.
        model_answers: Nested dict of model answers.
        ref_answers: Nested dict of reference answers.
        models: List of model names to evaluate.
        judges: Dict of Judge configurations.

    Raises:
        AssertionError: If any required data is missing.
    """
    for m in models:
        assert m in model_answers, f"Missing model answer for '{m}'"
        m_answer = model_answers[m]
        for q in questions:
            assert (
                q["question_id"] in m_answer
            ), f"Missing model '{m}' answer to question {q['question_id']}"

    for jg in judges.values():
        if not jg.ref_based:
            continue
        for q in questions:
            if q["category"] not in NEED_REF_CATS:
                continue
            assert (
                q["question_id"] in ref_answers[jg.model_name]
            ), f"Missing reference answer for question {q['question_id']} (judge: {jg.model_name})"
