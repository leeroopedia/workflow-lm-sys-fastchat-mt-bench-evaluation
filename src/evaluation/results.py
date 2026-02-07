"""
Display and aggregate MT-Bench evaluation results.

Reads judgment JSONL files and produces summary tables showing
per-model, per-category scores (single mode) or win rates (pairwise mode).
"""

import logging
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def display_result_single(
    input_file: str,
    model_list: Optional[List[str]] = None,
    bench_name: str = "mt_bench",
) -> pd.DataFrame:
    """Display single-answer grading results.

    Reads a judgment JSONL file and prints average scores per model
    for turn 1, turn 2, and overall average.

    Args:
        input_file: Path to the judgment JSONL file.
        model_list: Optional list of models to filter results.
        bench_name: Benchmark name (affects multi-turn display).

    Returns:
        DataFrame with average scores per model.
    """
    print(f"Input file: {input_file}")
    df_all = pd.read_json(input_file, lines=True)
    df = df_all[["model", "score", "turn"]]
    df = df[df["score"] != -1]

    if model_list is not None:
        df = df[df["model"].isin(model_list)]

    print("\n########## First turn ##########")
    df_1 = df[df["turn"] == 1].groupby(["model", "turn"]).mean(numeric_only=True)
    print(df_1.sort_values(by="score", ascending=False))

    if bench_name == "mt_bench":
        print("\n########## Second turn ##########")
        df_2 = df[df["turn"] == 2].groupby(["model", "turn"]).mean(numeric_only=True)
        print(df_2.sort_values(by="score", ascending=False))

        print("\n########## Average ##########")
        df_3 = df[["model", "score"]].groupby(["model"]).mean(numeric_only=True)
        print(df_3.sort_values(by="score", ascending=False))
        return df_3.sort_values(by="score", ascending=False)

    return df_1.sort_values(by="score", ascending=False)


def display_result_pairwise(
    input_file: str,
    model_list: Optional[List[str]] = None,
    baseline_model: Optional[str] = "gpt-3.5-turbo",
) -> pd.DataFrame:
    """Display pairwise comparison results.

    Reads a judgment JSONL file and prints win/loss/tie rates with
    adjusted win rate (ties count as 0.5 win + 0.5 loss).

    Args:
        input_file: Path to the judgment JSONL file.
        model_list: Optional list of models to filter results.
        baseline_model: Baseline model to exclude from results display.

    Returns:
        DataFrame with win rates per model.
    """
    print(f"Input file: {input_file}")
    df_all = pd.read_json(input_file, lines=True)
    df_all = df_all[
        (df_all["g1_winner"] != "error") & (df_all["g2_winner"] != "error")
    ]

    list_res = []
    for _, row in df_all.iterrows():
        if model_list is not None and row["model_1"] not in model_list:
            continue
        if baseline_model is not None:
            if baseline_model not in [row["model_1"], row["model_2"]]:
                continue

        if row["g1_winner"] == "tie" or row["g1_winner"] != row["g2_winner"]:
            list_res.append({"model": row["model_1"], "win": 0, "loss": 0, "tie": 1})
            list_res.append({"model": row["model_2"], "win": 0, "loss": 0, "tie": 1})
        else:
            if row["g1_winner"] == "model_1":
                winner = row["model_1"]
                loser = row["model_2"]
            else:
                winner = row["model_2"]
                loser = row["model_1"]
            list_res.append({"model": winner, "win": 1, "loss": 0, "tie": 0})
            list_res.append({"model": loser, "win": 0, "loss": 1, "tie": 0})

    df = pd.DataFrame(list_res)
    df = df.groupby(["model"]).sum()

    if baseline_model is not None:
        df = df[df.index != baseline_model]

    df["win_rate"] = df["win"] / (df["win"] + df["loss"] + df["tie"])
    df["loss_rate"] = df["loss"] / (df["win"] + df["loss"] + df["tie"])
    df["win_rate_adjusted"] = (df["win"] + 0.5 * df["tie"]) / (
        df["win"] + df["loss"] + df["tie"]
    )

    print(df.sort_values(by="win_rate_adjusted", ascending=False))
    return df.sort_values(by="win_rate_adjusted", ascending=False)
