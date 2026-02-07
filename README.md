# MT-Bench Evaluation

> Evaluate language models on MT-Bench using LLM-as-a-judge with GPT-4 for automated scoring.

## Overview

### What is this?

MT-Bench is a benchmark of 80 challenging multi-turn questions spanning 8 categories (writing, roleplay, reasoning, math, coding, extraction, STEM, humanities). This pipeline automates the full evaluation loop: generate model answers, have GPT-4 judge them on a 1-10 scale, and display comparative results. It comes from the [LMSYS FastChat](https://github.com/lm-sys/FastChat) project and the research paper [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685).

### Why use this?

Manually evaluating LLM outputs is slow, expensive, and inconsistent. MT-Bench provides a standardized question set with automated GPT-4 scoring that correlates well with human judgment. Instead of organizing human evaluators, you get reproducible, comparable scores across models in a fraction of the time.

### When to use this?

Use this workflow when you need to:

- Benchmark a fine-tuned model against established baselines
- Compare multiple models on the same question set
- Measure the impact of training data or hyperparameter changes
- Validate model quality before deployment

**Example use cases:**
- Score a new Vicuna fine-tune against GPT-3.5-Turbo and Llama-2
- Compare LoRA vs full fine-tuning on conversational quality
- Track model quality regressions across training runs

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU with 16+ GB VRAM (for local model evaluation; not needed for API-only models)
- OpenAI API key (for GPT-4 judging)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lm-sys-fastchat-mt-bench-evaluation.git
cd workflow-lm-sys-fastchat-mt-bench-evaluation
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="sk-..."
```

### Basic Usage

The workflow has three steps: generate answers, generate judgments, display results.

```bash
# Step 1: Generate answers with a local model
python scripts/generate_answers.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --model-id vicuna-7b-v1.5

# Step 2: Have GPT-4 judge the answers
python scripts/generate_judgments.py \
    --model-list vicuna-7b-v1.5 \
    --yes

# Step 3: Display results
python scripts/show_results.py
```

---

## Project Structure

```
workflow-lm-sys-fastchat-mt-bench-evaluation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml               # Default evaluation parameters
├── data/
│   ├── judge_prompts.jsonl         # GPT-4 judge prompt templates
│   └── mt_bench/
│       ├── question.jsonl          # 80 benchmark questions (160 turns)
│       ├── reference_answer/       # GPT-4 reference answers (for math/reasoning)
│       │   └── gpt-4.jsonl
│       ├── model_answer/           # Generated answers (output)
│       └── model_judgment/         # Judge scores (output)
├── src/
│   ├── __init__.py
│   ├── generation/                 # Answer generation
│   │   ├── __init__.py
│   │   ├── local_model.py          # Local HuggingFace model generation
│   │   └── api_model.py            # API model generation (OpenAI, Anthropic)
│   ├── evaluation/                 # Judgment and scoring
│   │   ├── __init__.py
│   │   ├── judge.py                # LLM-as-a-judge logic
│   │   └── results.py              # Score aggregation and display
│   └── utils/                      # Shared utilities
│       ├── __init__.py
│       ├── data_loader.py          # JSONL data loading
│       └── api_clients.py          # OpenAI/Anthropic API wrappers
└── scripts/
    ├── generate_answers.py         # Entry point: generate model answers
    ├── generate_judgments.py        # Entry point: run LLM judge
    └── show_results.py             # Entry point: display scores
```

**Why this structure?** This is an evaluation/benchmarking workflow with a clear three-stage pipeline (generate → judge → report). The `src/` directory separates the generation stage from the evaluation stage, with shared utilities extracted into `src/utils/`. The `data/` directory holds both the benchmark inputs (questions, prompts) and outputs (answers, judgments), mirroring the original FastChat layout. Entry points in `scripts/` correspond 1:1 with pipeline stages.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model-path` | HuggingFace model path or local directory | — |
| `--model-id` | Identifier for result tracking | — |
| `--judge-model` | LLM used as judge | `gpt-4` |
| `--mode` | Grading mode: `single`, `pairwise-baseline`, `pairwise-all` | `single` |
| `--parallel` | Concurrent API calls for judging | `1` |
| `--max-new-token` | Max tokens per generated response | `1024` |
| `--num-gpus-total` | Total GPUs for parallel generation | `1` |
| `--baseline-model` | Baseline for pairwise comparison | `gpt-3.5-turbo` |

### Temperature by Category

Temperatures are set per question category to balance creativity and precision:

| Category | Temperature |
|----------|-------------|
| Writing, Roleplay | 0.7 |
| STEM, Humanities | 0.1 |
| Math, Coding, Reasoning, Extraction | 0.0 |

See `config/default.yaml` for the full configuration.

---

## Detailed Usage

### Step 1: Generate Model Answers

**Local model (HuggingFace):**

```bash
python scripts/generate_answers.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --model-id vicuna-7b-v1.5 \
    --num-gpus-per-model 1 \
    --num-gpus-total 1
```

**API model (OpenAI/Anthropic):**

```bash
python scripts/generate_answers.py \
    --model gpt-3.5-turbo \
    --api-model \
    --parallel 4
```

**Multi-GPU parallel generation:**

```bash
python scripts/generate_answers.py \
    --model-path meta-llama/Llama-2-13b-chat-hf \
    --model-id llama-2-13b-chat \
    --num-gpus-per-model 2 \
    --num-gpus-total 4
```

Answers are saved to `data/mt_bench/model_answer/{model-id}.jsonl`.

### Step 2: Generate Judgments

**Single-answer grading (recommended):**

Each answer is scored independently by GPT-4 on a 1-10 scale.

```bash
python scripts/generate_judgments.py \
    --model-list vicuna-7b-v1.5 \
    --parallel 4 \
    --yes
```

**Pairwise comparison against baseline:**

```bash
python scripts/generate_judgments.py \
    --mode pairwise-baseline \
    --model-list vicuna-7b-v1.5 \
    --baseline-model gpt-3.5-turbo \
    --yes
```

**All pairwise comparisons:**

```bash
python scripts/generate_judgments.py \
    --mode pairwise-all \
    --model-list vicuna-7b-v1.5 llama-2-7b-chat \
    --parallel 4 \
    --yes
```

Judgments are saved to `data/mt_bench/model_judgment/`.

### Step 3: Display Results

```bash
# All models, single-answer scores
python scripts/show_results.py

# Specific models only
python scripts/show_results.py --model-list vicuna-7b-v1.5 llama-2-7b-chat

# Pairwise win rates
python scripts/show_results.py --mode pairwise-baseline
```

**Single mode output** shows per-model average scores (turn 1, turn 2, overall):

```
########## Average ##########
                     score
model
gpt-4              8.990625
claude-v1           7.900000
vicuna-7b-v1.5      6.268750
```

**Pairwise mode output** shows win/loss/tie rates with adjusted win rate:

```
                   win  loss  tie  win_rate  loss_rate  win_rate_adjusted
model
vicuna-7b-v1.5      45    30    5    0.5625     0.375            0.59375
```

### Evaluation Modes

| Mode | What it measures | When to use |
|------|-----------------|-------------|
| `single` | Absolute quality (1-10 scale) | Default; comparing many models |
| `pairwise-baseline` | Win rate vs a reference model | Benchmarking against GPT-3.5-Turbo |
| `pairwise-all` | Head-to-head across all pairs | Detailed relative comparison |

---

## References

- [FastChat Repository](https://github.com/lm-sys/FastChat) — Original implementation
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — Research paper
- [Chatbot Arena Leaderboard](https://huggingface.co/spaces/lmsys/chatbot-arena-leaderboard) — Live leaderboard

---

## License

This project is based on [FastChat](https://github.com/lm-sys/FastChat) by LMSYS, licensed under the Apache License 2.0.
