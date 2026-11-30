"""OOLONG-synth long-context QA for the RLM example: the miles prompt data and the answer scorer.

Both follow ``training/environments/oolong`` in https://github.com/alexzhang13/rlm, which cannot be
imported here because it imports Verifiers. Run as a script, this writes one jsonl per split plus one
text file per context: a context is 100 KB to 1 MB of text that only the REPL reads, so the jsonl
carries its path, not its content.

Usage:
    python oolong.py --output-dir /root/datasets/rlm-oolong
"""

import ast
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Annotated

import dateutil.parser
import typer
from datasets import load_dataset

_HF_DATASET = "oolongbench/oolong-synth"
_COMPARISON_PHRASES = ("more common than", "less common than", "same frequency as")
_QUESTION_INSTRUCTION = (
    "The context contains thousands of general-knowledge questions, one per "
    "line. Each line has a User ID and a question, and each question's answer "
    "falls into one of 6 categories: 'numeric value', 'entity', 'location', "
    "'description and abstract concept', 'abbreviation', 'human being'. "
    "Answer the following aggregate question."
)


def score(*, answer: str, answer_type: str, output: str) -> float:
    """OOLONG-synth's score of ``output`` against the dataset's ``answer`` field, in [0, 1]."""
    try:
        if "datetime" in answer:
            gold = datetime.strptime(answer, "[datetime.date(%Y, %m, %d)]")
        else:
            gold = ast.literal_eval(answer)[0]
    except Exception:
        gold = answer
    gold_text = str(gold)
    parsed = _parse_answer(output)

    if parsed.lower() == gold_text.lower():
        return 1.0
    if answer_type == "ANSWER_TYPE.NUMERIC":
        try:
            return 0.75 ** abs(int(gold) - int(parsed))
        except Exception:
            return 0.0
    if answer_type == "ANSWER_TYPE.DATE":
        try:
            return 1.0 if dateutil.parser.parse(parsed) == gold else 0.0
        except Exception:
            return 0.0
    if gold_text and gold_text.lower() not in _COMPARISON_PHRASES and gold_text.lower() in output.lower():
        return 1.0
    return 0.0


def _parse_answer(output: str) -> str:
    lowered = output.lower()
    phrases = [(lowered.rfind(phrase), phrase) for phrase in _COMPARISON_PHRASES if phrase in lowered]
    if phrases:
        return max(phrases)[1]
    if ":" not in output:
        return output if len(output) < 20 else output.split()[-1]
    return output.split(":")[-1].strip().replace("*", "").replace("[", "").replace("]", "")


def _select(rows, *, dataset_name: str, min_ctx: int, max_ctx: int, exclude_numeric: bool) -> list[dict]:
    return [
        row
        for row in rows
        if row["dataset"] == dataset_name
        and min_ctx <= row["context_len"] <= max_ctx
        and not (exclude_numeric and row["answer_type"] == "ANSWER_TYPE.NUMERIC")
    ]


def _write_split(rows: list[dict], *, output_dir: Path, name: str) -> None:
    context_dir = output_dir / "contexts"
    context_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{name}.jsonl", "w") as f:
        for row in rows:
            context_path = context_dir / f"{row['id']}.txt"
            context_path.write_text(row["context_window_text"])
            task = {
                "id": row["id"],
                "dataset": row["dataset"],
                "answer": str(row["answer"]),
                "answer_type": row["answer_type"],
                "root_prompt": f"{_QUESTION_INSTRUCTION}\n\nQuestion: {row['question']}",
                "context_path": str(context_path),
            }
            # the agent builds the RLM prompt from `task`; `prompt` only satisfies the loader
            prompt = [{"role": "user", "content": row["question"]}]
            f.write(json.dumps({"prompt": prompt, "label": task["answer"], "metadata": {"task": task}}) + "\n")
    print(f"wrote {len(rows)} rows to {output_dir / name}.jsonl")


def main(
    output_dir: Annotated[Path, typer.Option()],
    train_dataset: str = "spam",
    train_min_ctx: int = 32768,
    train_max_ctx: int = 65536,
    eval_dataset: str = "trec_coarse",
    eval_ctx: int = 131072,
    eval_num_examples: int = 25,
    seed: int = 42,
):
    """Write `train.jsonl` and `eval.jsonl` with the selection of RLM's `rlm-qwen3-30b-example.toml`."""
    rows = load_dataset(_HF_DATASET, split="validation")
    train = _select(
        rows, dataset_name=train_dataset, min_ctx=train_min_ctx, max_ctx=train_max_ctx, exclude_numeric=True
    )
    evaluation = _select(rows, dataset_name=eval_dataset, min_ctx=eval_ctx, max_ctx=eval_ctx, exclude_numeric=False)
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(evaluation)
    _write_split(train, output_dir=output_dir, name="train")
    _write_split(evaluation[:eval_num_examples], output_dir=output_dir, name="eval")


if __name__ == "__main__":
    typer.run(main)
