"""Print the reward log an RLM run writes (`rewards.jsonl`, one row per training step and per evaluation).

Usage:
    python show_rewards.py /root/shared_data/rlm/<run_id>/rewards.jsonl
    python show_rewards.py <rewards.jsonl> --split eval/oolong
    python show_rewards.py <rewards.jsonl> --profile root
"""

import json
from pathlib import Path

import typer

_REWARD_COLUMNS = (
    *("num_samples", "score", "score_std", "has_final_answer"),
    *("iterations", "sub_llm_calls", "sub_llm_errors"),
)
_ENGINE_SPLIT = ("queue_time", "prefill_time", "decode_time", "prompt_tokens", "cached_tokens", "completion_tokens")
_PROFILE_COLUMNS = {  # seconds and tokens per episode
    "wall": ("rollout_time", "root_time", "sub_llm_time", "code_time"),
    "root": tuple(f"root_{key}" for key in _ENGINE_SPLIT),
    "sub": tuple(f"sub_{key}" for key in _ENGINE_SPLIT),
}


def main(path: Path, split: str = "", profile: str = ""):
    """--profile wall|root|sub prints the time columns instead: wall time, or the engines' split for root turns or
    for llm_query calls."""
    columns = ("step", *(_PROFILE_COLUMNS[profile] if profile else _REWARD_COLUMNS))
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for name in sorted({row["split"] for row in rows}):
        if split and name != split:
            continue
        print(f"\n[{name}]")
        print("  ".join(f"{column:>16}" for column in columns))
        for row in rows:
            if row["split"] == name:
                print("  ".join(f"{_cell(row.get(column)):>16}" for column in columns))


def _cell(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


if __name__ == "__main__":
    typer.run(main)
