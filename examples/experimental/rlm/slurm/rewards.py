#!/usr/bin/env python3
"""Print or plot the rewards of a staged RLM run, with stage-local steps mapped to steps of the whole run.

Usage: python3 rewards.py <run-name> [wall|root|sub|plot]

Without a view, the reward columns per step. `wall`, `root` and `sub` are time profiles: wall time per part of an
episode, and the engines' queue/prefill/decode split for root turns and for llm_query calls. `plot` draws the train
score (10-step mean) and the evaluation score against step in the terminal.

Reads $RLM_OUT/<run-name>-s*/rewards.jsonl; RLM_OUT defaults to /scratch/$USER/rlm-out/rlm.
"""

import json
import os
import shutil
import sys
from pathlib import Path

OUT = Path(os.environ.get("RLM_OUT") or f"/scratch/{os.environ['USER']}/rlm-out/rlm")
ENGINE = ("queue_time", "prefill_time", "decode_time", "prompt_tokens", "cached_tokens", "completion_tokens")
VIEWS = {
    "": ("num_samples", "score", "score_std", "has_final_answer", "iterations", "sub_llm_calls", "sub_llm_errors"),
    "wall": ("rollout_time", "root_time", "sub_llm_time", "code_time"),
    "root": tuple(f"root_{k}" for k in ENGINE),
    "sub": tuple(f"sub_{k}" for k in ENGINE),
}
BLUE, ORANGE, RESET = "\033[38;2;80;150;230m", "\033[38;2;230;120;50m", "\033[0m"
BRAILLE_BITS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


def load_rows(run: str) -> list[dict]:
    rows = []
    for stage_dir in sorted(OUT.glob(f"{run}-s*"), key=lambda d: int(d.name.rsplit("-s", 1)[1])):
        log, offset = stage_dir / "rewards.jsonl", stage_dir / "offset"
        if not log.is_file() or not offset.is_file():
            continue
        base = int(offset.read_text())
        for line in log.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row | {"stage": stage_dir.name.rsplit("-", 1)[1], "step": base + row["step"]})
    return rows


def cell(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def print_table(rows: list[dict], view: str) -> None:
    columns = ("stage", "step", *VIEWS[view])
    for split in sorted({row["split"] for row in rows}):
        print(f"\n[{split}]")
        print("  ".join(f"{column:>16}" for column in columns))
        for row in rows:
            if row["split"] == split:
                print("  ".join(f"{cell(row.get(column)):>16}" for column in columns))


def print_plot(run: str, rows: list[dict]) -> None:
    """Braille cells, so it needs no image protocol; a step run twice keeps its last score."""
    train = sorted({row["step"]: row["score"] for row in rows if row["split"] == "train"}.items())
    evaluation = sorted({row["step"]: row["score"] for row in rows if row["split"] != "train"}.items())
    if not train:
        print("no train rows yet")
        return
    smoothed = []
    for i, (step, _) in enumerate(train):
        window = [score for _, score in train[max(0, i - 9) : i + 1]]
        smoothed.append((step, sum(window) / len(window)))
    max_step = max(train[-1][0], 1)
    num_cols, num_rows = max(40, shutil.get_terminal_size().columns - 8), 20
    width, height = num_cols * 2, num_rows * 4
    dots: dict[tuple[int, int], int] = {}
    colors: dict[tuple[int, int], str] = {}

    def draw(points: list[tuple[int, float]], color: str) -> None:
        pixels = [(round(step / max_step * (width - 1)), round((1 - score) * (height - 1))) for step, score in points]
        for (x0, y0), (x1, y1) in zip(pixels, pixels[1:], strict=False):
            length = max(abs(x1 - x0), abs(y1 - y0), 1)
            for k in range(length + 1):
                x, y = round(x0 + (x1 - x0) * k / length), round(y0 + (y1 - y0) * k / length)
                key = (x // 2, y // 4)
                dots[key] = dots.get(key, 0) | BRAILLE_BITS[y % 4][x % 2]
                colors[key] = color

    draw(smoothed, BLUE)
    draw(evaluation, ORANGE)
    print(f"{run}: {BLUE}train (10-step mean){ORANGE}  eval{RESET}   score vs step")
    for r in range(num_rows):
        label = f"{1 - r / num_rows:4.1f} |" if r % 4 == 0 else "     |"
        cells = (
            f"{colors[(c, r)]}{chr(0x2800 + dots[(c, r)])}{RESET}" if (c, r) in dots else " " for c in range(num_cols)
        )
        print(label + "".join(cells))
    print(" 0.0 +" + "-" * num_cols)
    print("      0" + f"{max_step // 2}".center(num_cols - 2) + f"{max_step}")


def main(run: str, view: str = "") -> None:
    rows = load_rows(run)
    if not rows:
        print(f"no reward rows yet under {OUT}/{run}-s*")
    elif view == "plot":
        print_plot(run, rows)
    else:
        print_table(rows, view)


if __name__ == "__main__":
    main(*sys.argv[1:])
