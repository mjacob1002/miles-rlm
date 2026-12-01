"""RLM generate wrapper, reward function and reward log for the miles side of the example.

``generate`` is ``miles.rollout.generate_hub.agentic_tool_call.generate`` with what the episode
needs added to the sample metadata: the turn limit, and how its REPL's ``llm_query`` calls reach
the policy (the rollout router's chat endpoint, with the trained LoRA adapter when there is one).
An episode that never reported (``rlm_agent_function.run`` raised) is marked ``ABORTED``.

``reward_func`` scores the submitted answer with OOLONG's scorer. ``log_rollout`` / ``log_eval``
append one row per step to the jsonl named by ``RLM_REWARD_LOG`` and leave miles' own logging on;
``show_rewards.py`` prints that file.
"""

import argparse
import json
import os
import statistics
import time

from oolong import score

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import agentic_tool_call
from miles.rollout.generate_utils.generate_endpoint_utils import compute_routing_headers
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_rollout_enabled
from miles.utils.types import Sample

REWARD_LOG_ENV = "RLM_REWARD_LOG"
_EPISODE_COUNTS = ("iterations", "repl_calls", "sub_llm_calls", "sub_llm_errors")
_ENGINE_SPLIT = ("queue_time", "prefill_time", "decode_time", "prompt_tokens", "cached_tokens", "completion_tokens")
_EPISODE_TIMES = (  # per episode: wall seconds, then what the engines report for root turns and for llm_query calls
    *("root_time", "sub_llm_time", "code_time"),
    *(f"{caller}_{key}" for caller in ("root", "sub") for key in _ENGINE_SPLIT),
)
_EPISODE_METRICS = ("score", "has_final_answer", *_EPISODE_COUNTS, *_EPISODE_TIMES)


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args = input.args
    sub_llm_request_fields = {"max_tokens": args.rlm_sub_max_tokens}
    if lora_rollout_enabled(args):
        # sub-calls bypass the session server, which is what selects the adapter for traced turns
        sub_llm_request_fields["lora_path"] = LORA_ADAPTER_NAME
    input.sample.metadata["rlm_config"] = {
        "max_iterations": args.rlm_max_iterations,
        "max_sub_llm_calls": args.rlm_max_sub_calls,
        "sub_llm_chat_url": f"http://{args.sglang_router_ip}:{args.sglang_router_port}/v1/chat/completions",
        "sub_llm_request_fields": sub_llm_request_fields,
        # the episode's own key: its sub-calls land on the engine serving its root turns
        "sub_llm_headers": compute_routing_headers(args, input.sample),
    }
    output = await agentic_tool_call.generate(input)
    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for sample in samples:
        if "rlm" not in sample.metadata:
            sample.status = Sample.Status.ABORTED
    return output


def _add_arguments(parser: argparse.ArgumentParser):
    agentic_tool_call.generate.add_arguments(parser)
    parser.add_argument("--rlm-max-iterations", type=int, default=20, help="Root turns per RLM episode.")
    parser.add_argument("--rlm-max-sub-calls", type=int, default=500, help="llm_query calls per RLM episode.")
    parser.add_argument("--rlm-sub-max-tokens", type=int, default=4096, help="Token limit of one llm_query reply.")


generate.add_arguments = _add_arguments


async def reward_func(args, sample: Sample, **kwargs) -> dict:
    episode = sample.metadata.get("rlm")
    if episode is None:  # aborted before reporting; the aborted filter drops its group
        return dict.fromkeys(_EPISODE_METRICS, 0.0)
    task = sample.metadata["task"]
    final_answer = episode["final_answer"]
    return {
        "score": score(answer=task["answer"], answer_type=task["answer_type"], output=final_answer or ""),
        "has_final_answer": float(final_answer is not None),
        **{name: float(episode[name]) for name in (*_EPISODE_COUNTS, *_EPISODE_TIMES)},
    }


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    _append_reward_row("train", rollout_id, samples, rollout_time=rollout_time)
    return False  # keep miles' default logging


def log_eval(rollout_id, args, data, extra_metrics) -> bool:
    for name, dataset in data.items():
        _append_reward_row(f"eval/{name}", rollout_id, dataset["samples"])
    return False


def _append_reward_row(split: str, rollout_id: int, samples: list[Sample], **extra) -> None:
    rewards = [sample.reward for sample in samples if isinstance(sample.reward, dict)]
    row = {"split": split, "step": rollout_id, "time": time.time(), "num_samples": len(rewards), **extra}
    if rewards:
        row |= {key: statistics.fmean(reward[key] for reward in rewards) for key in _EPISODE_METRICS}
        row["score_std"] = statistics.pstdev(reward["score"] for reward in rewards)
    with open(os.environ[REWARD_LOG_ENV], "a") as f:
        f.write(json.dumps(row) + "\n")
