# Recursive Language Model (RLM) on OOLONG

Trains Qwen3-30B-A3B-Instruct-2507 to act as a [Recursive Language Model](https://github.com/alexzhang13/rlm): the
policy answers a question about a context far longer than its training sequence by writing Python in a REPL that
holds the context, where it can call itself on chunks with `llm_query`. This is a small-scale port of the RLM
authors' prime-rl recipe (`training/` in their repository) to miles: GRPO with a LoRA adapter on 4 GPUs, a local
subprocess REPL, no sandbox service.

Run twice for 50 steps on 4 B200s:

- First with every `llm_query` call rejected by the router (the calls carried no routing key, since fixed), so the
  policy trained without working sub-calls: the train score on `spam` rose from about 0.6 to about 0.8 and the
  `trec_coarse` evaluation stayed flat around 0.4.
- Then with working sub-calls: the train score went from about 0.64 to about 0.70 while the policy stopped calling
  `llm_query` in training episodes (about 145 calls per episode at the start, under 10 at the end), and the
  evaluation showed no trend (0.28 to 0.56 on 25 episodes). A step took 4 to 7 minutes; almost all of an episode's
  time is decoding, and running the REPL code itself takes well under a second.
- That run continued to 200 steps, in stages of 25 that each restart the optimizer from the last adapter: the train
  score reached about 0.87 (mean of the last 60 steps) and `llm_query` use fell to under one call per training
  episode, while the evaluation stayed flat (0.40 averaged over both the first ten and the last ten evaluations).
  The 70 `spam` training questions were each seen about 46 times, so the train gain may be memorisation. Per
  training episode, root turns took 35 s to decode and 0.9 s to prefill (93% of prompt tokens cached).

## Files

| File | Role |
|---|---|
| `rlm_agent_function.py` | One depth-1 RLM episode as a miles agent function: the root turns go through the session server, the REPL runs in RLM's own worker subprocess, and `llm_query` calls go to the rollout router untraced. |
| `rlm_generate.py` | The generate wrapper that hands the episode its settings, the reward function, and the per-step reward log. |
| `oolong.py` | Writes OOLONG-synth as miles prompt data, and scores an answer. |
| `run_qwen3_30b_a3b_instruct_rlm.py` | The launcher. |
| `show_rewards.py` | Prints the reward log. |

## Run

```bash
python examples/experimental/rlm/run_qwen3_30b_a3b_instruct_rlm.py prepare
python examples/experimental/rlm/run_qwen3_30b_a3b_instruct_rlm.py train
```

`train --fully-async --num-gpus-per-node 6 --rollout-num-gpus 4 --sglang-mem-fraction-static 0.85` runs the same
recipe [fully async](../../../docs/user-guide/fully-async.md): four GPUs only generate, the other two only train,
and generation never waits for a training step. The default clipped loss does not correct for the older weights
those samples come from: add `--tis` (truncated importance sampling) or `--score-centering`
([score centering](../../infra_features/score_centering/README.md), TIS-weighted, 128 top log-probs per token).
[`slurm/launch_async.sh`](slurm/launch_async.sh) queues either. Neither has a recorded result yet.

`prepare` installs the `rlm` and `rlm-train` packages without their dependencies, downloads and converts the
checkpoint, and writes the prompt data. The launcher's docstring lists the flags and a two-step smoke invocation.

Before the first real run, check that the `qwen3` TITO family holds for this checkpoint; see
[Verify a new model TITO](../../../docs/user-guide/agentic-rollout.md#verify-a-new-model-tito).

## Rewards over steps

Three places, all fed by the same reward function:

- `<output-dir>/rlm/<run-id>/rewards.jsonl`: one row per training step and per evaluation, with the mean score, the
  share of episodes that submitted an answer, and the mean turns and `llm_query` calls per episode (answered and
  rejected, counted apart), and the mean seconds per episode spent decoding root turns, waiting on `llm_query`, and
  running the REPL code itself.
  `python show_rewards.py <path>` prints it as a table.
- wandb, when `WANDB_API_KEY` is set: `rollout/raw_reward` per step and `eval/oolong` per evaluation.
- The training log: the `perf <step>` and `eval <step>` lines.

## Episode

Each turn the policy writes ```` ```repl ```` blocks. They run in the REPL, and their output (cut at 20,000
characters) comes back as the next user message. The episode ends when the code sets `answer["ready"] = True`, after
20 turns, when a turn is cut at its 4,096-token limit, or when the history reaches `--max-seq-len`. The reward is
OOLONG's score of the submitted answer, 0 without one.

Only the root turns are trained. The context (32k-65k tokens in training, 131k in evaluation) and the `llm_query`
calls never enter the training sequence; the calls are answered by the current policy, adapter included.

The REPL runs model-written code with plain `exec` in a subprocess, with file and import access. It is isolated from
the rollout process, not from the machine: run it inside a container.

## Differences from the RLM recipe

- LoRA covers the attention projections only: on this model miles' native LoRA path does not adapt the routed-MoE
  MLPs. The recipe's example config also targets the MLP projections; the released adapter's model card lists the
  attention projections only.
- 16 questions x 4 attempts per step, against 32 x 2; the launcher defaults to 50 steps, against 200.
- A turn cut at its token limit ends the episode; the recipe continues to the next turn.
- The engine context is 32,768 tokens (the recipe: 16,384), so one `llm_query` call can read a longer chunk.
- An episode gets 500 `llm_query` calls (`--max-sub-calls`); later calls return an error to the model, and after
  20,000 of those the episode ends without an answer. Without the limit a single episode that queried its context
  line by line, one call at a time, held a step for 15 minutes; code that retried on the error held one for 20.
- No repetition filter.
