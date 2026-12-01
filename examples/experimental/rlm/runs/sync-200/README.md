# sync-200: 200 colocated steps on 4 B200s

The reward log and configuration of the 200-step run summarised in the [example README](../../README.md).
Adapters are not in the repository.

## Files

- `rewards.jsonl`: one row per rollout step (`split: train`) and per evaluation (`split: eval/oolong`), the nine
  stage logs joined by [`slurm/rewards.py`](../../slurm/rewards.py)'s `load_rows`. `step` is the step of the whole
  run and `stage` the stage that produced the row; the other fields are the means over the step's episodes that
  `rlm_generate.py` logs.
- `train_command.txt`: the `train.py` command the launcher built for stage 1, one flag per line, with the scratch
  directory written as `$WORK`. Later stages differ only in `--num-rollout`, the run id in the paths, and the resume
  flags below.

## Configuration

Launched per stage as

```
python examples/experimental/rlm/run_qwen3_30b_a3b_instruct_rlm.py train --hf-checkpoint <snapshot> \
  --model-dir $WORK/models --data-dir $WORK/datasets --output-dir $WORK/rlm-out \
  --run-id rlm50c-s<stage> --num-rollout <steps> --eval-interval 10 --save-interval 1
```

with, from stage 2 on, `--lora-adapter-path <newest adapter of the earlier stages>` and
`--extra-args '--start-rollout-id 0 --override-opt_param-scheduler'`. Everything else is the launcher's default;
`train_command.txt` is the resolved result. The values that define the experiment:

| | |
|---|---|
| Model | Qwen3-30B-A3B-Instruct-2507, HF snapshot `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` |
| Adapter | LoRA rank 32, alpha 64, on `q_proj,k_proj,v_proj,o_proj` |
| Algorithm | GRPO, Adam, constant lr 5e-5, weight decay 0.1, clip 0.2 / 0.28, no entropy bonus |
| Step | 16 questions x 4 attempts = 64 episodes, one optimizer step |
| Episode | up to 20 root turns of 4,096 tokens, 500 `llm_query` calls, sample cut at 16,384 tokens, temperature 1.0 |
| Train data | OOLONG `spam`, 32,768 to 65,536 tokens, numeric answers excluded: 70 questions |
| Evaluation | OOLONG `trec_coarse` at 131,072 tokens, 25 questions, one attempt each |
| Layout | 4 GPUs colocated: 4 SGLang engines, and a tensor-parallel-2 trainer on the same GPUs |
| Image | `docker.io/radixark/miles:latest` as pulled in November 2026 (digest not recorded) |

The code was this example before its commit history was squashed. It differs from the merged recipe in two ways:
it has no stop on runaway refused `llm_query` calls (no episode of this run was refused a call in the stage 9 log),
and the per-episode time fields were added during the run, as listed under "Reading the log".

## Stages

The cluster caps jobs at two hours, so the run is nine jobs, each a new miles run resuming from the last saved
adapter with a fresh optimizer. Elapsed time includes checkpoint loading and engine start-up.

| Stage | Steps | Slurm job | Start (PST) | Elapsed | Note |
|---|---|---|---|---|---|
| 1 | 0-18 | 21329 | 2026-11-12 13:12 | 2:15 | hit the time limit |
| 2 | 19-41 | 21330 | 2026-11-12 16:33 | 2:15 | hit the time limit; logged step 42 without saving it |
| 3 | 42-49 | 21434 | 2026-11-12 20:41 | 0:34 | |
| 4 | 50-74 | 23925 | 2026-11-18 15:59 | 1:47 | first stage with the engine time fields |
| 5 | 75-99 | 23941 | 2026-11-18 18:54 | 1:22 | |
| 6 | 100-124 | 24027 | 2026-11-18 22:18 | 1:46 | |
| 7 | 125-149 | 24056 | 2026-11-19 03:54 | 2:15 | hit the time limit after its last step |
| 8 | 150-174 | 24113 | 2026-11-19 13:58 | 2:06 | |
| 9 | 175-199 | 24273 | 2026-11-19 16:53 | 1:16 | |

## Reading the log

- Step 42 has two train rows: stage 2 ran it but was killed before saving, and stage 3 ran it again from the step-41
  adapter. The stage 3 row is the one the run continued from.
- Evaluations run at step 0 of every stage as well as every 10 steps, so they are unevenly spaced (31 in all).
- The time fields were added during the run: stage 1 has only `rollout_time`, stages 2 and 3 add the wall split
  (`root_time`, `sub_llm_time`, `code_time`), and the engines' `root_*` / `sub_*` fields start at stage 4. Treat a
  missing field as not measured.
- Mean train score per ten steps: 0.62 (steps 0-9), 0.75 (90-99), 0.87 (140-149), 0.88 (190-199). Mean
  `llm_query` calls per episode fell from 120 to 0.8 over the same span. The evaluation score did not move: 0.40
  averaged over the first ten evaluations and over the last ten.
