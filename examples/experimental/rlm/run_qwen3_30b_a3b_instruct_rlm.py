"""Qwen3-30B-A3B-Instruct-2507 GRPO LoRA training as a Recursive Language Model (RLM) on OOLONG, on 4 GPUs.

A small-scale port of the RLM authors' prime-rl recipe (`training/configs/rlm-qwen3-30b-example.toml` in
https://github.com/alexzhang13/rlm) to miles. Each episode is one depth-1 RLM rollout driven by
`rlm_agent_function.run`: the policy answers an aggregate question about a 32k-65k token context it can only reach
through a local Python REPL, where it may call itself on chunks with `llm_query`. Training is on OOLONG-synth `spam`,
evaluation on `trec_coarse` at 131k tokens. Only the root turns are trained; the context and the sub-calls never
enter the training sequence.

LoRA goes through miles' native path, which on this model adapts the attention projections only (every layer's MLP is
a routed-MoE block); the RLM recipe also targets the MLP projections. Rank, alpha, learning rate, the per-turn token
limit and the turn limit are the recipe's. The batch is 16 questions x 4 attempts (the recipe: 32 x 2).

Requires: `prepare`, which installs the `rlm` and `rlm-train` packages at `_RLM_COMMIT` without their dependencies,
downloads and converts the checkpoint, and writes the OOLONG prompt data.

Args:
    --model-dir / --data-dir / --output-dir   where the checkpoint, the prompt data, and the adapters plus the
                                              reward log live
    --hf-checkpoint                           an HF checkpoint already on disk, e.g. a shared-cache snapshot;
                                              the converted checkpoint still goes under --model-dir
    --num-gpus-per-node                       GPUs used, colocated: one engine per GPU, trainer at TP2
    --num-rollout                             training steps
    --rollout-batch-size / --n-samples-per-prompt   questions per step and attempts per question
    --max-iterations                          root turns per episode
    --max-sub-calls                           llm_query calls per episode; further calls return an error
    --eval-interval                           evaluate every N steps (and before step 0); 0 disables
    --save-interval                           save the adapter every N steps; 0 saves none
    --lora-adapter-path                       start from a saved adapter, e.g. to continue a run
    --fully-async / --rollout-num-gpus        engines on that many GPUs generate continuously while the others
                                              train (TP2); groups staler than --max-weight-staleness are dropped
    --extra-args                              appended verbatim to the train.py argv

wandb engages when `WANDB_API_KEY` is set. Rewards are also appended per step to
`<output-dir>/rlm/<run-id>/rewards.jsonl`; print them with `show_rewards.py`.

Usage:
    python run_qwen3_30b_a3b_instruct_rlm.py prepare
    python run_qwen3_30b_a3b_instruct_rlm.py train
    python run_qwen3_30b_a3b_instruct_rlm.py train --num-rollout 2 --rollout-batch-size 2 --eval-interval 0 \
        --save-interval 0
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

SCRIPT_DIR = Path(__file__).resolve().parent

_RLM_REPO = "https://github.com/alexzhang13/rlm"
_RLM_COMMIT = "c4cfe00266c890bdf83ca293ee2c1f67e1d3bffd"
# the attention projections: all the native LoRA path adapts on a model whose MLPs are all routed-MoE blocks
_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj"

app = typer.Typer()


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    model_name: str = "Qwen3-30B-A3B-Instruct-2507"
    megatron_model_type: str = "qwen3-30B-A3B-Instruct-2507"
    model_dir: str = "/root/models"
    # the HF checkpoint; <model-dir>/<model-name> when unset, which `prepare` then downloads
    hf_checkpoint: str | None = None
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    num_gpus_per_node: int = 4

    # rollout
    num_rollout: int = 50
    rollout_batch_size: int = 16
    n_samples_per_prompt: int = 4
    max_tokens_per_turn: int = 4096
    max_iterations: int = 20
    max_sub_calls: int = 500
    sub_max_tokens: int = 4096
    # a whole episode's root turns; an episode that reaches it ends there
    max_seq_len: int = 16384
    # one REPL-output message (20k characters) and one more turn past max_seq_len still fit
    sglang_context_length: int = 32768
    eval_interval: int = 10

    # LoRA and optimizer
    lr: float = 5e-5
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_adapter_path: str | None = None
    save_interval: int = 10

    # rollout engines
    sglang_mem_fraction_static: float = 0.5

    # Fully async: rollout_num_gpus of the node's GPUs only generate, the rest only train, and generation never
    # waits for a training step. Raise sglang_mem_fraction_static with it: the engines no longer share their GPUs.
    fully_async: bool = False
    rollout_num_gpus: int = 2
    # a group whose oldest sample is more weight versions behind than this is dropped
    max_weight_staleness: int = 4

    # Off-policy corrections for fully async runs, which train on older weights' samples; the default clipped loss
    # measures its ratio against the current weights and corrects nothing. Choose at most one.
    # tis: the same loss with truncated importance sampling weights against the rollout engines' log probs.
    tis: bool = False
    # Score centering (examples/infra_features/score_centering) replaces the clipped loss, using the sampler's top
    # candidates per token, with its own importance weights.
    score_centering: bool = False
    score_centering_is: Literal["none", "tis", "mis"] = "tis"
    rollout_top_logprobs_num: int = 128

    extra_args: str = ""

    def __post_init__(self):
        if self.hf_checkpoint is None:
            self.hf_checkpoint = f"{self.model_dir}/{self.model_name}"

    @property
    def torch_dist(self) -> str:
        return f"{self.model_dir}/{self.model_name}_torch_dist"

    @property
    def prompt_dir(self) -> str:
        return f"{self.data_dir}/rlm-oolong"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/rlm/{self.run_id}"

    @property
    def reward_log(self) -> str:
        return f"{self.run_dir}/rewards.jsonl"


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs):
    """Install the RLM packages, download and convert the checkpoint, and write the OOLONG prompt data."""
    U = args.create_backend()
    # --no-deps: rlm pins a newer openai than sglang, and rlm-train depends on Verifiers; neither is used here
    U.exec_command_cpu(
        f"pip install --no-deps 'git+{_RLM_REPO}@{_RLM_COMMIT}' "
        f"'git+{_RLM_REPO}@{_RLM_COMMIT}#subdirectory=training' && pip install python-dotenv rich"
    )
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    U.exec_command_cpu(
        f"test -e {args.hf_checkpoint} || hf download Qwen/{args.model_name} --local-dir {args.hf_checkpoint}"
    )
    U.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=1,
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
        extra_args="--bf16 ",
    )
    U.exec_command_cpu(f"python {SCRIPT_DIR}/oolong.py --output-dir {args.prompt_dir}")


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs):
    """Run GRPO LoRA training on OOLONG `spam`, evaluating on `trec_coarse`."""
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.run_dir}")

    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} --load {args.torch_dist} "
        "--megatron-to-hf-mode raw --no-load-optim --no-load-rng --finetune "
    )
    if args.save_interval > 0:
        ckpt_args += f"--save {args.run_dir}/checkpoints --save-interval {args.save_interval} "

    lora_args = (
        f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} --lora-dropout 0.0 "
        f'--target-modules "{_TARGET_MODULES}" '
        "--no-gradient-accumulation-fusion "
    )
    if args.lora_adapter_path is not None:
        lora_args += f"--lora-adapter-path {args.lora_adapter_path} "

    rollout_args = (
        f"--prompt-data {args.prompt_dir}/train.jsonl "
        "--input-key prompt --label-key label --metadata-key metadata "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt} "
        f"--rollout-max-response-len {args.max_tokens_per_turn} "
        f"--max-seq-len {args.max_seq_len} "
        "--rollout-temperature 1.0 "
    )

    eval_args = ""
    if args.eval_interval > 0:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data oolong {args.prompt_dir}/eval.jsonl "
            "--n-samples-per-eval-prompt 1 "
            f"--eval-max-response-len {args.max_tokens_per_turn} "
            "--eval-temperature 1.0 "
        )

    agent_args = (
        "--custom-generate-function-path rlm_generate.generate "
        "--custom-agent-function-path rlm_agent_function.run "
        "--custom-rm-path rlm_generate.reward_func "
        "--reward-key score "
        "--custom-rollout-log-function-path rlm_generate.log_rollout "
        "--custom-eval-rollout-log-function-path rlm_generate.log_eval "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        f"--rlm-max-iterations {args.max_iterations} --rlm-max-sub-calls {args.max_sub_calls} "
        f"--rlm-sub-max-tokens {args.sub_max_tokens} "
        "--use-session-server --tito-model qwen3 "
    )

    assert not (args.tis and args.score_centering), "--tis and --score-centering are alternatives"
    grpo_args = "--advantage-estimator grpo --entropy-coef 0.00 "
    if args.score_centering:
        grpo_args += (
            f"--loss-type score_centering --score-centering-is {args.score_centering_is} "
            f"--rollout-top-logprobs-num {args.rollout_top_logprobs_num} --rollout-top-p 1.0 --rollout-top-k -1 "
            "--use-rollout-logprobs --disable-grpo-std-normalization --calculate-per-token-loss "
        )
    else:
        grpo_args += "--eps-clip 0.2 --eps-clip-high 0.28 " + ("--use-tis " if args.tis else "")

    optimizer_args = (
        f"--optimizer adam --lr {args.lr} --lr-decay-style constant "
        "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
    )

    # A whole episode must fit one GPU's token budget: dynamic batching never splits a sample.
    perf_args = (
        "--tensor-model-parallel-size 2 --sequence-parallel "
        "--pipeline-model-parallel-size 1 --context-parallel-size 1 "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_seq_len} "
    )

    sglang_args = (
        "--rollout-num-gpus-per-engine 1 "
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {args.sglang_context_length} "
        "--sglang-dtype bfloat16 --sglang-decode-log-interval 1000 "
        f"--sglang-max-lora-rank {args.lora_rank} --sglang-lora-backend triton "
    )

    misc_args = (
        "--attention-dropout 0.0 --hidden-dropout 0.0 "
        "--update-weight-buffer-size 536870912 "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} --colocate "
    )
    if args.fully_async:
        train_gpus = args.num_gpus_per_node - args.rollout_num_gpus
        misc_args = (
            "--attention-dropout 0.0 --hidden-dropout 0.0 "
            "--update-weight-buffer-size 536870912 "
            f"--actor-num-nodes 1 --actor-num-gpus-per-node {train_gpus} "
            f"--num-gpus-per-node {args.num_gpus_per_node} --rollout-num-gpus {args.rollout_num_gpus} "
            # retract: in_place keeps old-weight prefix KV unless the cache is namespaced, which needs session server v2
            "--fully-async --pause-generation-mode retract --update-weight-transfer-mode broadcast "
            f"--max-weight-staleness {args.max_weight_staleness} "
        )

    wandb_args = command_utils.get_default_wandb_args(__file__, run_id=args.run_id)

    train_args = (
        f"{ckpt_args} {lora_args} {rollout_args} {eval_args} {agent_args} {grpo_args} {optimizer_args} "
        f"{perf_args} {sglang_args} {misc_args} {wandb_args} {args.extra_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        train_script="train_async.py" if args.fully_async else "train.py",
        megatron_path=args.megatron_path,
        extra_env_vars={
            "PYTHONPATH": f"{args.megatron_path}:{SCRIPT_DIR}:{command_utils.repo_base_dir}",
            "RLM_REWARD_LOG": args.reward_log,
        },
    )


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
