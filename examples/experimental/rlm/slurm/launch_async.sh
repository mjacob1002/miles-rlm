#!/bin/bash
# Queue a 200-step fully async run on 6 GPUs (4 generating, 2 training) with an off-policy correction:
#   launch_async.sh sc    score centering with TIS weights and 128 top log-probs per token   -> run rlmasync-sc
#   launch_async.sh tis   the clipped policy loss with truncated importance sampling         -> run rlmasync-tis
# It submits stage 1 of a chain of 25-step stages (see stage.sbatch). On the cluster these were written for, two
# queued 1:35 stages are 19 of a user's 20 GPU-hours, so one chain at a time; set TIME, STAGE_STEPS, TOTAL_STEPS or
# SBATCH_ARGS (e.g. "-p <partition>") in the environment for another cluster.
set -euo pipefail
source "${REPO:-$HOME/miles}/examples/experimental/rlm/slurm/env.sh"

case "${1:-}" in
  sc) CORRECTION="--score-centering --score-centering-is tis --rollout-top-logprobs-num 128" ;;
  tis) CORRECTION="--tis" ;;
  *) echo "usage: $0 sc|tis" >&2; exit 1 ;;
esac
export RUN=${RUN:-rlmasync-$1} TOTAL_STEPS=${TOTAL_STEPS:-200} STAGE_STEPS=${STAGE_STEPS:-25}
export EVAL_INTERVAL=${EVAL_INTERVAL:-20} CHAIN=1 GPUS=6 TIME=${TIME:-01:35:00}
ASYNC="--fully-async --num-gpus-per-node 6 --rollout-num-gpus 4 --sglang-mem-fraction-static 0.85"
export LAUNCH_ARGS="$ASYNC $CORRECTION"
sbatch ${SBATCH_ARGS:-} --gres=gpu:$GPUS --time=$TIME --export=ALL "$SLURM_DIR/stage.sbatch" 1
