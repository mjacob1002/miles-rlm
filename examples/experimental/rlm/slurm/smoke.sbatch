#!/bin/bash
#SBATCH -J rlm-smoke
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
# A few small steps with one evaluation and two saves, to check a setup before a long run.
#   sbatch smoke.sbatch                                   colocated on 4 GPUs
#   sbatch --export=ALL,LAUNCH_ARGS="--fully-async --rollout-num-gpus 2 --sglang-mem-fraction-static 0.85" smoke.sbatch
#   STEPS / RESUME: number of steps (default 4) and extra launcher flags, e.g. --lora-adapter-path to test a resume
set -uo pipefail
source "${REPO:-$HOME/miles}/examples/experimental/rlm/slurm/env.sh"

run_in_container "
  python $LAUNCHER prepare $DIRS; echo PREPARE_EXIT=\$?
  python $LAUNCHER train $DIRS --run-id smoke-$SLURM_JOB_ID --rollout-batch-size 4 --num-rollout ${STEPS:-4} \
    --eval-interval 3 --save-interval 2 ${LAUNCH_ARGS:-} ${RESUME:-}; echo TRAIN_EXIT=\$?"
