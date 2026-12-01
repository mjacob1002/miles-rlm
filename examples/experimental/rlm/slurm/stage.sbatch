#!/bin/bash
#SBATCH -J rlm-stage
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
# One stage of a run longer than the job time limit: sbatch --export=ALL,RUN=<name>,... stage.sbatch <stage-number>
# A stage resumes from the newest adapter of the earlier stages and runs up to STAGE_STEPS of the steps still owed.
# Each stage is its own miles run, <RUN>-s<stage>, whose steps start at 0; its `offset` file holds the steps done
# before it, which `rewards.py` adds back.
#
#   RUN, TOTAL_STEPS, STAGE_STEPS   run name, steps of the whole run, steps per stage (defaults: rlm, 50, 25)
#   EVAL_INTERVAL                   evaluate every N steps of a stage (default 10)
#   LAUNCH_ARGS                     extra launcher flags for every stage, e.g. the fully async ones
#   CHAIN=1                         queue the next stage behind this one, until nothing is owed, MAX_STAGE (20) is
#                                   reached, or a stage kept no step. Two stages are then queued at a time.
#   SBATCH_ARGS                     extra sbatch flags for chained stages, e.g. "-p <partition>"
#   GPUS, TIME                      what chained stages request; repeat the --gres and --time this stage was
#                                   submitted with, and keep GPUS x TIME x 2 within the GPU-hour budget
#
# 200 steps colocated on 4 GPUs:
#   sbatch --export=ALL,RUN=rlm200,TOTAL_STEPS=200,CHAIN=1 stage.sbatch 1
# 200 steps fully async on 6 GPUs, 4 generating and 2 training:
#   export RUN=rlmasync TOTAL_STEPS=200 CHAIN=1 GPUS=6 TIME=01:35:00 EVAL_INTERVAL=20
#   export LAUNCH_ARGS="--fully-async --num-gpus-per-node 6 --rollout-num-gpus 4 --sglang-mem-fraction-static 0.85"
#   sbatch --gres=gpu:6 --time=01:35:00 --export=ALL stage.sbatch 1
set -uo pipefail
source "${REPO:-$HOME/miles}/examples/experimental/rlm/slurm/env.sh"

STAGE=$1
RUN=${RUN:-rlm}
TOTAL_STEPS=${TOTAL_STEPS:-50}
STAGE_STEPS=${STAGE_STEPS:-25}

# steps kept so far: per earlier stage, its newest saved adapter (iter_N holds N+1 steps)
DONE=0
ADAPTER=
for ((k = 1; k < STAGE; k++)); do
  LAST=$(ls -d $OUT/rlm/$RUN-s$k/checkpoints/iter_*/adapter 2>/dev/null | sort | tail -1)
  [ -z "$LAST" ] && continue
  ITER=$(basename "$(dirname "$LAST")")
  DONE=$((DONE + 10#${ITER#iter_} + 1))
  ADAPTER=$LAST
done
STEPS=$((TOTAL_STEPS - DONE))
[ $STEPS -gt $STAGE_STEPS ] && STEPS=$STAGE_STEPS
echo "STAGE=$STAGE DONE=$DONE STEPS=$STEPS ADAPTER=$ADAPTER"
[ $STEPS -le 0 ] && { echo "nothing left to run"; exit 0; }
[ $STAGE -gt 1 ] && [ -z "$ADAPTER" ] && { echo "no adapter from an earlier stage"; exit 1; }

PREV_KEPT=$(ls -d $OUT/rlm/$RUN-s$((STAGE - 1))/checkpoints/iter_*/adapter 2>/dev/null | head -1)
if [ "${CHAIN:-0}" = 1 ] && [ $STAGE -lt ${MAX_STAGE:-20} ] && { [ $STAGE -eq 1 ] || [ -n "$PREV_KEPT" ]; }; then
  sbatch ${SBATCH_ARGS:-} --gres=gpu:${GPUS:-4} --time=${TIME:-02:00:00} --dependency=afterany:$SLURM_JOB_ID \
    --export=ALL \
    $SLURM_DIR/stage.sbatch $((STAGE + 1)) 2>&1 | tail -1
fi

RESUME=
# weights only: the stage is a new run with its own step count and schedule
[ -n "$ADAPTER" ] &&
  RESUME="--lora-adapter-path $ADAPTER --extra-args '--start-rollout-id 0 --override-opt_param-scheduler'"

mkdir -p $OUT/rlm/$RUN-s$STAGE && echo $DONE > $OUT/rlm/$RUN-s$STAGE/offset

run_in_container "
  python $LAUNCHER prepare $DIRS; echo PREPARE_EXIT=\$?
  python $LAUNCHER train $DIRS --run-id $RUN-s$STAGE --num-rollout $STEPS --eval-interval ${EVAL_INTERVAL:-10} \
    --save-interval 1 ${LAUNCH_ARGS:-} $RESUME; echo TRAIN_EXIT=\$?"
