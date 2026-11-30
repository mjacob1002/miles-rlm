# Site settings shared by the Slurm scripts in this directory: every script sources this file. Override any of
# them in the environment of `sbatch` (with --export=ALL), or edit the defaults for your cluster.
#
# The scripts were written for one machine: 8 B200s behind Slurm, jobs capped at 2 hours, a 20 GPU-hour budget per
# user counting pending jobs, and containers started with docker inside the job. Job logs land in the directory
# `sbatch` was run from.

REPO=${REPO:-$HOME/miles}                        # this repository, mounted into the container
WORK=${WORK:-/scratch/$USER}                     # converted checkpoint, prompt data and run outputs live under it
HF_CHECKPOINT=${HF_CHECKPOINT:-}                 # an HF snapshot already on disk; empty lets `prepare` download it
IMAGE=${IMAGE:-docker.io/radixark/miles:latest}

SLURM_DIR=$REPO/examples/experimental/rlm/slurm
LAUNCHER=examples/experimental/rlm/run_qwen3_30b_a3b_instruct_rlm.py
OUT=$WORK/rlm-out
DIRS="--model-dir $WORK/models --data-dir $WORK/datasets --output-dir $OUT"
[ -n "$HF_CHECKPOINT" ] && DIRS="--hf-checkpoint $HF_CHECKPOINT $DIRS"

# run_in_container <shell commands>: run them in the miles image, at the repository root.
# No --network=host: on a shared host network another user's Ray dashboard can hold port 8265, and `ray job submit`
# then reaches their cluster. The Ray memory monitor is off because other users' memory use on a shared node
# otherwise gets our workers killed.
run_in_container() {
  docker run --rm -e RAY_memory_monitor_refresh_ms=0 --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$REPO":/root/miles -v "$WORK":"$WORK" -w /root/miles "$IMAGE" bash -c "set -x; $1"
  echo CONTAINER_EXIT=$?
}
