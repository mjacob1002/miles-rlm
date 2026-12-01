#!/bin/bash
#SBATCH -J rlm-prepare
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
# Convert the checkpoint and write the OOLONG prompt data: sbatch prepare.sbatch
set -uo pipefail
source "${REPO:-$HOME/miles}/examples/experimental/rlm/slurm/env.sh"

run_in_container "python $LAUNCHER prepare $DIRS; echo PREPARE_EXIT=\$?"
