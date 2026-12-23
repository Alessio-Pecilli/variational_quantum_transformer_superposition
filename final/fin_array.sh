#!/bin/bash
# Final campaign: one array task = one cell. Row of $CELLS_FILE: "<cell folder under final_results> <final_cell.py args>".
# A cell resumes from its cell.json (finished seeds are kept). After a time-out the task resubmits itself, at most twice.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) relaunch ${RELAUNCH:-0}"
LINE="$(grep -v '^#' "$CELLS_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")"
read -r CELL ARGS <<< "$LINE"
module purge; module load openmpi/4.1.6--gcc--12.2.0 python/3.11.7
source ./hpc_env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
export JAX_ENABLE_X64=True JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false MALLOC_ARENA_MAX=2
echo "cell=$CELL args=$ARGS"
timeout 23h30m "$VENV_PY" final/final_cell.py $ARGS --out "final_results/$CELL"
rc=$?
if [ $rc -eq 124 ] && [ "${RELAUNCH:-0}" -lt 2 ]; then
  source final/chain.sh
  j=$(sub_cells "$CELLS_FILE" "${CELL_MEM:-16G}" $((RELAUNCH + 1)) "$SLURM_ARRAY_TASK_ID")
  echo "time-out: resubmitted as $j"; redepend
fi
exit $rc
