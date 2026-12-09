#!/bin/bash
# Round 2: one array task = one cell. Row of $CELLS_FILE: "<cell folder under results/round2> <round2.py args>".
# Rows whose args start with "INFER" run infer_long.py on that (already trained) cell instead.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD)"
LINE="$(grep -v '^#' "$CELLS_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")"
read -r CELL ARGS <<< "$LINE"
module purge; module load openmpi/4.1.6--gcc--12.2.0 python/3.11.7
source ./hpc_env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
export JAX_ENABLE_X64=True JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false MALLOC_ARENA_MAX=2
echo "cell=$CELL args=$ARGS"
if [[ "$ARGS" == INFER* ]]; then
  exec "$VENV_PY" infer_long.py --cell "results/round2/$CELL" ${ARGS#INFER}
fi
exec "$VENV_PY" round2.py $ARGS --out "results/round2/$CELL"
