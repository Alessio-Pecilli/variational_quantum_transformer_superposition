#!/bin/bash
# After F1: matched degree with the rule of the plan, then F1b / F1c if their rules trigger; the final job waits for them.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge; module load openmpi/4.1.6--gcc--12.2.0 python/3.11.7
source ./hpc_env.sh
export OMP_NUM_THREADS=4 PYTHONUTF8=1 JAX_ENABLE_X64=True JAX_PLATFORMS=cpu
source final/chain.sh
"$VENV_PY" final/final_report.py --res final_results --out final_results/csv_control --skip-bounds
"$VENV_PY" final/control_f1.py --csv final_results/csv_control --res final_results
for b in F1b F1c; do
  f=final_results/cells_$b.txt
  if [ -f $f ]; then j=$(sub_cells $f 32G); echo "$b=$j" | tee -a final_results/job_ids.txt; fi
done
redepend
