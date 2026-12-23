#!/bin/bash
# Final campaign: F3 evaluation at fixed parameters, CSV files and the figures of make_figs_final.py.
# Inputs not produced here (copied by hand into final_results/inputs/): make_figs_final.py (unchanged),
# fig2_quantum.csv, A2_d_sweep.csv (round 2), A2_d_sweep_kappa_completo.csv, F6_quantum_baselines.csv.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge; module load openmpi/4.1.6--gcc--12.2.0 python/3.11.7
source ./hpc_env.sh; export VENV_PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 JAX_ENABLE_X64=True JAX_PLATFORMS=cpu
R=final_results; I=$R/inputs; C=$R/csv
echo "commit $(git rev-parse HEAD)"
for d in 8 16 32; do for T in 32 64 128; do echo "$d $T"; done; done |
  xargs -P "${SLURM_CPUS_PER_TASK:-4}" -L 1 bash -c '"$VENV_PY" final/f3_eval.py --d $0 --T-train $1 > final_results/F3eval_log_d$0_T$1.txt 2>&1'
"$VENV_PY" final/f3_eval.py --merge --csv $C
"$VENV_PY" final/final_report.py --res $R --out $C || echo "final_report FAILED"
cp $I/fig2_quantum.csv $I/F6_quantum_baselines.csv $C/
# A2_d_sweep.csv: two versions (round-2 kappa and full kappa), figures in two folders; the choice is Matteo's
mkdir -p $R/csv_kappa_completo
cp $C/*.csv $R/csv_kappa_completo/
cp $I/A2_d_sweep.csv $C/A2_d_sweep.csv
cp $I/A2_d_sweep_kappa_completo.csv $R/csv_kappa_completo/A2_d_sweep.csv
"$VENV_PY" $I/make_figs_final.py $C $R/figures > $R/figures_log.txt 2>&1 || echo "make_figs FAILED"
"$VENV_PY" $I/make_figs_final.py $R/csv_kappa_completo $R/figures_kappa_completo > $R/figures_kappa_completo_log.txt 2>&1 || echo "make_figs (kappa completo) FAILED"
grep -h "NOTE\|WARNING\|k_m" $R/figures_log.txt
"$VENV_PY" final/make_readme.py --res $R --final || echo "make_readme FAILED"
tar czf $R/QSA_final_runs.tar.gz -C $R README.md csv csv_kappa_completo figures figures_kappa_completo figures_log.txt figures_kappa_completo_log.txt control_F1.json job_ids.txt cells_F1.txt cells_F2.txt cells_F3.txt cells_F5.txt $(cd $R; ls cells_F1b.txt cells_F1c.txt cells_F1d.txt 2>/dev/null)
echo REPORT-DONE
