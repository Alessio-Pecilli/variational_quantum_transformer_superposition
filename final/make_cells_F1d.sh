#!/bin/bash
# F1d (added 24/12/2026, not in numerics_final_runs.pdf): the cells that the rules of the plan leave open.
#  - d = 128 at both kernel scales with every degree and 10 seeds, so that k_m(128) follows from the same rule
#    (F1c had only k = 2, 3 with 5 seeds: they are extended to seeds 47-51);
#  - d = 64, beta = sqrt(d)/4, k = 1, 2, 3, 7 trained to 15000 steps (same seeds and data, early stopping off):
#    does the matched degree change when the runs are not stopped at 4500 steps?
set -eu
R=final_results; f=$R/cells_F1d.txt
{ echo "# F1d: d = 128 completed at both scales (10 seeds); d = 64 quarter, k = 1, 2, 3, 7 to 15000 steps"
  for k in 2 3; do echo "F1/quarter_d128_k$k --d 128 --T 32 --k $k --beta-scale quarter --n-seeds 10 --extend-seeds"; done
  for k in 0 1 4 5 7; do echo "F1/quarter_d128_k$k --d 128 --T 32 --k $k --beta-scale quarter"; done
  for k in 1 2 3 4 5 7; do echo "F1/half_d128_k$k --d 128 --T 32 --k $k --beta-scale half"; done
  for k in 1 2 3 7; do
    echo "F1d/quarter_d64_k${k}_15000 --d 64 --T 32 --k $k --beta-scale quarter --steps 15000 --no-early-stop --extra-snaps 4500"
  done; } > $f
echo "$f $(grep -vc '^#' $f)"
