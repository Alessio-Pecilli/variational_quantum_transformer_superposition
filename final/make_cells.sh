#!/bin/bash
# Writes the cell lists of the final campaign (numerics_final_runs.pdf) into final_results/.
set -eu
R=final_results; mkdir -p $R
{ echo "# F1: beta = sqrt(d)/4, T = 32, L = 4; d = 64 stops at 5 seeds if the cell is projected above 6 h"
  for d in 8 16 32 64; do for k in 0 1 2 3 4 5 7; do
    x=""; [ $d = 64 ] && x="--reduce-hours 6"
    echo "F1/quarter_d${d}_k$k --d $d --T 32 --k $k --beta-scale quarter $x"; done; done; } > $R/cells_F1.txt
{ echo "# F2: d = 16, T = 32, k = 1..6 (poly-QSA L = 4, k <= 5 and 7 come from F1); no kappa (losses and parameters only)"
  echo "F2/kqsa-poly_L4_k6 --model kqsa-poly --d 16 --T 32 --k 6 --layers 4 --no-kappa"
  for k in 1 2 3 4 5 6; do
    echo "F2/kqsa-poly_L43_k$k --model kqsa-poly --d 16 --T 32 --k $k --layers 0 --no-kappa"
    echo "F2/kqsa-mono_L4_k$k --model kqsa-mono --d 16 --T 32 --k $k --layers 4 --no-kappa"
    echo "F2/kqsa-mono_L43_k$k --model kqsa-mono --d 16 --T 32 --k $k --layers 0 --no-kappa"
    echo "F2/kcsa-poly_k$k --model kcsa-poly --d 16 --T 32 --k $k --no-kappa"
    echo "F2/kcsa-mono_k$k --model kcsa-mono --d 16 --T 32 --k $k --no-kappa"; done
  echo "F2/nlcsa-iso --model nlcsa-iso --d 16 --T 32 --no-kappa"
  echo "F2/nlcsa-gen --model nlcsa-gen --d 16 --T 32 --no-kappa"; } > $R/cells_F2.txt
{ echo "# F3 new cells (k = 7, beta = sqrt(d)/4); T = 32 comes from F1. T = 128 at d = 32 is dropped above 12 h"
  for d in 8 16; do echo "F3/d${d}_T128 --d $d --T 128 --k 7"; done
  for T in 8 16 64; do echo "F3/d32_T$T --d 32 --T $T --k 7"; done
  echo "F3/d32_T128 --d 32 --T 128 --k 7 --drop-hours 12"
  echo "# F3: round-2 B2 cells redone with the full kappa (training identical to B2), lowest priority"
  for d in 8 16; do for T in 2 4 8 16 64; do echo "F3/d${d}_T$T --d $d --T $T --k 7"; done; done; } > $R/cells_F3.txt
{ echo "# F5: d = 16, k = 3, T = 32, cap 15000 steps, early stopping off; parameters kept at step 4500"
  echo "F5/d16_k3_15000 --d 16 --T 32 --k 3 --steps 15000 --no-early-stop --extra-snaps 4500"; } > $R/cells_F5.txt
for f in $R/cells_F*.txt; do echo "$f $(grep -vc '^#' $f)"; done
