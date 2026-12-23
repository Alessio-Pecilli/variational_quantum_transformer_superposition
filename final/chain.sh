# Sourced by the jobs of the final campaign: submission helpers (run from the repository root on Leonardo).
# Slurm mail goes to the address of the account (no --mail-user), only on failure for the cells.
SB_COMMON="--account=iscrc_manqo-gp --partition=boost_usr_prod --qos=normal --cpus-per-task=4 --time=23:59:00"
# sub_cells FILE MEM [RELAUNCH] [ARRAY]: one array task per non-comment line of FILE
sub_cells() {
  local f=$1 mem=$2 rl=${3:-0} arr=${4:-}
  local n; n=$(grep -vc '^#' "$f")
  [ -z "$arr" ] && arr="0-$((n - 1))"
  sbatch --parsable --job-name=qsa_fin --array="$arr" --mem="$mem" $SB_COMMON \
    --export=ALL,CELLS_FILE="$f",RELAUNCH="$rl",CELL_MEM="$mem" --mail-type=FAIL \
    --output=logs/qsa_fin_%A_%a.out --error=logs/qsa_fin_%A_%a.err final/fin_array.sh
}
# redepend: the final job waits (afterany) for every training or control job still in the queue
redepend() {
  local fj; fj=$(cat final_results/final_job_id 2>/dev/null) || return 0
  local ids; ids=$(squeue -u "$USER" -h -n qsa_fin,qsa_fin_control -o %F | sort -u | grep -v "^$fj$" | paste -sd: -)
  if [ -n "$ids" ]; then scontrol update JobId="$fj" Dependency="afterany:$ids"; fi
  echo "final job $fj now waits for: ${ids:-nothing}"
}
