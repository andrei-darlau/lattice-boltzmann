#!/usr/bin/env bash
# Run inside a single-node Slurm allocation. Use an MPI launcher on that node.
set -euo pipefail

build_dir=${1:-build/mpi}
output=${2:-build/mpi-results}
read -r -a launcher <<< "${MPI_LAUNCHER:-mpiexec -launcher fork}"
read -r -a solvers <<< "${SOLVERS:-cuda kokkos}"
read -r -a gpu_counts <<< "${GPU_COUNTS:-1 2 4 8}"
read -r nx ny nz <<< "${GRID:-288 288 576}"
steps=${STEPS:-100}
trials=${TRIALS:-3}
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
printf 'Grid %sx%sx%s, %s steps, %s trials per GPU count\n' "$nx" "$ny" "$nz" "$steps" "$trials"
mkdir -p "$output"
printf 'solver,gpus,trial,solver_seconds\n' >"$output/trials.csv"

for solver in "${solvers[@]}"; do
  executable=${solver//-/_}
  for gpus in "${gpu_counts[@]}"; do
    for ((trial=1; trial<=trials; ++trial)); do
      label="$solver-$gpus-$trial"
      printf 'mpi-%s, %s GPUs, run %s/%s\n' "$solver" "$gpus" "$trial" "$trials"
      "${launcher[@]}" -n "$gpus" "$build_dir/$solver/lbm_mpi_$executable" \
        --nx "$nx" --ny "$ny" --nz "$nz" --steps "$steps" --every 0 \
        --out "$output/$label" >"$output/$label.log" 2>&1 || {
          cat "$output/$label.log"
          exit 1
        }
      seconds=$(awk '/^Time stepping: / { print $3 }' "$output/$label.log")
      test -n "$seconds"
      printf 'mpi-%s,%s,%s,%s\n' "$solver" "$gpus" "$trial" "$seconds" >>"$output/trials.csv"
    done
  done
done

python3 - "$output" <<'PY'
import csv
from pathlib import Path
import sys

output = Path(sys.argv[1])
best = {}
with (output / "trials.csv").open() as file:
    for row in csv.DictReader(file):
        key = row["solver"], int(row["gpus"])
        seconds = float(row["solver_seconds"])
        best[key] = min(best.get(key, seconds), seconds)

with (output / "summary.csv").open("w") as file:
    writer = csv.writer(file)
    writer.writerow(("solver", "gpus", "best_seconds", "speedup_vs_1_gpu", "efficiency_pct"))
    for (solver, gpus), seconds in sorted(best.items()):
        baseline = best.get((solver, 1))
        speedup = baseline / seconds if baseline is not None else None
        writer.writerow((solver, gpus, f"{seconds:.6f}",
                         f"{speedup:.3f}" if speedup is not None else "",
                         f"{100 * speedup / gpus:.1f}" if speedup is not None else ""))
PY
cat "$output/summary.csv"
