#!/usr/bin/env bash
# LKH labels for the synthetic test suites: STSP/SCVRP and ATSP/ACVRP.
# Writes tours_<PROBLEM>_lkh.npy / lengths_<PROBLEM>_lkh.npy next to the instances.
# CVRP runs repair the saved labels after solving.
# usage: [PROBLEM=all|TSP|CVRP] [VEHICLES=...] bash scripts/lkh_solver_test.sh [all|svrp|avrp]
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
SUITE="${1:-all}"
PROBLEM="${PROBLEM:-all}"
DATASET_ROOT="${DATASET_ROOT:-./dataset_generated}"
LKH_FILE="${LKH_FILE:-./data_factory/LKH-3.0.13/LKH}"
MAX_THREADS="${MAX_THREADS:-16}"
MAX_TRIALS="${MAX_TRIALS:-10000}"
RUNS="${RUNS:-1}"
SEED="${SEED:-1234}"
SCALE="${SCALE:-1e6}"
TIME_FACTOR="${TIME_FACTOR:-1}"

case "$SUITE" in
  all|svrp|avrp) ;;
  *) echo 'Suite: all, svrp, avrp' >&2; exit 1 ;;
esac
case "$PROBLEM" in
  all|TSP|CVRP) ;;
  *) echo 'PROBLEM: all, TSP, CVRP' >&2; exit 1 ;;
esac

run_lkh() {
  local problem="$1" label="$2" data_dir="$3" size="$4" candidates="$5"
  shift 5
  local geometry=edges
  if [[ "${1:-}" == --symmetric ]]; then geometry=nodes; fi
  local -a options=("$@")
  if [[ "$problem" == CVRP ]]; then
    options+=(--special)
    if [[ -n "${VEHICLES:-}" ]]; then options+=(--vehicles "$VEHICLES"); fi
  fi
  echo "=== $label $DISTRIBUTION n=$size"
  "$PYTHON" -u ./data_factory/lkh_solver.py \
    --problem "$problem" \
    --vrp_size "$size" \
    --max_threads "$MAX_THREADS" \
    --max_candidates "$candidates" \
    --data_dir "$data_dir" \
    --output_dir "./data_factory/output/LKH_${problem}_${size}" \
    --lkh_file "$LKH_FILE" \
    --max_trials "$MAX_TRIALS" \
    --time_factor "$TIME_FACTOR" \
    --runs "$RUNS" \
    --seed "$SEED" \
    --scale "$SCALE" \
    --save_solution \
    "${options[@]}"
  if [[ "$problem" == CVRP ]]; then
    "$PYTHON" -u ./data_factory/repair_cvrp_tours.py \
      --tours "$data_dir/tours_CVRP_lkh.npy" \
      --lengths "$data_dir/lengths_CVRP_lkh.npy" \
      --demands "$data_dir/demands.npy" \
      "--$geometry" "$data_dir/$geometry.npy"
  fi
}

if [[ "$SUITE" == all || "$SUITE" == svrp ]]; then
  SVRP_DISTRIBUTIONS=(uniform clustered implosion explosion)
  SVRP_SIZES=(100 1000 5000 10000)
  if [[ -n "${VRP_SIZE:-}" ]]; then SVRP_SIZES=("$VRP_SIZE"); fi
  for size in "${SVRP_SIZES[@]}"; do
    for DISTRIBUTION in "${SVRP_DISTRIBUTIONS[@]}"; do
      DATA_DIR="$DATASET_ROOT/SVRP_test/$DISTRIBUTION/$size"
      if [[ ! -d "$DATA_DIR" ]]; then
        echo "Skip $DATA_DIR: not found" >&2
        continue
      fi
      if [[ "$PROBLEM" != CVRP ]]; then
        run_lkh TSP STSP "$DATA_DIR" "$size" "${MAX_CANDIDATES:-5}" --symmetric
      fi
      if [[ "$PROBLEM" != TSP ]]; then
        run_lkh CVRP SCVRP "$DATA_DIR" "$size" "${MAX_CANDIDATES:-5}" --symmetric
      fi
    done
  done
fi

if [[ "$SUITE" == all || "$SUITE" == avrp ]]; then
  AVRP_DISTRIBUTIONS=(tmat)
  AVRP_SIZES=(50 100 500 1000)
  if [[ -n "${VRP_SIZE:-}" ]]; then AVRP_SIZES=("$VRP_SIZE"); fi
  for size in "${AVRP_SIZES[@]}"; do
    for DISTRIBUTION in "${AVRP_DISTRIBUTIONS[@]}"; do
      DATA_DIR="$DATASET_ROOT/AVRP_test/$DISTRIBUTION/$size"
      if [[ ! -d "$DATA_DIR" ]]; then
        echo "Skip $DATA_DIR: not found" >&2
        continue
      fi
      if [[ "$PROBLEM" != CVRP ]]; then
        run_lkh TSP ATSP "$DATA_DIR" "$size" "${MAX_CANDIDATES:-6}"
      fi
      if [[ "$PROBLEM" != TSP ]]; then
        run_lkh CVRP ACVRP "$DATA_DIR" "$size" "${MAX_CANDIDATES:-6}"
      fi
    done
  done
fi
