#!/bin/bash
# Card #73: all training, evaluation and the report. One simulator at a time (8 GB RAM); its three seeds side by
# side, 2 workers each (each env's reset blocks only its own run, and the original code's resets are slow).
#
#   tools/ppo_compare_run_all.sh OUT_DIR COMMIT PAPER_CSV
#
# Run from a checkout of this fork at COMMIT that nobody edits while it runs (each training run loads the code
# anew). Safe to start again: finished runs and evaluations are kept; a run folder without model.zip is renamed to
# *.interrupted-<time> and trained again from step 0. OUT_DIR gets status.txt, one log per run, DONE or FAILED.
# Order: original code first, then the MuJoCo port (planner's note on card #73). After each simulator's first
# policy update its start states are checked (seedcheck_first_<sim>.txt).
# For a short trial only: CARD73_TIMESTEPS=14400 CARD73_EPISODES=2 (noted in status.txt).
set -u -o pipefail
[ $# -eq 3 ] || { echo "usage: $0 OUT_DIR COMMIT PAPER_CSV"; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$1"
OUT=$(realpath "$1"); PAPER=$(realpath "$3")
# resolved once: "HEAD" must not move with the checkout while the runs go on
COMMIT=$(git -C "$ROOT" rev-parse --verify "$2^{commit}") || exit 2
# one driver per output folder; the training processes inherit the lock, so it also holds if only the driver died
exec 9> "$OUT/lock"
flock -n 9 || { echo "another ppo_compare_run_all.sh (or its training) is still running on $OUT"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$OUT"
rm -f DONE FAILED

say() { echo "$(date '+%F %T') $*" | tee -a status.txt; }
check_code() {
    [ "$(git -C "$ROOT" rev-parse HEAD)" = "$COMMIT" ] &&
    [ -z "$(git -C "$ROOT" status --porcelain)" ] || { say "FAILED: $ROOT is not a clean checkout of $COMMIT"; touch FAILED; exit 1; }
}
python_of() { if [ "$1" = mujoco ]; then echo "$HOME/venvs/assistive-mj/bin/python"; else echo "$HOME/venvs/agym-upstream-sb3/bin/python"; fi; }
SEEDS="0 1 2"
failed=0

check_code
say "start: commit $(git -C "$ROOT" rev-parse HEAD), upstream $(git -C "$HOME/src/assistive-gym-upstream" rev-parse HEAD), host $(hostname)"
[ -z "${CARD73_TIMESTEPS:-}${CARD73_EPISODES:-}" ] || say "TRIAL RUN: CARD73_TIMESTEPS=${CARD73_TIMESTEPS:-} CARD73_EPISODES=${CARD73_EPISODES:-}"
for sim in upstream mujoco; do
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    "$PY" -m pip freeze > "pip_freeze_$sim.txt" 2>/dev/null
    [ -f "physics_$sim.json" ] || "$PY" "$ROOT/tools/ppo_compare_run.py" physics --config "$CFG" --out "physics_$sim.json" > "physics_$sim.log" 2>&1 ||
        { say "FAILED: physics dump $sim"; touch FAILED; exit 1; }
done

# train (unless already done) and evaluate one seed; failures are written to status.txt and make it return 1
one_seed() {
    local sim=$1 seed=$2 run=$1-s$2 PY CFG policy csv
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    if [ ! -f "$run/model.zip" ]; then
        [ -d "$run" ] && mv "$run" "$run.interrupted-$(date +%s)"
        say "train $run (load: $(cut -d' ' -f1-3 /proc/loadavg))"
        "$PY" "$ROOT/tools/ppo_compare_run.py" train --config "$CFG" --seed $seed --out "$run" ${CARD73_TIMESTEPS:+--timesteps $CARD73_TIMESTEPS} > "$run.log" 2>&1 ||
            { say "FAILED: train $run, see $run.log"; return 1; }
        say "trained $run (load: $(cut -d' ' -f1-3 /proc/loadavg))"
    fi
    for policy in deterministic sampled; do
        csv=eval_${sim}_s${seed}_$policy.csv
        [ -f "$csv" ] && continue
        "$PY" "$ROOT/tools/ppo_compare_run.py" eval --config "$CFG" --model "$run/model.zip" --policy $policy --out "$csv" ${CARD73_EPISODES:+--episodes $CARD73_EPISODES} >> "eval_${sim}_s$seed.log" 2>&1 ||
            { say "FAILED: $csv"; return 1; }
    done
}

# once every seed has finished its first policy update: do all workers' episodes so far start differently?
first_rollout_check() {
    local sim=$1 seed ready pid
    [ -f "seedcheck_first_$sim.txt" ] && return 0
    while :; do
        ready=1
        for seed in $SEEDS; do [ "$(cat "$sim-s$seed/progress.csv" 2>/dev/null | wc -l)" -ge 2 ] || ready=0; done
        [ $ready = 1 ] && break
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || return 0; done  # one ended early: the final check covers it
        sleep 30
    done
    "$(python_of mujoco)" "$ROOT/tools/ppo_compare_seedcheck.py" $sim-s0 $sim-s1 $sim-s2 --out "seedcheck_first_$sim.txt" > "seedcheck_first_$sim.log" 2>&1
}

for sim in upstream mujoco; do
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    check_code
    pids=()
    for seed in $SEEDS; do one_seed $sim $seed & pids+=($!); done
    first_rollout_check $sim || { say "FAILED: start states after the first update, see seedcheck_first_$sim.txt"; failed=1; }
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [ -f "eval_${sim}_random.csv" ] || "$PY" "$ROOT/tools/ppo_compare_run.py" eval --config "$CFG" --policy random --out "eval_${sim}_random.csv" ${CARD73_EPISODES:+--episodes $CARD73_EPISODES} >> "eval_${sim}_random.log" 2>&1 ||
        { say "FAILED: eval_${sim}_random.csv"; failed=1; }
done

# start states: from the runs' own records
runs=(); evals=()
for sim in upstream mujoco; do
    [ $sim = mujoco ] && env_id=assistive_mujoco/ScratchItchJaco-v0 || env_id=Upstream/ScratchItchJaco-v1
    for seed in $SEEDS; do [ -f "$sim-s$seed/model.zip" ] && runs+=("$sim-s$seed"); done
    for f in eval_${sim}_*.csv; do [ -f "$f" ] && evals+=("$f=$env_id"); done
done
PY=$(python_of mujoco)
rm -f seedcheck.txt
"$PY" "$ROOT/tools/ppo_compare_seedcheck.py" "${runs[@]}" --eval "${evals[@]}" --out seedcheck.txt > seedcheck.log 2>&1 || { say "FAILED: seed check"; failed=1; }
rm -rf report
"$PY" "$ROOT/tools/ppo_compare_report.py" --runs . --paper-csv "$PAPER" --out report > report.log 2>&1 || { say "FAILED: report"; failed=1; }

if [ $failed = 0 ]; then say "DONE"; touch DONE; else say "finished with failures"; touch FAILED; fi
