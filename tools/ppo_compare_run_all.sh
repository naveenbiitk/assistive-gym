#!/bin/bash
# Card #73: all training, evaluation and the report. One simulator at a time (8 GB RAM); its three seeds side by
# side, 2 workers each (each env's reset blocks only its own run, and the original code's resets are slow).
#
#   tools/ppo_compare_run_all.sh OUT_DIR COMMIT PAPER_CSV
#
# Run from a checkout of this fork at COMMIT that nobody edits while it runs (each training run loads the code
# anew). Safe to start again: finished runs and evaluations are kept (model.zip and the evaluation files are written
# whole or not at all; an evaluation file counts only if it holds every held-out seed, see eval_done). A run folder
# without model.zip was interrupted:
# it is kept as <run>.part<k> (with its log) and the run continues in a new <run> folder from the newest usable
# checkpoint of any of its parts (policy, optimiser, normalisation statistics, schedule; see assistive_mujoco/train_sb3.py).
# Only when no part has a usable checkpoint is the folder renamed to *.interrupted-<time> and trained again from step 0.
# Nothing is deleted. OUT_DIR gets status.txt, one log per run, DONE or FAILED.
# Order: original code first, then the MuJoCo port (planner's note on card #73). After each simulator's first
# policy update its start states are checked (seedcheck_first_<sim>.txt; after a continuation seedcheck_resumed_<sim>_<time>.txt,
# over the new parts and the kept ones).
# For a short trial only: CARD73_TIMESTEPS=14400 CARD73_EPISODES=2 (noted in status.txt); CARD73_SIMS="upstream" runs
# one simulator only.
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
SIMS=${CARD73_SIMS:-upstream mujoco}
failed=0

check_code
say "start: commit $(git -C "$ROOT" rev-parse HEAD), upstream $(git -C "$HOME/src/assistive-gym-upstream" rev-parse HEAD), host $(hostname)"
[ -z "${CARD73_TIMESTEPS:-}${CARD73_EPISODES:-}${CARD73_SIMS:-}" ] || say "TRIAL RUN: CARD73_TIMESTEPS=${CARD73_TIMESTEPS:-} CARD73_EPISODES=${CARD73_EPISODES:-} CARD73_SIMS=${CARD73_SIMS:-}"
for sim in $SIMS; do
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    "$PY" -m pip freeze > "pip_freeze_$sim.txt" 2>/dev/null
    [ -f "physics_$sim.json" ] || "$PY" "$ROOT/tools/ppo_compare_run.py" physics --config "$CFG" --out "physics_$sim.json" > "physics_$sim.log" 2>&1 ||
        { say "FAILED: physics dump $sim"; touch FAILED; exit 1; }
done

# Foreground, before the seeds are launched: keep an interrupted run as <run>.part<k> and pick the checkpoint to continue.
# Sets RESUME_FROM[seed] (empty: train from the start) and PART[seed]; returns 1 when the run cannot be continued.
declare -A RESUME_FROM PART
prepare_run() {
    local sim=$1 seed=$2 run=$1-s$2 PY m ckpt d parts=()
    PY=$(python_of $sim)
    RESUME_FROM[$seed]=""; PART[$seed]=0
    [ -f "$run/model.zip" ] && return 0
    for d in "$run".part[0-9]*; do [ -d "$d" ] && parts+=("$d"); done
    m=${#parts[@]}
    [ -d "$run" ] || [ $m -gt 0 ] || return 0       # nothing yet: a new run
    ckpt=$("$PY" "$ROOT/tools/ppo_compare_run.py" checkpoint "${parts[@]}" "$run" 2>/dev/null)
    if [ -z "$ckpt" ]; then
        [ $m -eq 0 ] || { say "FAILED: $run has earlier parts but no usable checkpoint in any; nothing was moved"; return 1; }
        mv "$run" "$run.interrupted-$(date +%s)"; [ -f "$run.log" ] && mv "$run.log" "$run.interrupted-$(date +%s).log"
        say "no usable checkpoint for $run: it starts again from step 0"
        return 0
    fi
    if [ -d "$run" ]; then
        [[ $ckpt == "$run"/* ]] && ckpt="$run.part$m/${ckpt#"$run"/}"
        mv "$run" "$run.part$m"; [ -f "$run.log" ] && mv "$run.log" "$run.part$m.log"
        m=$((m + 1))
    fi
    RESUME_FROM[$seed]=$ckpt; PART[$seed]=$m
    say "continue $run from $ckpt as part $m (interrupted parts are kept as $run.part0 ... $run.part$((m - 1)))"
}

# Is $2 a finished evaluation? Only a complete file counts (every held-out seed, once; tools/ppo_compare_run.py check-eval):
# one that is not (an old half-written file) is kept as $2.invalid-<time> and the evaluation is done again.
eval_done() {
    local PY=$1 csv=$2 why
    [ -f "$csv" ] || return 1
    why=$("$PY" "$ROOT/tools/ppo_compare_run.py" check-eval "$csv" ${CARD73_EPISODES:+--episodes $CARD73_EPISODES} 2>&1) && return 0
    mv "$csv" "$csv.invalid-$(date +%s)"
    say "$csv is not a complete evaluation, kept as $csv.invalid-*, evaluated again: $(echo "$why" | head -n 1)"
    return 1
}

# train (unless already done) and evaluate one seed; failures are written to status.txt and make it return 1
one_seed() {
    local sim=$1 seed=$2 run=$1-s$2 PY CFG policy csv
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    if [ ! -f "$run/model.zip" ]; then
        say "train $run${RESUME_FROM[$seed]:+ (continued as part ${PART[$seed]})} (load: $(cut -d' ' -f1-3 /proc/loadavg))"
        "$PY" "$ROOT/tools/ppo_compare_run.py" train --config "$CFG" --seed $seed --out "$run" ${CARD73_TIMESTEPS:+--timesteps $CARD73_TIMESTEPS} \
            ${RESUME_FROM[$seed]:+--resume-from "${RESUME_FROM[$seed]}" --part ${PART[$seed]}} > "$run.log" 2>&1 ||
            { say "FAILED: train $run, see $run.log"; return 1; }
        say "trained $run (load: $(cut -d' ' -f1-3 /proc/loadavg))"
    fi
    for policy in deterministic sampled; do
        csv=eval_${sim}_s${seed}_$policy.csv
        eval_done "$PY" "$csv" && continue
        "$PY" "$ROOT/tools/ppo_compare_run.py" eval --config "$CFG" --model "$run/model.zip" --policy $policy --out "$csv" ${CARD73_EPISODES:+--episodes $CARD73_EPISODES} >> "eval_${sim}_s$seed.log" 2>&1 ||
            { say "FAILED: $csv"; return 1; }
    done
}

# once every launched seed has finished its first policy update (a continued run: its first update as a new part): do all
# workers' episodes so far, in the new and the kept parts, start differently? $1 simulator, $2 output file, ACTIVE seeds
first_rollout_check() {
    local sim=$1 out=$2 seed ready pid d dirs=()
    [ -f "$out" ] && return 0
    while :; do
        ready=1
        for seed in "${ACTIVE[@]}"; do [ "$(cat "$sim-s$seed/progress.csv" 2>/dev/null | wc -l)" -ge 2 ] || ready=0; done
        [ $ready = 1 ] && break
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || return 0; done  # one ended early: the final check covers it
        sleep 30
    done
    for seed in $SEEDS; do
        [ -d "$sim-s$seed" ] && dirs+=("$sim-s$seed")
        for d in "$sim-s$seed".part[0-9]*; do [ -d "$d" ] && dirs+=("$d"); done
    done
    "$(python_of mujoco)" "$ROOT/tools/ppo_compare_seedcheck.py" "${dirs[@]}" --out "$out" > "$out.log" 2>&1
}

for sim in $SIMS; do
    PY=$(python_of $sim); CFG="$ROOT/configs/card73_ppo_scratchitch_jaco_$sim.yaml"
    check_code
    pids=(); ACTIVE=(); chk=seedcheck_first_$sim.txt
    for seed in $SEEDS; do
        prepare_run $sim $seed || { failed=1; continue; }
        [ -z "${RESUME_FROM[$seed]}" ] || chk=seedcheck_resumed_${sim}_$(date +%Y%m%d-%H%M).txt
        ACTIVE+=($seed)
    done
    for seed in "${ACTIVE[@]}"; do one_seed $sim $seed & pids+=($!); done
    first_rollout_check $sim "$chk" || { say "FAILED: start states after the first update, see $chk"; failed=1; }
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    eval_done "$PY" "eval_${sim}_random.csv" || "$PY" "$ROOT/tools/ppo_compare_run.py" eval --config "$CFG" --policy random --out "eval_${sim}_random.csv" ${CARD73_EPISODES:+--episodes $CARD73_EPISODES} >> "eval_${sim}_random.log" 2>&1 ||
        { say "FAILED: eval_${sim}_random.csv"; failed=1; }
done

# start states: from the runs' own records
runs=(); evals=()
for sim in $SIMS; do
    [ $sim = mujoco ] && env_id=assistive_mujoco/ScratchItchJaco-v0 || env_id=Upstream/ScratchItchJaco-v1
    for seed in $SEEDS; do
        [ -f "$sim-s$seed/model.zip" ] || continue
        runs+=("$sim-s$seed")
        for d in "$sim-s$seed".part[0-9]*; do [ -d "$d" ] && runs+=("$d"); done   # interrupted parts: their starts count too
    done
    for f in eval_${sim}_*.csv; do [ -f "$f" ] && evals+=("$f=$env_id"); done
done
PY=$(python_of mujoco)
rm -f seedcheck.txt
"$PY" "$ROOT/tools/ppo_compare_seedcheck.py" "${runs[@]}" --eval "${evals[@]}" --out seedcheck.txt > seedcheck.log 2>&1 || { say "FAILED: seed check"; failed=1; }
rm -rf report
"$PY" "$ROOT/tools/ppo_compare_report.py" --runs . --paper-csv "$PAPER" --out report > report.log 2>&1 || { say "FAILED: report"; failed=1; }

if [ $failed = 0 ]; then say "DONE"; touch DONE; else say "finished with failures"; touch FAILED; fi
