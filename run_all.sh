#!/usr/bin/env bash
#
# Reproduces the experiments, tables and figures of the paper
#
#   A Model-agnostic Counterfactual-Based Global Feature Importance Measure for
#   EEG-Based Explainable AI Models
#
#   ./run_all.sh                  everything, on the datasets found in data/
#   ./run_all.sh -d SYNTH_COI     only the synthetic dataset
#   ./run_all.sh -s               skip the memory measurements
#   ./run_all.sh -q               quick check of the installation (see below)
#
# Steps
#   1. main experiment: repeated cross-validation, 5 folds x 5 seeds (42-46),
#      every method and classifier; folds grouped by subject on the EEG data
#   2. data randomisation run on the synthetic dataset (permuted labels)
#   3. fidelity tests on the synthetic dataset: expected importance, ROAR,
#      data randomisation check
#   4. concordance with SHAP, execution times, counterfactual quality,
#      agreement with SHAP for several background sizes, statistics of the search
#   5. peak memory: 5-fold cross-validation with seed 42, one process per
#      method and fold, and its growth with the size of the training set
#   6. tables and figures of the paper, collected in results/paper/
#
# Completed classifiers are skipped when the script is run again, and an
# interrupted classifier resumes from its last completed fold.
#
# -q runs the whole pipeline with 1 seed, 2 folds and small budgets for SHAP,
# SAGE and DiCE, in results_quick/. It only checks that everything works: its
# numbers are not those of the paper.

set -uo pipefail
# the whole script is read before it starts, so it can be edited while it runs
{
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1
PYTHON="${PYTHON:-python3}"
export PYTHONWARNINGS=ignore

DATASETS="SYNTH_COI BCI_2 BCI_SOFTPRO"
MODELS="DecisionTree MLP RandomForest SVC"
QUICK=0
SKIP_MEMORY=0

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }
while getopts "d:m:qsh" opt; do
    case $opt in
        d) DATASETS="$OPTARG" ;;
        m) MODELS="$OPTARG" ;;
        q) QUICK=1 ;;
        s) SKIP_MEMORY=1 ;;
        h|*) usage ;;
    esac
done

if [[ $QUICK -eq 1 ]]; then
    RES="$ROOT/results_quick"
    RUN_OPTS=(--seeds 42 --folds 2 --shap-bg 10 20 --shap-explain 10 --dice-instances 2 --dice-timeout 20)
    MEM_OPTS=(--folds 2 --shap-bg 10 --shap-explain 10 --sage-perm 4 --dice-query 2 --dice-timeout 20)
    ROAR_OPTS=(--roar-random 2)
    SWEEP_A="500 1000"; SWEEP_B="500 1000"; SWEEP_S="250 500"
else
    RES="$ROOT/results"
    RUN_OPTS=()
    MEM_OPTS=()
    ROAR_OPTS=()
    SWEEP_A="2000 4000 8000"; SWEEP_B="2000 4000 8000 13000"; SWEEP_S=""
fi
mkdir -p "$RES/logs"
FAILS=0
LOG="$RES/logs/run_all.log"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run() {  # run <log file> <command...>: output to the log, status to the console
    local lf="$1"; shift
    if "$@" >> "$lf" 2>&1; then return 0; fi
    FAILS=$((FAILS + 1))
    say "   FAILED (see $lf)"; tail -n 5 "$lf" | sed 's/^/     /'; return 1
}

# ---------------------------------------------------------------- checks
$PYTHON - <<'PY' || exit 1
import sys
missing = []
for mod, pkg in [("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"),
                 ("scipy", "scipy"), ("openpyxl", "openpyxl"), ("matplotlib", "matplotlib"),
                 ("gower", "gower"), ("shap", "shap"), ("sage", "sage-importance"),
                 ("dice_ml", "dice-ml")]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    sys.exit("missing packages: " + " ".join(missing) + "  (pip install -r requirements.txt)")
PY

declare -A FILE=([SYNTH_COI]=data/synthetic.csv [BCI_2]=data/BCI_2.csv [BCI_SOFTPRO]=data/BCI_SOFTPRO.csv)
declare -A CONFIG=([SYNTH_COI]=default [BCI_2]=tuned [BCI_SOFTPRO]=tuned)
AVAILABLE=""
for D in $DATASETS; do
    if [[ -z "${FILE[$D]:-}" ]]; then echo "unknown dataset $D"; exit 1; fi
    if [[ -f "${FILE[$D]}" ]]; then AVAILABLE="$AVAILABLE $D"
    else say "$D: ${FILE[$D]} not found, skipped (see data/README.md)"; fi
done
[[ -z "$AVAILABLE" ]] && { say "no dataset available"; exit 1; }

say "results in $RES | datasets:$AVAILABLE | classifiers: $MODELS"
T0=$(date +%s)

# ---------------------------------------------------------------- 1. main experiment
for D in $AVAILABLE; do
    C=${CONFIG[$D]}
    for M in $MODELS; do
        say "main experiment | $D | $M"
        run "$RES/logs/main_${D}_${M}.log" $PYTHON scripts/run_experiment.py \
            --dataset "$D" --config "$C" --models "$M" --dice \
            --out-dir "$RES/${C}_${D}" "${RUN_OPTS[@]}"
    done
done

# ---------------------------------------------------------------- 2-3. synthetic: randomisation and fidelity
if [[ " $AVAILABLE " == *" SYNTH_COI "* ]]; then
    S="$RES/default_SYNTH_COI"
    for M in $MODELS; do
        say "data randomisation run | SYNTH_COI | $M"
        run "$RES/logs/randomised_SYNTH_COI_${M}.log" $PYTHON scripts/run_experiment.py \
            --dataset SYNTH_COI --config default --models "$M" --dice \
            --randomise labels --no-cf-validity \
            --out-dir "${S}_rand-labels" "${RUN_OPTS[@]}"
        FI="$S/$M/fi_default_SYNTH_COI_$M.xlsx"
        FR="${S}_rand-labels/$M/fi_default_SYNTH_COI_$M.xlsx"
        if [[ -f "$FI" ]]; then
            say "ROAR | SYNTH_COI | $M"
            run "$RES/logs/roar_SYNTH_COI_${M}.log" $PYTHON scripts/removal_curves.py \
                --roar-only --xlsx "$FI" "${ROAR_OPTS[@]}"
            if [[ -f "$FR" ]]; then
                say "data randomisation check | SYNTH_COI | $M"
                run "$RES/logs/randomisation_SYNTH_COI_${M}.log" $PYTHON scripts/randomisation_check.py \
                    --orig "$FI" --rand "$FR" --out-dir "$S/$M/randomisation"
            fi
        fi
    done
    say "fidelity report | SYNTH_COI"
    run "$RES/logs/fidelity_SYNTH_COI.log" $PYTHON scripts/fidelity_report.py "$S" --out "$S/fidelity"
fi

# ---------------------------------------------------------------- 4. summaries
FI_ALL=()
for D in $AVAILABLE; do
    C=${CONFIG[$D]}
    say "summary | $D"
    run "$RES/logs/summary_${D}.log" $PYTHON scripts/summarise_experiment.py "$RES/${C}_${D}" \
        --out "$RES/${C}_${D}/summary_${C}_${D}.xlsx"
    for M in $MODELS; do
        FI="$RES/${C}_${D}/$M/fi_${C}_${D}_$M.xlsx"
        [[ -f "$FI" ]] || continue
        FI_ALL+=("$FI")
        say "statistics of the search | $D | $M"
        run "$RES/logs/search_${D}_${M}.log" $PYTHON scripts/comsi_search_stats.py --xlsx "$FI" \
            --out-dir "$(dirname "$FI")/search"
    done
done
if [[ ${#FI_ALL[@]} -gt 0 ]]; then
    say "agreement with SHAP for several background sizes"
    run "$RES/logs/shap_background.log" $PYTHON scripts/shap_background_agreement.py \
        --files "${FI_ALL[@]}" --out "$RES/shap_background_agreement.xlsx"
fi

# ---------------------------------------------------------------- 5. memory
if [[ $SKIP_MEMORY -eq 0 ]]; then
    for D in $AVAILABLE; do
        C=${CONFIG[$D]}
        OUT="$RES/memory/${C}_${D}"; mkdir -p "$OUT"
        for M in $MODELS; do
            F="$OUT/memory_${C}_${D}_${M}.xlsx"
            [[ -f "$F" ]] && { say "memory | $D | $M already done"; continue; }
            say "memory | $D | $M"
            run "$RES/logs/memory_${D}_${M}.log" $PYTHON scripts/measure_memory.py \
                --dataset "$D" --config "$C" --model "$M" --out "$F" "${MEM_OPTS[@]}"
        done
        case $D in BCI_2) SW="$SWEEP_A" ;; BCI_SOFTPRO) SW="$SWEEP_B" ;; *) SW="$SWEEP_S" ;; esac
        if [[ -n "$SW" && " $MODELS " == *" MLP "* ]]; then
            F="$OUT/memory_sweepN_${C}_${D}_MLP.xlsx"
            if [[ ! -f "$F" ]]; then
                say "memory vs training-set size | $D | MLP | N = $SW"
                run "$RES/logs/memory_sweepN_${D}_MLP.log" $PYTHON scripts/measure_memory.py \
                    --dataset "$D" --config "$C" --model MLP --sweep-n $SW --out "$F" "${MEM_OPTS[@]}"
            fi
        fi
    done
    if ls "$RES"/memory/*/memory_sweepN_*.xlsx >/dev/null 2>&1; then
        say "figure of memory vs training-set size"
        run "$RES/logs/memory_plot.log" $PYTHON scripts/plot_memory_sweep.py \
            --root "$RES/memory" --out "$RES/memory" --log-x --models MLP
    fi
fi

# ---------------------------------------------------------------- 6. tables and figures
say "tables and figures of the paper"
run "$RES/logs/paper_outputs.log" $PYTHON scripts/make_paper_outputs.py --results "$RES" --out "$RES/paper"

T1=$(date +%s)
say "done in $(( (T1-T0)/3600 ))h $(( ((T1-T0)%3600)/60 ))m | $FAILS failed steps | tables and figures in $RES/paper"
[[ $FAILS -eq 0 ]]; exit $?
}
