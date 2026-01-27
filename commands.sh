#!/usr/bin/env bash
set -Eeuo pipefail

# ---- paths ----
CONFIG="/data/metu/Repository/deeptaxon/config/config.json"
LOG_DIR="/data/metu/Data/deeptaxon/logs"
CONDA_SH="/home/metu/miniconda3/etc/profile.d/conda.sh"
if [[ -f "$CONDA_SH" ]]; then
 source "$CONDA_SH"
else
 echo "ERROR: $CONDA_SH not found; cannot initialize conda." >&2
 exit 1
fi

mkdir -p "$LOG_DIR"

# ---- helper to run a command with logging ----
run() {
 local log="$1"; shift
 echo "[$(date '+%F %T')] $*" | tee -a "$log"
 PYTHONUNBUFFERED=1 "$@" >>"$log" 2>&1
 local status=$?
 if [[ $status -ne 0 ]]; then
  echo "[$(date '+%F %T')] FAILED: $* (exit $status)" | tee -a "$log"
  exit $status
 else
  echo "[$(date '+%F %T')] DONE: $*" | tee -a "$log"
 fi
}

# ---- 1) load.py (qiime env) ----
#conda activate qiime2-amplicon-2024.5
#run "$LOG_DIR/load.log"    python -u load.py --config "$CONFIG"

# ---- 2) preprocess.py (ai_env) ----
conda activate ai_env
#run "$LOG_DIR/preprocess.log" python -u preprocess.py --config "$CONFIG"

# ---- 3) train.py (ai_env) ----
run "$LOG_DIR/train.log"    python -u train.py --config "$CONFIG"

# ---- 4) predict.py (ai_env) ----
run "$LOG_DIR/predict.log"   python -u predict.py --config "$CONFIG"

# ---- 5) stats.py (ai_env) ----
run "$LOG_DIR/stats.log"    python -u stat.py --config "$CONFIG"

# ---- 6) amr.py (ai_env) ----
run "$LOG_DIR/amr.log"    python -u amr.py --config "$CONFIG"

# ---- 7) amr_stat.py (ai_env) ----
run "$LOG_DIR/amr_stat.log"    python -u amr_stat.py --config "$CONFIG"

# ---- 8) collect_results.py (ai_env) ----
run "$LOG_DIR/collect_results.log" python -u collect_results.py --config "$CONFIG"

# ---- 9) model_vs_baseline.py (ai_env) ----
#run "$LOG_DIR/model_vs_baseline.log" python -u model_vs_baseline.py --config "$CONFIG"

#echo "[$(date '+%F %T')] Pipeline complete."

#nohup bash commands.sh > /data/metu/Data/deeptaxon/logs/command_master.log 2>&1 & disown
