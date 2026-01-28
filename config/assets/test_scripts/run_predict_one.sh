#!/bin/bash
set -e
 
echo "=== DeepTaxon: Linux/macOS predict_one ==="

# Move to repo root (relative to this script)
SCRIPT_DIR="$(cd "$(dirname "$BASH_SOURCE[0]")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"
 
# 1. Create venv if missing
if [ ! -d "ai_env" ]; then
  echo "[1/4] Creating virtual environment (ai_env)"
  python3 -m venv ai_env
fi
 
# 2. Activate venv
echo "[2/4] Activating environment"
source ai_env/bin/activate
 
# 3. Install dependencies
echo "[3/4] Installing dependencies"
pip install --upgrade pip
pip install tensorflow joblib scikit-learn numpy pandas biopython
 
# 4. Run prediction
echo "[4/4] Running predict_one"
python predict_one.py --seq AGAGC
python predict_one.py --fasta config/assets/test_data/ZymoBIOMICS.STD.refseq.v3/ssrRNAs/Bacillus_subtilis_16S_170923.fasta
 
echo "=== DONE ==="
