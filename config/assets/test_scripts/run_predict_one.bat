@echo off
echo === DeepTaxon: Windows predict_one ===
 
REM 1. Create venv if missing
IF NOT EXIST ai_env (
  echo [1/4] Creating virtual environment (ai_env)
  python -m venv ai_env
)
 
REM 2. Activate venv
echo [2/4] Activating environment
call ai_env\Scripts\activate
 
REM 3. Install dependencies
echo [3/4] Installing dependencies
pip install --upgrade pip
pip install tensorflow joblib scikit-learn numpy pandas biopython
 
REM 4. Run prediction
echo [4/4] Running predict_one
python predict_one.py --seq AGAGC
 
echo === DONE ===
pause
