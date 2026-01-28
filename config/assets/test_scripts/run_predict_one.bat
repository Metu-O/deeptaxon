@echo off
setlocal
 
echo === DeepTaxon predict_one (Windows) ===
 
REM Go to script directory
cd /d "%~dp0"
 
REM Go to repo root
cd ..\..\..
 
echo Repo root:
cd
 
REM Create env if missing
if not exist ai_env (
    python -m venv ai_env
)
 
REM Activate env
call ai_env\Scripts\activate
 
REM Install deps (safe to re-run)
pip install --upgrade pip
pip install tensorflow joblib scikit-learn numpy pandas biopython
 
REM Run demo
python predict_one.py --seq AGAGC
python predict_one.py --fasta config/assets/test_data/ZymoBIOMICS.STD.refseq.v3/ssrRNAs/Bacillus_subtilis_16S_170923.fasta
 
echo.
echo === Done ===
pause