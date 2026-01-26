source /home/metu/miniconda3/etc/profile.d/conda.sh
conda activate ai_env
#python -u load.py --config /data/metu/Repository/deeptaxon/config/config.json
#python -u preprocess.py --config /data/metu/Repository/deeptaxon/config/config.json
#python -u train.py --config /data/metu/Repository/deeptaxon/config/config.json
python -u model_vs_baseline.py --config /data/metu/Repository/deeptaxon/config/config.json
