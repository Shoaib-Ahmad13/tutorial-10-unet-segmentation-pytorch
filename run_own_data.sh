#!/usr/bin/env bash
# Same as run_own_data.bat, for Git Bash / Linux / macOS.
set -e
cd "$(dirname "$0")"
DATA=data/my_dataset
python -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
python 02_task_train_own_data.py --data-dir $DATA --epochs 60
python 03_task_change_layers.py --data-dir $DATA --epochs 40
python 04_task_learning_rates.py --data-dir $DATA --epochs 40 --lrs 0.1 0.01 0.001 0.0001 0.00001
python tools/collect_own_results.py --name my_dataset
echo "DONE. Send own_data_results.zip"
