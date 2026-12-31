@echo off
REM Runs every own-data experiment of Tutorial 10, then packs the results into own_data_results.zip.
REM Use it from the project folder with the virtual environment active:   run_own_data.bat
setlocal
set DATA=data/my_dataset
python -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
if errorlevel 1 goto :fail

echo.
echo ===== 1/3  U-Net on your data (Tasks 1 + 2) =====
python 02_task_train_own_data.py --data-dir %DATA% --epochs 60
if errorlevel 1 goto :fail

echo.
echo ===== 2/3  Changing the layers (Task 2) =====
python 03_task_change_layers.py --data-dir %DATA% --epochs 40
if errorlevel 1 goto :fail

echo.
echo ===== 3/3  Learning rates (Task 3) =====
python 04_task_learning_rates.py --data-dir %DATA% --epochs 40 --lrs 0.1 0.01 0.001 0.0001 0.00001
if errorlevel 1 goto :fail

python tools/collect_own_results.py --name my_dataset
echo.
echo DONE. Send own_data_results.zip (in this folder).
exit /b 0

:fail
echo.
echo *** A step failed - copy the error message above and send it. ***
exit /b 1
