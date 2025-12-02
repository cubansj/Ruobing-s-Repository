@echo off
REM ============================================
REM HFZBMI classification with Autoformer (.bat)
REM 修改 ROOT 为你的项目根目录（包含 data\ 子目录）
REM 目录结构要求：
REM   %ROOT%\data\individual_attributes.csv
REM   %ROOT%\data\PA_synthetic\SYNTH_*.csv
REM ============================================

setlocal enabledelayedexpansion

REM ---- basic parameter & path ----
set "ROOT=C:\Users\17819\Desktop\lab\Model_Time_Series_Lab"
set "PYTHON=python"

%PYTHON% -u run.py ^
  --task_name classification ^
  --is_training 1 ^
  --model_id classification_HFZBMI_Autoformer ^
  --model Autoformer ^
  --data CSVHFZBMI ^
  --root_path "%ROOT%" ^
  --seq_len 256 ^
  --batch_size 32 ^
  --learning_rate 1e-4 ^
  --train_epochs 100 ^
  --patience 5 ^
  --d_model 128 --n_heads 8 --e_layers 4 --d_ff 512 ^
  --dropout 0.1 ^
  --num_workers 0 ^
  --embed timeF

if %errorlevel% neq 0 (
  echo.
  echo [ERROR] Training failed. Please check the console logs above.
  exit /b %errorlevel%
)

echo.
echo [OK] Training finished.
endlocal
