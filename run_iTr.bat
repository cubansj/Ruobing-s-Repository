@echo off
REM ============================================
REM HFZBMI classification with iTransformer (.bat)
REM 修改 ROOT 为你的项目根目录（包含 data\ 子目录）
REM 目录结构要求：
REM   %ROOT%\data\individual_attributes.csv
REM   %ROOT%\data\PA_synthetic\SYNTH_*.csv
REM ============================================

setlocal enabledelayedexpansion

REM ---- 基本路径&参数 ----
set "ROOT=C:\Users\17819\Desktop\lab\Model_Time_Series_Lab"   
set "PYTHON=python"                  

set "MODEL=iTransformer"
set "SEQ_LEN=128"
set "BATCH_SIZE=32"
set "EPOCHS=200"
set "LR=1e-5"                    
set "PATIENCE=20"                

REM ---- 正则化参数 ----
set "DROPOUT=0.2"

REM ---- 模型架构参数 ----
set "D_MODEL=128"
set "D_FF=128"
set "N_HEADS=4"
set "E_LAYERS=3"

echo [INFO] Starting training with improved parameters...
echo [INFO] Model: %MODEL%
echo [INFO] Learning Rate: %LR%
echo [INFO] Patience: %PATIENCE%
echo [INFO] Regularization: dropout=%DROPOUT%

REM ---- 启动训练（Exp_Classification 分支）----
%PYTHON% -u run.py ^
  --task_name classification ^
  --is_training 1 ^
  --model_id HFZBMI_iT_improved ^
  --model %MODEL% ^
  --data CSVHFZBMI ^
  --root_path "%ROOT%" ^
  --seq_len %SEQ_LEN% ^
  --batch_size %BATCH_SIZE% ^
  --learning_rate %LR% ^
  --train_epochs %EPOCHS% ^
  --patience %PATIENCE% ^
  --num_workers 0 ^
  --dropout %DROPOUT% ^
  --d_model %D_MODEL% ^
  --d_ff %D_FF% ^
  --n_heads %N_HEADS% ^
  --e_layers %E_LAYERS% ^
  --embed timeF

if %errorlevel% neq 0 (
  echo.
  echo [ERROR] Training failed. Please check the console logs above.
  exit /b %errorlevel%
)

echo.

