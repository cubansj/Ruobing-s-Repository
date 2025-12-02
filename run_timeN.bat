@echo off
REM ===== activate conda environment =====
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" cs79

REM ===== =====
set CUDA_VISIBLE_DEVICES=0

REM ===== Python  =====
set "PYTHON=python"

REM ====== A. ======
set "GPU_ARGS=--use_gpu True --gpu 0"

REM ====== B.  ======
REM set "GPU_ARGS=--device cuda --devices 0"

REM ====== C. =====
REM set "GPU_ARGS=--accelerator gpu --gpus 1"

REM =============================
REM HFZBMI classification with TimesNet - OPTIMIZED (GPU)
REM =============================
%PYTHON% -u run.py ^
  --task_name classification ^
  --is_training 1 ^
  --model_id HFZBMI_TimesNet_opt ^
  --model TimesNet ^
  --data CSVHFZBMI ^
  --root_path "C:\Users\17819\Desktop\lab\Model_Time_Series_Lab" ^
  --seq_len 128 ^
  --batch_size 32 ^
  --learning_rate 1e-4 ^
  --train_epochs 150 ^
  --patience 15 ^
  --d_model 64 ^
  --n_heads 4 ^
  --e_layers 3 ^
  --d_ff 256 ^
  --top_k 5 ^
  --num_kernels 6 ^
  --dropout 0.3 ^
  --num_workers 0 ^
  --embed timeF ^
  --use_amp ^
  --augmentation_ratio 2 ^
  --itr 3 ^
  %GPU_ARGS%

pause
