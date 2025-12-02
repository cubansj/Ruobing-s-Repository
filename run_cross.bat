@echo off
REM Run BMI regression with Crossformer on panel_with_BMI.csv

python run.py --task_name long_term_forecast --is_training 1 ^
  --model_id BMIreg_Crossformer_M ^
  --model Crossformer ^
  --data custom ^
  --root_path "C:\Users\17819\Desktop\Time-Series-Library" ^
  --data_path panel_with_BMI.csv ^
  --features M ^
  --target BMI ^
  --freq h ^
  --seq_len 96 ^
  --label_len 24 ^
  --pred_len 24 ^
  --enc_in 9 ^
  --dec_in 9 ^
  --c_out 9 ^
  --seg_len 8 ^
  --d_model 256 ^
  --n_heads 4 ^
  --e_layers 2 ^
  --d_layers 1 ^
  --d_ff 1024 ^
  --batch_size 8 ^
  --train_epochs 20 ^
  --patience 3 ^
  --learning_rate 1e-4 ^
  --embed timeF ^
  --use_amp ^
  --inverse ^
  --num_workers 0

pause
