#!/bin/bash
set -e
python3 train_sel.py \
--raw_train train.json \
--raw_valid valid.json \
--context context.json \
--model_name_or_path hfl/chinese-roberta-wwm-ext \
--max_seq_length 512 \
--per_device_train_batch_size 1 \
--per_device_eval_batch_size 6 \
--learning_rate 2e-5 \
--weight_decay 0.01 \
--num_train_epochs 4 \
--lr_scheduler_type cosine \
--gradient_accumulation_steps 4 \
--output_dir selector_model \
--with_tracking --seed 42

python3 train_qa.py \
--raw_train train.json \
--raw_valid valid.json \
--context context.json \
--model_name_or_path hfl/chinese-roberta-wwm-ext \
--max_seq_length 384 \
--doc_stride 128 \
--n_best_size 30 \
--max_answer_length 25 \
--per_device_train_batch_size 1 \
--per_device_eval_batch_size 8 \
--learning_rate 2e-5 \
--num_train_epochs 5 \
--lr_scheduler_type cosine \
--gradient_accumulation_steps 4 \
--plot_curves --log_interval_steps 5000 \
--output_dir qa_model \
--with_tracking --seed 42
