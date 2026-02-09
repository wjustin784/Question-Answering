#!/bin/bash
set -e
python3 inf_sel.py \
--model_name_or_path selector_new \
--raw_test test.json \
--context context.json \
--test_output selector_out.json \
--max_seq_length 512 \
--per_device_eval_batch_size 16 \
--selector_topk 3

python3 inf_qa.py \
--model_name_or_path qa_new_new_new \
--test_file selector_out.json \
--raw_test test.json \
--context context.json \
--test_output submission_scratch.csv \
--max_seq_length 384 \
--doc_stride 128
