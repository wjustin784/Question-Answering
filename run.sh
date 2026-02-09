#!/bin/bash
set -e

CONTEXT=$1
TEST=$2
PRED=$3

python3 src/inf_sel.py \
  --model_name_or_path selector_model \
  --raw_test "$TEST" \
  --context "$CONTEXT" \
  --test_output selector_out.json \
  --max_seq_length 512 \
  --per_device_eval_batch_size 16 \
  --selector_topk 3

python3 src/inf_qa.py \
  --model_name_or_path qa_model \
  --test_file selector_out.json \
  --raw_test "$TEST" \
  --context "$CONTEXT" \
  --test_output "$PRED" \
  --max_seq_length 384 \
  --doc_stride 128
