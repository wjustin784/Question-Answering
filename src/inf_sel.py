#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from tqdm.auto import tqdm
import argparse
import json
from itertools import chain
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForMultipleChoice,
    DataCollatorForMultipleChoice,
    default_data_collator,
)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_test", default=None, help="raw test.json (optional alternative to --test_file)")
    ap.add_argument("--context",  default=None, help="context.json list[str] (required with --raw_test)")
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--tokenizer_name", default=None)
    ap.add_argument("--test_output", required=True, help="middle json with contexts, e.g., selector_out.json")
    ap.add_argument("--max_seq_length", type=int, default=256)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=64)
    ap.add_argument("--pad_to_max_length", action="store_true")
    ap.add_argument("--selector_topk", type=int, default=1)
    ap.add_argument("--use_slow_tokenizer", action="store_true")
    ap.add_argument("--trust_remote_code", action="store_true")
    return ap.parse_args()

def _read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()

    if args.raw_test and args.context:
        raw = _read_json(args.raw_test)      # list[{"id","question","paragraphs":[4 idx]}]
        contexts = _read_json(args.context)  # list[str]
        # build SWAG-like test rows: id, sent1, sent2, ending0..3 (no label)
        from datasets import Dataset, DatasetDict
        def build_selector_split(raw_split, ctxs):
            rows = []
            for ex in raw_split:
                qid = ex["id"]; q = ex["question"]; para_ids = ex["paragraphs"]
                assert len(para_ids) == 4
                rows.append({
                    "id": qid,
                    "sent1": "",
                    "sent2": q,
                    "ending0": ctxs[para_ids[0]],
                    "ending1": ctxs[para_ids[1]],
                    "ending2": ctxs[para_ids[2]],
                    "ending3": ctxs[para_ids[3]],
                })
            return rows
        ds_test = Dataset.from_list(build_selector_split(raw, contexts))
        raw_datasets = DatasetDict({"test": ds_test})


    config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name or args.model_name_or_path,
        use_fast=not args.use_slow_tokenizer,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForMultipleChoice.from_pretrained(
        args.model_name_or_path,
        config=config,
        trust_remote_code=args.trust_remote_code,
    )

    # optional resize
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    padding = "max_length" if args.pad_to_max_length else False

    def preprocess_function(examples):
        # SWAG 風格：sent1 重複 4 次；sent2 與 ending 拼接成第二序列
        s1 = [[s] * 4 for s in examples.get("sent1", [""] * len(examples["id"]))]
        s2 = examples["sent2"]
        endings = [
            [examples["ending0"][i], examples["ending1"][i], examples["ending2"][i], examples["ending3"][i]]
            for i in range(len(s2))
        ]

        first_sentences = list(chain(*s1))
        second_sentences = list(chain(*[[f"{s2[i]} {end}" for end in endings[i]] for i in range(len(s2))]))

        tokenized = tokenizer(
            first_sentences,
            second_sentences,
            max_length=args.max_seq_length,
            padding=padding,
            truncation=True,
        )
        # un-flatten to [N, 4, seq_len]
        tokenized_inputs = {k: [v[j:j+4] for j in range(0, len(v), 4)] for k, v in tokenized.items()}
        tokenized_inputs["labels"] = [0]*len(examples["id"])  # fake labels for DataCollatorForMultipleChoice
        return tokenized_inputs

    processed = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_datasets["test"].column_names,
        desc="Tokenizing selector test set",
    )

    # Data collator
    data_collator = DataCollatorForMultipleChoice(tokenizer, pad_to_multiple_of=None)
    test_dataset = processed["test"]
    test_loader = DataLoader(test_dataset, batch_size=args.per_device_eval_batch_size, collate_fn=data_collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    all_logits = []
    model.to(device).eval()
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Selector inference", total=len(test_loader)):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits  # [B, 4]
            all_logits.append(logits.cpu())
    all_logits = torch.cat(all_logits, dim=0)  # [N, 4]

    # 產生輸出：對照回 raw_datasets["test"] 的原始結構以取出 ending 文字
# 產生輸出：對照回 raw_datasets["test"]
    out = []
    test_raw = raw_datasets["test"]
    topk = max(1, args.selector_topk)
    for i in tqdm(range(len(test_raw)), desc="Packing selector outputs"):
        ex = test_raw[i]
        endings = [ex["ending0"], ex["ending1"], ex["ending2"], ex["ending3"]]
        logits = all_logits[i]
        ranks = torch.argsort(logits, descending=True).tolist()[:topk]
        contexts = [endings[r] for r in ranks]
        out.append({
            "id": ex["id"],
            "question": ex["sent2"],
            "contexts": contexts,
            "selected_option_idx": ranks,
        })
    out_path = Path(args.test_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[Selector] Saved {len(out)} items to {out_path}")

if __name__ == "__main__":
    main()