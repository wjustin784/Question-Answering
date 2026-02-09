#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from tqdm.auto import tqdm
import argparse, csv, json
from itertools import chain
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, AutoModelForQuestionAnswering,
    AutoConfig, AutoModelForMultipleChoice, DataCollatorForMultipleChoice
)

def _read_json(p):
    with open(p, "r", encoding="utf-8") as f: return json.load(f)

def build_selector_split(raw_split, context_list):
    out = []
    for ex in raw_split:
        qid = ex["id"]; q = ex["question"]
        para_ids = ex["paragraphs"]; assert len(para_ids)==4
        endings = [context_list[i] for i in para_ids]
        out.append({"id": qid, "sent1":"", "sent2": q,
                    "ending0": endings[0], "ending1": endings[1],
                    "ending2": endings[2], "ending3": endings[3]})
    return out

@torch.no_grad()
def run_selector_on_raw(selector_model_name, tokenizer_name, test_list, topk=1,
                        max_seq_length=256, per_device_eval_batch_size=64,
                        pad_to_max_length=False, trust_remote_code=False):
    """Return dict[id] -> list[topk contexts]."""
    config = AutoConfig.from_pretrained(selector_model_name, trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(tokenizer_name or selector_model_name, use_fast=True,
                                        trust_remote_code=trust_remote_code)
    model = AutoModelForMultipleChoice.from_pretrained(selector_model_name, config=config,
                                                       trust_remote_code=trust_remote_code)
    if len(tok) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tok))

    ds = Dataset.from_list(test_list)
    padding = "max_length" if pad_to_max_length else False

    def preprocess(examples):
        # Keep identical to selector training/inference
        questions = examples["sent2"]
        endings = [
            [examples["ending0"][i], examples["ending1"][i], examples["ending2"][i], examples["ending3"][i]]
            for i in range(len(questions))
        ]

        first_sentences = [[examples.get("sent1", [""])[0]] * 4 for _ in questions]
        first_sentences = list(chain(*first_sentences))
        second_sentences = list(chain(*[[f"{questions[i]} {e}" for e in endings[i]] for i in range(len(questions))]))

        tokd = tok(
            first_sentences,
            second_sentences,
            max_length=max_seq_length,
            padding=("max_length" if pad_to_max_length else False),
            truncation=True,  # IMPORTANT
        )
        tokd = {k: [v[j:j+4] for j in range(0, len(v), 4)] for k, v in tokd.items()}
        tokd["labels"] = [0] * len(examples["id"])
        return tokd


    ds_proc = ds.map(preprocess, batched=True, remove_columns=ds.column_names)
    loader = DataLoader(ds_proc, batch_size=per_device_eval_batch_size,
                        collate_fn=DataCollatorForMultipleChoice(tok))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    all_logits = []
    for batch in tqdm(loader, desc="Selector (inner)", total=len(loader)):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        all_logits.append(logits.cpu())
    all_logits = torch.cat(all_logits, dim=0)

    id2ctxs = {}
    k = max(1, topk)
    for i in range(len(test_list)):
        ex = test_list[i]
        ends = [ex["ending0"], ex["ending1"], ex["ending2"], ex["ending3"]]
        ranks = torch.argsort(all_logits[i], descending=True).tolist()[:k]
        id2ctxs[ex["id"]] = [ends[r] for r in ranks]
    return id2ctxs

@torch.no_grad()
def best_span_for_question_context(
    qa_model, qa_tok, question: str, context: str,
    max_seq_length: int, doc_stride: int, max_answer_length: int, device: str,
) -> Tuple[str, float]:
    inputs = qa_tok(
        question, context, truncation="only_second",
        max_length=max_seq_length, stride=doc_stride,
        return_overflowing_tokens=True, return_offsets_mapping=True,
        padding="max_length", return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    token_type_ids = inputs.get("token_type_ids")
    if token_type_ids is not None: token_type_ids = token_type_ids.to(device)

    outputs = qa_model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
    start_logits = outputs.start_logits.cpu(); end_logits = outputs.end_logits.cpu()

    best_text, best_score = "", float("-inf")
    for i in range(input_ids.size(0)):
        offsets = inputs["offset_mapping"][i].tolist()
        seq_ids = inputs.sequence_ids(i)
        for j, sid in enumerate(seq_ids):
            if sid != 1: offsets[j] = None  # 只保留 context token
        s_logit, e_logit = start_logits[i], end_logits[i]
        local_best_score, local_best = float("-inf"), (0, 0)
        max_len = len(seq_ids)
        for s in range(max_len):
            if offsets[s] is None: continue
            e_max = min(s + max_answer_length - 1, max_len - 1)
            for e in range(s, e_max + 1):
                if offsets[e] is None: continue
                score = float(s_logit[s] + e_logit[e])
                if score > local_best_score:
                    local_best_score, local_best = score, (s, e)
        s_tok, e_tok = local_best
        if offsets[s_tok] and offsets[e_tok]:
            start_char, end_char = offsets[s_tok][0], offsets[e_tok][1]
            text = context[start_char:end_char]
            if local_best_score > best_score:
                best_score, best_text = local_best_score, text
    return best_text, best_score

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", required=True, help="QA model (span extractor)")
    ap.add_argument("--tokenizer_name", default=None)
    # Mode A: precomputed selector_out.json
    ap.add_argument("--test_file", default=None, help="selector_out.json (if provided, skip inner selector)")
    # Mode B/C: raw inputs
    ap.add_argument("--raw_test", default=None, help="test.json")
    ap.add_argument("--context", default=None, help="context.json")
    ap.add_argument("--selector_model", default=None, help="MC selector model (required for raw test without 'relevant')")
    ap.add_argument("--selector_topk", type=int, default=1, help="Top-k contexts from selector (raw mode).")
    # Common
    ap.add_argument("--test_output", required=True, help="submission.csv")
    ap.add_argument("--max_seq_length", type=int, default=384)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--max_answer_length", type=int, default=30)
    ap.add_argument("--use_slow_tokenizer", action="store_true")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

def main():
    args = parse_args()

    qa_tok = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path,
                                           use_fast=not args.use_slow_tokenizer,
                                           trust_remote_code=args.trust_remote_code)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(args.model_name_or_path,
                                                             trust_remote_code=args.trust_remote_code
                                                             ).to(args.device).eval()

    # Gather (question, contexts) items
    if args.test_file:
        # Mode A: use selector_out.json
        with open(args.test_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = [{"id": ex["id"], "question": ex["question"], "contexts": ex["contexts"]} for ex in raw]
    else:
        # Mode B/C: raw
        assert args.raw_test and args.context, "Need --raw_test and --context in raw mode"
        test_raw = _read_json(args.raw_test)
        contexts = _read_json(args.context)
        if "relevant" in test_raw[0]:
            # Mode C: already has gold context index
            items = [{"id": ex["id"], "question": ex["question"], "contexts": [contexts[ex["relevant"]]]}
                     for ex in test_raw]
        else:
            # Mode B: run inner selector
            assert args.selector_model, "Raw mode without 'relevant' requires --selector_model"
            swag_list = build_selector_split(test_raw, contexts)
            id2ctxs = run_selector_on_raw(
                selector_model_name=args.selector_model, tokenizer_name=args.selector_model,
                test_list=swag_list, topk=args.selector_topk,
                trust_remote_code=args.trust_remote_code
            )
            items = [{"id": ex["id"], "question": ex["question"], "contexts": id2ctxs[ex["id"]]}
                     for ex in test_raw]

    out_path = Path(args.test_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f); writer.writerow(["id", "answer"])
        for ex in tqdm(items, desc="QA inference"):
            qid, question, ctxs = ex["id"], ex["question"], ex["contexts"]
            best_ans, best_score = "", float("-inf")
            for ctx in ctxs:
                ans, score = best_span_for_question_context(
                    qa_model=qa_model, qa_tok=qa_tok, question=question, context=ctx,
                    max_seq_length=args.max_seq_length, doc_stride=args.doc_stride,
                    max_answer_length=args.max_answer_length, device=args.device
                )
                if ans.strip() and score > best_score:
                    best_score, best_ans = score, ans
            if not best_ans.strip():
                best_ans = (ctxs[0][:10] if ctxs else "")
            writer.writerow([qid, best_ans])
    print(f"[QA] Wrote submission to {out_path}")

if __name__ == "__main__":
    main()
