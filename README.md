# Two-Stage Chinese Extractive Question Answering (Selector → QA)

> This README strictly follows the scripts and hyperparameters used in the project:
> train_sel.py, train_qa.py, inf_sel.py, inf_qa.py, as well as run_training.sh and run_inf.sh.
> You can reproduce our results with a single command.

---

## 1. Project Overview

### Task goal:
<img src="img/task.png" width="400">

### Pipeline:
<img src="img/pipeline.png" width="600">

The pipeline consists of **Selector (paragraph selection, multiple choice) → QA (extractive QA)**：
- Selector: Each question’s 4 candidate paragraphs are converted into a SWAG-style multiple-choice format.
We fine-tune `AutoModelForMultipleChoice` and output the `top-k` paragraphs to `selector_out.json`.
- QA: We fine-tune `AutoModelForQuestionAnswering` in SQuAD format.
During inference, each paragraph provided by the Selector is processed with a **sliding window** strategy.
The answer span with the maximum `start_logit + end_logit` score is selected and written to `submission.csv`.

---

## 2. Environment Requirements & Installation

- Python: 3.10
- Main dependencies: `torch`, `transformers`, `datasets`, `accelerate`, `evaluate`, `tqdm`, `numpy`, `matplotlib`

---

## 3. Data Format

### 3.1 Raw Files
- `train.json` / `valid.json` / `test.json`, each sample contains:
  - `id`: string identifier
  - `question`: question string
  - `paragraphs`: array of **length 4**, containing integer indices into `context.json`
  - `relevant`:(train/valid only) the **index** within `paragraphs` of the correct paragraph
  - `answer`:（train/valid）`{"text": str, "start": int}`
- `context.json`：`list[str]`, an array of paragraph texts.

### 3.2 Internal Conversions
- Selector: SWAG-style format `id, sent1="", sent2=question, ending0..3, label(optional)`。
- QA: SQuAD-style format `{"id","question","context","answers":{"text":[...],"answer_start":[...]}}`
  
  Before training, the script attempts to automatically verify and/or fix `answer_start`.

---

## 4. Training

(Using hyperparameters defined in `run_training.sh`)

### 4.1 Train Selector
```bash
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
```
Notes:

Evaluation metric: accuracy

The tokenizer and model are saved to `selector_model/`

### 4.2 Train QA
```bash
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
```
Notes:

Validation metrics: SQuAD EM / F1

If `--plot_curves` is enabled, learning-curve CSV/PNG files are saved under `qa_model/`

---

## 5. Inference & Submission
(Using hyperparameters defined in `run_inf.sh`)

### 5.1 Selector Inference (Intermediate Output)
```bash
python3 inf_sel.py \
--model_name_or_path selector_model \
--raw_test test.json \
--context context.json \
--test_output selector_out.json \
--max_seq_length 512 \
--per_device_eval_batch_size 16 \
--selector_topk 3
```
Output: `selector_out.json` Each entry contains: `id, question, contexts[list[str]], selected_option_idx[list[int]]`

### 5.2 QA Inference (Generate Submission)
```bash
python3 inf_qa.py \
--model_name_or_path qa_model \
--test_file selector_out.json \
--raw_test test.json \
--context context.json \
--test_output submission_scratch.csv \
--max_seq_length 384 \
--doc_stride 128
```
Notes:

Each `context` is processed with sliding windows

The span with the maximum `start_logit + end_logit` is selected

The best span across all candidate paragraphs is chosen

Final output: `submission.csv`


---

## 6. Method Details & Analysis

This section documents implementation details and design choices that are not fully exposed in the training scripts, but are essential for understanding and reproducing the system behavior.

---

### 6.1 Tokenization & Input Encoding

I use the **WordPiece tokenizer** from `hfl/chinese-roberta-wwm-ext`.

**Tokenizer behavior**
- Text is first split into Unicode tokens.
- Frequent subwords are kept intact.
- Rare words are decomposed into smaller subword units, with continuation pieces prefixed by `##`.
- This design keeps the vocabulary compact while retaining coverage for unseen words.

**Encoding formats**
- **QA stage**  

- [CLS] question [SEP] context_chunk [SEP]

- `max_seq_length = 384`
- Sliding window enabled with `doc_stride = 128`
- Dynamic padding
- `offset_mapping` is retained to map tokens back to character spans in the original context.

- **Selector stage**  
- SWAG-style 4-way multiple choice.
- Each option encodes `(question, candidate_paragraph)`.
- `max_seq_length = 512`.

---

### 6.2 Answer Span Processing (Training)

Ground-truth answers are provided as **character-level offsets**, which must be aligned with token positions.

**Processing steps**
1. Convert character-level annotations to token-level spans using `offset_mapping`.
2. Verify or fix the annotated `answer_start` by searching for a unique occurrence of the answer text in the raw context.
3. For each tokenized feature:
 - Use `sequence_ids` to identify context tokens.
 - Locate the first and last token whose character span fully covers the gold answer span.
4. If the gold span does **not** fall inside the current sliding window:
 - Set both `start_position` and `end_position` to the `[CLS]` index (treated as a no-answer span for that feature).

---

### 6.3 Final Span Selection (Inference)

During inference, the QA model outputs start and end logits for each token.

**Span scoring**
- Candidate spans are scored as:
- score = start_logit + end_logit
- Constraints:
- `end ≥ start`
- `span_length ≤ max_answer_length`

**Selection procedure**
- Up to `n_best_size = 30` candidate spans are collected across **all sliding windows**.
- The highest-scoring span is selected.
- Answer text is recovered via `offset_mapping`.
- For multi-paragraph inputs (from Selector), the best span is chosen globally across all candidate contexts.

---

### 6.4 Model Architecture & Optimization

**Backbone model**
- `hfl/chinese-roberta-wwm-ext` is used for both stages:
- Selector: `AutoModelForMultipleChoice`
- QA: `AutoModelForQuestionAnswering`

**Loss functions**
- Selector: cross-entropy loss over 4 candidate paragraphs.
- QA: sum of cross-entropy losses for start and end positions.

**Optimization**
- Optimizer: AdamW  
- Learning rate: `2e-5`
- Weight decay: `0.01`
- Scheduler: cosine decay
- Gradient accumulation steps: `4`

**Batch sizes**
- Selector: train = 1, eval = 6
- QA: train = 1, eval = 8

---

### 6.5 Alternative Pretrained Model: MacBERT

I also experimented with **MacBERT-base** (`hfl/chinese-macbert-base`) as a drop-in replacement for RoBERTa.

**Observed behavior**
- Overall EM / F1 performance was close to RoBERTa.
- MacBERT reduced certain semantic-matching errors but did not consistently outperform RoBERTa.

**Key differences**
- **RoBERTa-wwm-ext**
- Standard MLM with whole-word masking.
- Strong representations for multi-character Chinese words.
- **MacBERT**
- Uses *MLM as correction*, replacing tokens with similar words instead of `[MASK]`.
- Reduces the pretrain–finetune mismatch.
- Both models share the same Transformer architecture; differences stem from pretraining objectives.

---


### 6.6 Pretrained vs. Training from Scratch

To evaluate the importance of pretraining, I trained a **small BERT model from scratch** with random initialization.

**Scratch model configuration**
- Reduced model size via `--small_config`
- Epochs: 20
- Learning rate: `5e-4`
- Batch size:
- Selector: 8
- QA: 4
- Optimizer: AdamW with cosine decay

**Performance comparison**
- Pretrained RoBERTa-wwm-ext: **~0.78 Kaggle score**
- From scratch (no pretraining): **~0.001**

**Conclusion**
- The scratch model fails to learn meaningful representations, even with longer training and higher learning rates.
- Pretraining provides essential linguistic knowledge, which is critical given the limited size of the labeled dataset.
- This experiment highlights that **pretraining is indispensable** for extractive QA in low-resource settings.
