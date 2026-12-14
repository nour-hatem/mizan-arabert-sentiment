# Deep Learning Project Report: Arabic Sentiment Analysis with AraBERT (Mizan)

## 1. The Paper

- **Citation:** Wadhawan, A. (2021). *AraBERT and Farasa Segmentation Based Approach For Sarcasm and Sentiment Detection in Arabic Tweets*. EACL WANLP-2021 Shared Task 2 / [arXiv:2103.01679v1](https://arxiv.org/pdf/2103.01679v1).
- **Task:** EACL WANLP-2021 Shared Task 2, Subtask 2 — multiclass sentiment classification of Arabic tweets (`POS`, `NEG`, `NEU`), evaluated officially with macro-averaged F1 over the Positive and Negative classes (`F-PN`), alongside Precision, Recall, F1, and Accuracy.
- **Dataset:** **ArSarcasm-v2** ([https://github.com/iabufarha/ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2)), containing `12,548` training tweets and `3,000` test tweets. In the paper (Tables 2–3), the `12,548` training tweets were split 90:10 into `11,293` training (`4,139` NEG, `5,197` NEU, `1,957` POS) and `1,255` validation (`482` NEG, `550` NEU, `223` POS) samples; across the `12,548` training tweets, `2,168` (`1,937` train + `231` dev) are labeled sarcastic (`TRUE`) and `10,380` non-sarcastic (`FALSE`).
- **Model:** The paper compared **8 transformer models** on the validation split — 6 AraBERT variants (`AraBERTv0.1-base`, `AraBERTv0.2-base`, `AraBERTv0.2-large`, `AraBERTv1-base`, `AraBERTv2-base`, `AraBERTv2-large`) and 2 AraELECTRA variants (`AraELECTRA-base-generator`, `AraELECTRA-base-discriminator`) — using Adam (`epsilon = 1e-8`), `lr = 1e-5`, `max_length = 256`, `10` epochs, and batch size `40` (`base`) / `4` (`large`) (Table 4). Based on validation weighted F1, the paper selected **`AraBERTv0.2-large`** as its final submitted model for Subtask 2 (Sentiment Detection).
- **Paper Results (Wadhawan, 2021):**
  - **Validation (Table 5, Subtask 2 — weighted P/R/F1 and Accuracy):**
    - `AraBERTv0.2-base`: Weighted Precision = **74.90%**, Weighted Recall = **74.98%**, Weighted F1 = **74.90%**, Accuracy = **74.98%**. *(The paper does not report `F-PN` on validation or test-set scores for `AraBERTv0.2-base`.)*
    - `AraBERTv0.2-large`: Weighted Precision = **76.25%**, Weighted Recall = **76.41%**, Weighted F1 = **76.20%**, Accuracy = **76.41%**.
  - **Official Test Set (Table 6, `TS2` = `AraBERTv0.2-large`):** `CE (F-PN)` = **72.55%**, Accuracy = **69.83%**, Precision = **65.15%**, Recall = **66.23%**, Macro-F1 = **65.31%**.

---

## 2. The New Dataset

- **Dataset:** **ArSAS** (*An Arabic Speech-Act and Sentiment Corpus of Tweets*; Elmadany et al., 2018).
- **Public Link:** [https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets) (`src/data/load_data.py`).
- **Raw Sample Count:** Not available; `data/raw/arsas_raw.csv` is not in the repository, and no pre-cleaning sentiment filter is applied in `src/data/`. The cleaned count is **18,253** (`data/processed/arsas_clean.csv`).
- **Cleaned Sample Count:** **18,253** tweets (`data/processed/arsas_clean.csv`).
- **Classes and Split Sizes (`src/data/split_data.py`, `SEED = 42`, stratified 80% / 10% / 10%):**

| Split | Negative | Neutral | Positive | Total | Source |
|---|---:|---:|---:|---:|---|
| Train (`80.0%`) | 5,742 (`39.33%`) | 5,409 (`37.05%`) | 3,450 (`23.63%`) | **14,601** | `data/splits/train.csv` |
| Validation (`10.0%`) | 718 (`39.32%`) | 677 (`37.08%`) | 431 (`23.60%`) | **1,826** | `data/splits/val.csv` |
| Test (`10.0%`) | 718 (`39.32%`) | 677 (`37.08%`) | 431 (`23.60%`) | **1,826** | `data/splits/test.csv` |
| **Total (Clean)** | **7,178 (`39.33%`)** | **6,763 (`37.05%`)** | **4,312 (`23.62%`)** | **18,253** | `data/processed/arsas_clean.csv` |

- Balanced training class weights were computed on `train.csv` and saved to `configs/class_weights.json` (`Negative`: `0.8476`, `Neutral`: `0.8998`, `Positive`: `1.4107`), though `USE_CLASS_WEIGHTS = False` was used in `notebooks/02_arabert_training.ipynb` (Cell 3).

---

## 3. Preprocessing Steps (Applied to ArSAS)

In `src/data/clean_data.py` (which produced `data/processed/arsas_clean.csv`), preprocessing consisted of row-level conflict removal and deduplication only:

1. **Whitespace Trimming:** Strip leading and trailing whitespace on `Tweet_text` (`df["Tweet_text"].str.strip()`).
2. **Normalized Matching Key (deduplication only):** Build a temporary key by replacing `https?://\S+|@\w+` with a space and collapsing whitespace (`\s+` -> `" "`), falling back to `Tweet_text` if empty. This temporary key is not saved back to `Tweet_text`.
3. **Conflicting-Label Removal:** Drop any `#Tweet_ID` or normalized key mapped to more than one `Sentiment_label` and save them to `results/label_conflicts.csv` (**109** rows: **70** ID conflicts, **58** text conflicts, **19** both).
4. **Duplicate Removal:** Drop remaining duplicate `#Tweet_ID`s and duplicate normalized keys (`results/duplicate_ids.csv` has **566** rows; `results/duplicate_texts.csv` has **175** rows), drop `__index_level_0__`, and assert unique `#Tweet_ID` and `Tweet_text` with no missing or empty texts.
5. **Tokenization Input (`notebooks/02_arabert_training.ipynb`, Cell 3):** Cleaned `Tweet_text` strings are passed directly to `AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")` (`truncation=True`, `padding=True`, `max_length=256`).
6. **Comparison with Paper Preprocessing:** Wadhawan (2021, Section 3.1) removes HTML line breaks and markup, unwanted characters such as emoticons, characters repeated more than 2 times, and extra spaces; applies Farasa segmentation for select models only; inserts whitespace around non-Arabic digits, English digits/letters, brackets, and between words and numbers; and replaces URLs with `[رابط]`, emails with `[مستخدم]`, and mentions with `[بريد]`. None of those text-cleaning steps were applied to ArSAS. The rationale was not documented. Possible effect: the model saw raw URLs, mentions, repeated characters, and spacing that differ from the paper's inputs, so the comparison with the paper may partly reflect preprocessing rather than model choice; this effect was not measured.

---

## 4. The Model

### Architecture Block Diagrams

#### A. Paper Re-implementation — `AraBERTv0.2-base` (`TFBertForSequenceClassification`)

Source: `notebooks/02_arabert_training.ipynb` Cell 4 saved `model.summary()` output (`TFBertMainLayer` 135,193,344 params + `Dropout` 0 + `Dense(3)` classifier 2,307 params = 135,195,651 total). *(Deviation: the paper submitted `AraBERTv0.2-large` after comparing 8 models on validation; we implemented `AraBERTv0.2-base`. The rationale was not documented. Possible effect: the smaller model may understate the accuracy and F1 achievable with the paper's large model; this effect was not measured.)*

```mermaid
flowchart LR
    IN["Input Tweets<br/>(batch, raw text)"] --> TOK["AraBERTv0.2 Tokenizer<br/>max_length = 256<br/>vocab_size = 64,000"]
    TOK --> BERT["TFBertMainLayer<br/>Embeddings + 12 Encoder Layers<br/>hidden = 768, heads = 12, FFN = 3,072<br/>+ Pooler (135,193,344 params)"]
    BERT --> DROP["Dropout (p = 0.1)<br/>output: (batch, 768)<br/>(0 params)"]
    DROP --> CLS["Dense Classifier (768 -> 3)<br/>logits: (batch, 3)<br/>(2,307 params)"]
    CLS --> SM["Softmax -> Negative / Neutral / Positive<br/>Total params: 135,195,651"]
```

#### B. Course Baseline — Unidirectional `LSTM(64)` (`keras.Sequential`)

Source: `notebooks/train_baseline.ipynb` Cell 4 (`model.summary()`).

```mermaid
flowchart LR
    BIN["Input Tweets<br/>shape: (batch, 1), tf.string"] --> VEC["TextVectorization<br/>max_tokens = 20,000, seq_len = 100<br/>output: (batch, 100) (0 params)"]
    VEC --> EMB["Embedding<br/>20,000 -> 128, mask_zero = True<br/>output: (batch, 100, 128) (2,560,000 params)"]
    EMB --> LSTM["Unidirectional LSTM<br/>units = 64<br/>output: (batch, 64) (49,408 params)"]
    LSTM --> BDROP["Dropout (p = 0.3)<br/>output: (batch, 64) (0 params)"]
    BDROP --> DENSE["Dense (64 -> 3, softmax)<br/>output: (batch, 3) (195 params)<br/>Total params: 2,609,603"]
```

### Hyperparameters Comparison

| Setting | Paper — Wadhawan (2021, Table 4 & Sec. 3–4) | Our AraBERT (`02_arabert_training.ipynb`) | Our Baseline (`train_baseline.ipynb`) |
|---|---|---|---|
| Model Variant | 8 compared on val; **`AraBERTv0.2-large`** submitted for Subtask 2 *(also tested `AraBERTv0.2-base` on val)* | **`aubmindlab/bert-base-arabertv02`** (`TFBertForSequenceClassification`), not the paper's `AraBERTv0.2-large`. The rationale was not documented. | `TextVectorization` + `Embedding(128)` + `LSTM(64)` + `Dense(3)` |
| Farasa Segmentation | Select models only (No for `v0.2`) | No | No |
| Text Cleaning | Remove HTML, emoticons, repeats `>2`, extra spaces; insert spaces; URL/email/mention placeholders | Conflict & duplicate row removal only, unlike the paper's text cleaning. The rationale was not documented. | Conflict & duplicate row removal only |
| Max Sequence Length | `256` | `256` | `100` |
| Batch Size | `40` (`base`) / `4` (`large`) | **`16`**, not the paper's `40`. The rationale was not documented. | `32` |
| Optimizer | Adam (`epsilon = 1e-8`) | Adam (`epsilon = 1e-8`) | Adam |
| Learning Rate | `1e-5` | `1e-5` | `1e-3` |
| Epochs Planned / Run | `10` / `10` | `10` / `10` | `15` / `4` (EarlyStopping `patience = 3` on `val_loss`) |
| Loss Function | Not specified | `SparseCategoricalCrossentropy(from_logits=True)` | `sparse_categorical_crossentropy` |
| Class Weights | Not specified | `False` (`USE_CLASS_WEIGHTS = False`) | Not used |
| Checkpoint Selection | Not specified | `val_loss` (saved **Epoch 1**), not validation macro-F1. The rationale was not documented. | `val_loss` (restored **Epoch 1**) |
| Random Seed | Not specified | `SEED = 42` (`keras.utils.set_random_seed(42)`) | `SEED = 42` (`keras.utils.set_random_seed(42)`) |

---

## 5. Test Results and Training Curves

### Combined Results Table

> **Sources:** Paper values from Wadhawan (2021) Table 5 (validation) and Table 6 (test); our ArSAS test values (`n = 1,826`) from `results/evaluation_metrics.json`, verified by recomputing all metrics from `results/test_predictions.csv` (exact match, difference `0.0`). In `results/evaluation_metrics.json` and `results/test_predictions.csv`, AraBERT weighted precision is `0.832843` (`83.28%`) and `macro_f_pn = (F1_Negative + F1_Positive) / 2` is recomputed from the saved predictions.

| Model | Dataset & Split | Accuracy | Weighted Precision | Macro F1 (3-class) | Weighted F1 | `macro_f_pn` (2-class) | Macro Precision | Macro Recall | ROC-AUC (OvR) | PR-AUC (Macro) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper `AraBERTv0.2-base` *(Table 5)* | ArSarcasm-v2 Val (`n=1,255`) | 74.98% | 74.90% | — | 74.90% | — | — | — | — | — |
| Paper `AraBERTv0.2-large` *(Table 5)* | ArSarcasm-v2 Val (`n=1,255`) | 76.41% | 76.25% | — | 76.20% | — | — | — | — | — |
| Paper `AraBERTv0.2-large` *(Table 6)* | ArSarcasm-v2 Test (`n=3,000`) | 69.83% | — *(P=65.15%)* | 65.31% | — | 72.55% | — *(R=66.23%)* | — | — | — |
| **Our `AraBERTv0.2-base`** (`evaluation_metrics.json`) | **ArSAS Test (`n=1,826`)** | **83.35%** | **83.28%** | **82.03%** | **83.17%** | **80.74%** | **82.89%** | **81.54%** | **95.07%** | **90.60%** |
| **Our Baseline `LSTM(64)`** (`evaluation_metrics.json`) | **ArSAS Test (`n=1,826`)** | **75.79%** | **75.78%** | **73.45%** | **75.18%** | **71.21%** | **75.69%** | **72.81%** | **90.36%** | **82.80%** |

*(Note: Table 6 in Wadhawan 2021 reports `P = 65.15%` and `R = 66.23%` without specifying macro vs. weighted averaging.)*

### Per-Class Test Metrics on ArSAS (`results/evaluation_metrics.json`, verified against `results/test_predictions.csv`)

| Model | Class | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| **Our `AraBERTv0.2-base`** | Negative | 0.8642 | 0.8774 | 0.8708 | 718 |
| | Neutral | 0.8171 | 0.8774 | 0.8462 | 677 |
| | Positive | 0.8054 | 0.6914 | 0.7441 | 431 |
| **Our Baseline `LSTM(64)`** | Negative | 0.7782 | 0.8357 | 0.8059 | 718 |
| | Neutral | 0.7391 | 0.8242 | 0.7793 | 677 |
| | Positive | 0.7533 | 0.5244 | 0.6183 | 431 |

### Confusion Matrices (`results/evaluation_metrics.json`, `results/confusion_matrices.png`)

Rows = true label (`Negative`, `Neutral`, `Positive`); Columns = predicted label (`Negative`, `Neutral`, `Positive`).

- **Our AraBERT (`n = 1,826`):** `[[630, 48, 40], [51, 594, 32], [48, 85, 298]]`
- **Our Baseline LSTM (`n = 1,826`):** `[[600, 84, 34], [79, 558, 40], [92, 113, 226]]`

![Confusion Matrices for AraBERT and Baseline LSTM](../results/confusion_matrices.png)

### Training and Validation Curves

- **AraBERT (`results/arabert_history.json`, `results/arabert_curves.png`):**
  - Epoch 1 achieved the lowest `val_loss` (`0.4094`, `val_accuracy = 0.8352`, `train_loss = 0.5230`, `train_accuracy = 0.7912`) and was restored by `ModelCheckpoint`.
  - Across Epochs 2–10, `train_accuracy` increased from `0.8614` to `0.9859` (`train_loss` decreased from `0.3586` to `0.0418`), `val_loss` rose from `0.4130` to `0.9078`, and `val_accuracy` peaked at Epoch 4 (`0.8472`) before ending at `0.8100` in Epoch 10.
- **Baseline `LSTM(64)` (`results/baseline_history.json`, `results/baseline_curves.png`):**
  - Epoch 1 achieved the lowest `val_loss` (`0.5806`, `val_accuracy = 0.7733`, `train_loss = 0.6899`, `train_accuracy = 0.7155`).
  - Across Epochs 2–4, `val_loss` rose (`0.6532`, `0.8575`, `0.9542`) and `val_accuracy` dropped (`0.7656`, `0.7437`, `0.7470`) while `train_accuracy` rose to `0.9479`; EarlyStopping stopped at Epoch 4 and restored Epoch 1 weights.

![AraBERT Training and Validation Curves](../results/arabert_curves.png)

![Baseline LSTM Training and Validation Curves](../results/baseline_curves.png)

---

## 6. Discussion

1. **Dataset and Split Differences (ArSAS vs. ArSarcasm-v2):** We compare results across different datasets and splits: our AraBERT test metrics (`83.35%` accuracy, `80.74%` `macro_f_pn`, `82.03%` macro F1) are measured on ArSAS Test (`n = 1,826`), whereas Wadhawan (2021) reports `74.98%` validation accuracy (`AraBERTv0.2-base`, Table 5) and `69.83%` test accuracy / `72.55%` `F-PN` (`AraBERTv0.2-large`, Table 6) on ArSarcasm-v2 (`n = 1,255` val, `n = 3,000` test). Dataset differences **may contribute** to this gap:
   - In ArSarcasm-v2, `2,168` of `12,548` training tweets (`17.28%`, Table 2) are sarcastic, and the sentiment label distribution shifts sharply from training (`36.83%` NEG, `45.80%` NEU, `17.37%` POS; Table 3) to test (`55.90%` NEG, `24.93%` NEU, `19.17%` POS; `data/splits/arsarcasm_v2/test.csv`).
   - In our ArSAS splits (`data/splits/`), sentiment proportions are stratified and stable across train/validation/test (`39.32%` Negative, `37.08%` Neutral, `23.60%` Positive in test).
2. **AraBERT vs. Unidirectional `LSTM(64)` Baseline:** On the identical ArSAS test split, `AraBERTv0.2-base` outperformed the `LSTM(64)` baseline by **+7.56** percentage points in accuracy (`83.35%` vs. `75.79%`) and **+8.58** points in macro F1 (`82.03%` vs. `73.45%`), with the largest per-class F1 difference on `Positive` (`0.7441` vs. `0.6183`, where LSTM recall is `0.5244`).
3. **Model Size Deviation (`AraBERTv0.2-base` vs. `AraBERTv0.2-large`):** Whereas the paper submitted `AraBERTv0.2-large` for Subtask 2 test evaluation, our ArSAS implementation fine-tuned `AraBERTv0.2-base` (`135.2M` params). The rationale was not documented. Possible effect: the smaller model may understate the accuracy and F1 achievable with the paper's large model; this effect was not measured.
4. **Batch Size Deviation (`16` vs. `40`):** `notebooks/02_arabert_training.ipynb` used `BATCH_SIZE = 16` instead of the paper's `40`, resulting in `913` optimization steps per epoch on `14,601` training samples instead of `366`. The rationale was not documented. Possible effect: the smaller batch changes the number of optimization steps and may affect convergence and runtime; this effect was not measured.
5. **Omitted Paper Preprocessing:** Unlike Wadhawan (2021, Section 3.1), ArSAS training did not apply HTML/emoticon removal, repeated-character collapsing, spacing insertion, or URL/email/mention placeholder replacement, which also creates a preprocessing mismatch with `app/app.py` (`src.bonus.preprocessing.preprocess_text`) at inference time. The rationale was not documented. Possible effect: the mismatch may change paper comparability and app inference behavior; this effect was not measured.
6. **Checkpoint Selection on `val_loss`:** In `notebooks/02_arabert_training.ipynb`, `ModelCheckpoint` monitored `val_loss` and restored Epoch 1 (`val_loss = 0.4094`, `val_accuracy = 0.8352`), even though `val_loss` rose while `val_accuracy` was still improving up to Epoch 4 (`0.8472`, `val_loss = 0.4599`). The rationale was not documented. Possible effect: selecting on `val_loss` can restore an earlier checkpoint than validation accuracy would choose, so the saved model may not be the best-accuracy checkpoint; this effect was not measured.

---

## 7. What Each Member Did

Based on commits reachable on `main` (`eff293b` to `828a5ec`); bonus-track work is summarized in §8.

**Bonus-track attribution.** According to git history, the bonus track (§8) was authored entirely by **Nour Hatem** (`nour-hatem` / `Nour Hatem`): every commit touching `src/bonus/`, `configs/bonus/`, `notebooks/bonus/`, and `results/bonus/` carries that author. Representative commits are `ee36b90` (bonus scaffold), `96f9303` and `aa17f21` (Phase A/B), `b981c05` (Phase C pipeline), `36907cd` (Phase D), `a6832ff` (Phase E), `5e89f37` (Phase F), `7b65c73` (Phase G), `a0081f5` (notebook 09), `0bb476a` (notebook 10), and `0ab5138` (tracked histories/config snapshots); the bonus report/doc commits (`4b81d5d`, `9181c8f`, `5d23936`, `ec18891`, `2ad0ccb`) are also by Nour Hatem.

- **Nour Hatem (`nour-hatem`)**: Initialized repository skeleton, `.gitignore`, and `requirements.txt` (`eff293b`, `d376091`), and created/merged `src/bonus/`, `configs/bonus/`, `notebooks/bonus/01`–`08`, `data/splits/arsarcasm_v2/`, and `results/bonus/` via PR #1 (`1408a0e`).
- **Ali Hassan (`3li7ssan808`)**: Implemented ArSAS loading, cleaning, and stratified splitting (`src/data/`, `data/processed/arsas_clean.csv`, `data/splits/`, `configs/class_weights.json`, conflict/duplicate logs; `c823be1`).
- **Ali Tarek (`Alitarek3102005`)**: Fine-tuned `AraBERTv0.2-base` on ArSAS and saved history and curves (`notebooks/02_arabert_training.ipynb`, `results/arabert_history.json`, `results/arabert_curves.png`; `44ab014`).
- **Abdallah Adham (`Abda11ah255`)**: Trained the `LSTM(64)` baseline on ArSAS and saved history and curves (`notebooks/train_baseline.ipynb`, `results/baseline_history.json`, `results/baseline_curves.png`; `2b56022`, `3c3647b`; model weights also on unmerged `origin/member3-baseline` `1963a94`).
- **Amr Soliman (`Zako10`)**: Ran ArSAS test-set evaluation and generated metrics, predictions, confusion matrices, and ROC/PR curves (`notebooks/ArSAS_Evaluation.ipynb`, `results/baseline_lstm_model.keras`, `results/evaluation_metrics.json`, `results/test_predictions.csv`, `results/confusion_matrices.png`, `results/roc_pr_curves.png`; `2b9cf3e`).
- **Omar Gaber (`Omargabergad` / `omargaber`)**: Built the initial Gradio demo app, demo screenshots, and initial `README.md` via PRs #2–#4 (`app/app.py`, `.gitignore`, `README.md`, `assets/demo_*.png`; `fde5410`–`cf1c157`). The current app is **multi-model**: it serves three selectable checkpoints — the ArSAS winner, the ArSarcasm-v2 winner, and the team TensorFlow AraBERT — and keeps only one loaded at a time (`app/app.py`, `app/model_registry.py`); the multi-model registry and parity checks were added in `828a5ec` (Nour Hatem).

---

## 8. Bonus Track: ArSarcasm-v2 Reproduction and Enhancement

The bonus track asks a different question from the required ArSAS work: can the paper's ArSarcasm-v2 result be reproduced, and can simple enhancements beat our own reproduction baseline? Everything in §8.1–§8.7 is **ArSarcasm-v2 only**. The ArSAS enhancement notebook is kept separate in §8.8, and no ArSAS number is compared with an ArSarcasm-v2 number.

### 8.1 Goal and scope

- **Reproduction goal:** train `AraBERTv0.2-base` and `AraBERTv0.2-large` on the paper's ArSarcasm-v2 data using our frozen split and preprocessing, then compare validation and test metrics with Wadhawan (2021). The paper reports base and large validation results, but only a large-model test result; the paper has no base-model test numbers.
- **Enhancement goal:** on top of our own base baseline, screen changes to pooling, classification head, loss, layer-wise learning rate, backbone, and preprocessing, then carry only the strongest candidate to a guarded test evaluation.
- **Selection metric:** validation macro F-PN, `(F1_NEG + F1_POS) / 2`, matching the shared task's headline metric. Ties select the earliest epoch. Test labels were not to be used for training or model selection.
- **Two separate workflows:** the Phase C–G reproduction/enhancement workflow (notebooks 01–08) and the later notebook 09 sentiment-enhancement workflow. Notebook 09 is reported separately because it reused the test set and used a different, more adaptive selection process.
- **Sources:** `notebooks/bonus/01_eda.ipynb`–`09_sentiment_enhancement_colab.ipynb`; `configs/bonus/`; `results/bonus/`; `results/bonus/enhancement/BONUS_FULL_REPORT.md`.

### 8.2 Dataset and reference paper

- **Paper:** Wadhawan, A. (2021), *AraBERT and Farasa Segmentation Based Approach For Sarcasm and Sentiment Detection in Arabic Tweets*, arXiv:2103.01679v1 — the same paper summarized in §1.
- **Dataset:** ArSarcasm-v2, with `12,548` raw training tweets and `3,000` held-out test tweets. Raw schema: `tweet`, `sarcasm`, `sentiment`, `dialect`; label mapping `NEG = 0`, `NEU = 1`, `POS = 2`.
- **Frozen project split:** stratified on sentiment only, seed `42`, 10% validation. The file does **not** retain sarcasm/dialect metadata; metadata was joined back from the raw training file only for descriptive analysis. Total split sizes match the paper, but class counts do not.

| Split | NEG | NEU | POS | Total |
|---|---:|---:|---:|---:|
| Raw official training file | 4,621 (36.83%) | 5,747 (45.80%) | 2,180 (17.37%) | 12,548 |
| Frozen train | 4,159 (36.828%) | 5,172 (45.798%) | 1,962 (17.374%) | 11,293 |
| Frozen validation | 462 (36.813%) | 575 (45.817%) | 218 (17.371%) | 1,255 |

The paper's own counts are train `4,139 / 5,197 / 1,957` and validation `482 / 550 / 223` (NEG / NEU / POS). The totals match ours, but the class counts differ by roughly 20–25 rows per class; the report treats the hypothesis that the paper did not stratify on sentiment as an inference, not a fact. Source: `configs/bonus/split.yaml`; `notebooks/bonus/01_eda.ipynb` and `02_preprocessing_split.ipynb` summary outputs; `results/bonus/enhancement/BONUS_FULL_REPORT.md` §2.

- **Known data issues retained deliberately:** 16 exact duplicate full rows / 61 repeated tweets in raw train and 2 / 4 in raw test; 25 repeated raw training tweets spanning 50 rows with conflicting sentiment. In the frozen split, 56 duplicate train rows remain (11,237 unique texts among 11,293), 20 conflicting texts involve 40 train rows, 13 validation texts also occur in train, and 6 of those shared texts have different labels. No rows were dropped, to preserve the official training volume.
- **Test label shift:** notebook 01 reports test sentiment `NEG 1,677 (55.90%)`, `NEU 748 (24.93%)`, `POS 575 (19.17%)`, a strong shift away from the training distribution. This is descriptive; no correction was applied before training.
- **Sources:** `notebooks/bonus/01_eda.ipynb` summary/overlap cells; `results/bonus/enhancement/CONTEXT.md` §§6.6–6.7.

### 8.3 Preprocessing, models, settings, and rules

**Preprocessing.** The frozen pipeline `src/bonus/preprocessing.py::preprocess_text` performs HTML unescaping and conservative tag removal; removes emoticons, emoji, and unwanted invisible/control/private-use characters; replaces URLs, emails, and mentions with `[رابط]`, `[بريد]`, and `[مستخدم]`; strips tashkeel and tatweel; caps runs of more than two non-digit characters; selectively normalizes Arabic Presentation Forms with NFKC; replaces `/` with ` - `; inserts whitespace around Latin runs, Western digit runs, and brackets; and collapses whitespace. Notebook 02 reports `29/29` sanity checks passed and final `[UNK]` totals of `229` on train and `29` on validation. Farasa was **not** used because the selected `bert-base-arabertv02` checkpoint is not the paper's pre-segmented variant. The placeholder mapping, replacement order, whitespace rule, tashkeel/tatweel stripping, NFKC choice, and slash replacement are documented deviations from the paper's prose. Source: `src/bonus/preprocessing.py`; notebook 02 outputs.

**Models and training.** Both reproduction models use `AutoModelForSequenceClassification` with the standard pooler/head and cross-entropy loss. Base is `aubmindlab/bert-base-arabertv02`; large is `aubmindlab/bert-large-arabertv02`. The Phase E configs use Adam (`lr = 1e-5`, `epsilon = 1e-8`), batch size `40` (base) / `4` (large), `max_length = 256`, `10` planned epochs, no weight decay, no scheduler, no warmup, and no mixed precision; the large notebook run adds gradient-norm clipping at `1.0`, which the paper does not mention. Seeds are `42`, `43`, and `44`; the paper does not specify a seed. Source: `configs/bonus/repro_arabertv02_base.yaml`, `repro_arabertv02_base_seeds.yaml`, `configs/bonus/enh_*.yaml`; `notebooks/bonus/04_train_repro_colab.ipynb` large cell.

**Phase E candidate definitions.** Mean pooling averages the last hidden state over unmasked tokens and bypasses the pooler, with dropout `0.1` and a linear 3-class head. The richer head adds `Linear(256) → ReLU` on top of masked mean pooling, with dropout `0.1` before and after. Class-weighted CE uses inverse-frequency weights `N / (K * n_c)` from training labels only. Focal loss uses `gamma = 2.0`, no class weights, and a mean per-example loss. Layer-wise LR decay uses factor `0.9` from the top encoder layer down, with embeddings at `base_lr * 0.9^L`. Sources: `configs/bonus/enh_mean_pooling.yaml`–`enh_layerwise_lr_decay.yaml`.

**Selection and decision rules.** Checkpoint selection is the highest validation macro-F-PN, earliest epoch on ties. Phase E initially used a strict rule (candidate mean must exceed baseline mean by more than the baseline across-seed SD in both best and last views, with all three seeds ahead). That rule was relaxed after the results were visible: on **Dec 1, 2026** the direction requirement became a 2-of-3 majority; on **Dec 2, 2026** the primary rule became "three-seed mean best-view macro-F-PN strictly exceeds the baseline three-seed mean." The original strict-SD test was retained only as a secondary check; both finalists are labelled `no_reliable_gain` by it. `mean_pooling` was selected over `richer_head` using held-out seeds 43/44 best-view means (`0.711082` vs `0.708966`, baseline `0.707494`). This was a judgment call made after the numbers were visible; the three-seed mean actually favours `richer_head` by `0.001`. Source: `results/bonus/phase_e/phase_e_rerun_summary.md`.

**Notebook 09 rule.** Notebook 09 staged a backbone/preprocessing screen, then technique screens, then confirmed only the base and the apparent winner on seeds 42/43/44. It ranks and early-stops on validation macro-F-PN, stopping a run after four epochs without improvement. Its test cell runs once and is explicitly described as a second use of the test set after Phase F. Source: `notebooks/bonus/09_sentiment_enhancement_colab.ipynb`; `results/bonus/enhancement/BONUS_FULL_REPORT.md` §§1, 5, 7.

### 8.4 Reproduction results against the paper

**Validation.** Values are three-seed means at each run's best validation macro-F-PN checkpoint.

| Model | Seeds | Accuracy | Weighted F1 | Macro F-PN | Paper accuracy | Paper weighted F1 | Δ accuracy | Δ weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Our `AraBERTv0.2-base` | 42/43/44 | 74.50% | 74.49% | 70.86% | 74.98% | 74.90% | −0.48 pp | −0.41 pp |
| Our `AraBERTv0.2-large` | 42/43/44 | 75.06% | 74.84% | 70.79% | 76.41% | 76.20% | −1.35 pp | −1.36 pp |

The paper does not report macro-F-PN on validation, so no paper F-PN comparison is possible. The base reproduction is close to the paper on accuracy and weighted F1; the large reproduction is about 1.3–1.4 points lower on both. Source: `notebooks/bonus/04_train_repro_colab.ipynb`, cell 19 output (final three-seed table); paper values from `results/bonus/enhancement/baselines_validation.csv` and §1 above.

**Test.** Values are three-seed means at the selected best-validation checkpoints.

| Model | Seeds | Accuracy | Weighted F1 | Macro F-PN | Macro F1 (3-class) | Paper accuracy | Paper F-PN | Paper macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Our `AraBERTv0.2-base` | 42/43/44 | 68.47% | 68.14% | 70.75% | 63.71% | — | — | — |
| Our `AraBERTv0.2-large` | 42/43/44 | 70.49% | 69.40% | 73.04% | 64.86% | 69.83% | 72.55% | 65.31% |

For the large model the project mean is `+0.66` points above the paper on accuracy and `+0.49` points above on F-PN, but `−0.45` points below on three-class macro F1. This is **not** a like-for-like win: the paper's test row is its submitted large model, our row is a three-seed mean on a different frozen split, the test distribution is label-shifted, and the project test set had already been used in earlier phases (see §8.7). The paper reports no base-model test result, so the base/test row cannot be compared with a paper base value. Source: `notebooks/bonus/04_train_repro_colab.ipynb`, cell 21 output; paper test values from `results/bonus/enhancement/baselines_test.csv` and §1.

**Large-model instability and checkpoint handling.** In the notebook 04 large run, seed 44 was stable through epoch 4 (`validation macro-F-PN` `0.6808`, `0.6941`, `0.6881`, `0.6914`) and then diverged at epoch 5: train loss rose from `0.5210` to `0.5526`, and validation macro-F-PN collapsed to `0.0043`, remaining between `0.0000` and `0.0128` through epoch 10. The selected checkpoint was therefore epoch 2 (`0.6941`), not the last epoch. Seed 43's best large checkpoint was epoch 3 (`0.7173`); seed 42 was already complete when the final large rerun started. This is the main reason the large results are reported at best-validation checkpoints and why the last-epoch curve is not used. Source: `notebooks/bonus/04_train_repro_colab.ipynb`, cell 17 output.

> **Source note.** The final large-model values above are the outputs saved in notebook 04 cells 19 and 21. The checked-in `results/bonus/enhancement/baselines_validation.csv` and `baselines_test.csv` were written by an earlier run and still contain the collapsed large-model values (validation F-PN `46.86`, test F-PN `47.61`). They were not overwritten after the rerun, so they must not be used as the final large-model table.

### 8.5 Enhancement experiments and outcome

**Phase E seed-42 screen.** All candidates used the same frozen data, split, preprocessing, optimizer, learning rate, batch size, and maximum length as the baseline.

| Candidate | Best epoch | Accuracy | Weighted F1 | Macro F-PN | Change vs seed-42 baseline |
|---|---:|---:|---:|---:|---:|
| Baseline | 10 | 0.743426 | 0.743152 | 0.710815 | — |
| Masked mean pooling | 3 | 0.749801 | 0.750330 | 0.720893 | +0.0101 |
| Richer head | 3 | 0.751394 | 0.752316 | 0.728032 | +0.0172 |
| Class-weighted CE | 6 | 0.744223 | 0.744492 | 0.712667 | +0.0019 |
| Focal loss | 3 | 0.741036 | 0.741392 | 0.708715 | −0.0021 |
| Layer-wise LR decay | 6 | 0.749801 | 0.748064 | 0.705905 | −0.0049 |

Only mean pooling and the richer head advanced to seeds 43/44. The three single-seed losers were dropped after their seed-42 validation results were visible. Source: `results/bonus/phase_e/phase_e_rerun_summary.md`.

**Phase E three-seed comparison.** Values are macro-F-PN.

| View | Baseline | Mean pooling | Richer head |
|---|---:|---:|---:|
| Best-checkpoint three-seed mean | 0.708601 | 0.714352 | 0.715321 |
| Held-out seeds 43/44, best checkpoint | 0.707494 | 0.711082 | 0.708966 |
| Last-epoch three-seed mean | 0.698952 | 0.691747 | 0.697547 |

The best-view mean favours both candidates slightly, but the advantage disappears in the last-epoch view. The held-out-seed comparison used to choose `mean_pooling` is within noise, and the three-seed mean is actually highest for `richer_head`. This is a post-hoc, small-sample selection. Source: `results/bonus/phase_e/phase_e_rerun_summary.md`.

**Phase F guarded test.** Six runs (baseline and mean pooling, seeds 42/43/44) were evaluated once each. Preflight passed with 0 differing validation predictions and a macro-F-PN difference of `0.0` for every run.

| Method | Accuracy | Weighted F1 | Macro F-PN | Macro F1 (3-class) |
|---|---:|---:|---:|---:|
| Baseline, three-seed mean | 68.47% | 68.14% | 70.75% ± 0.51 pp | 63.71% |
| Mean pooling, three-seed mean | 67.62% | 67.66% | 70.08% ± 2.34 pp | 63.84% |

Per-seed test macro-F-PN was baseline `70.30 / 70.64 / 71.30` and mean pooling `71.75 / 67.41 / 71.08` for seeds 42/43/44. The sign flips by seed; seed 43 is a low mean-pooling outlier. Phase G's paired bootstrap for the seed-mean F-PN difference is `−0.0067` with 95% interval `[−0.0136, +0.0004]`, and the accuracy difference is `−0.0084` with interval `[−0.0152, −0.0017]`. The validation gain did not carry to test. Source: `results/bonus/phase_f/phase_f_test_summary.md`; `results/bonus/phase_g/phase_g_tables.md`; `results/bonus/phase_g/paired_tests.csv`.

**Notebook 09 second-phase screen.** Notebook 09 ran 17 non-smoke full runs. All 17 ended under its four-epochs-without-improvement rule, not at the planned 10 epochs. The three-seed groups are the base model and large Twitter AraBERT + emoji + FGM.

| Model / ensemble | Seeds / membership | Validation macro-F-PN | Test macro-F-PN | Test accuracy | Source |
|---|---|---:|---:|---:|---|
| Base | 42/43/44 | 0.707246 ± 0.003886 | 0.719208 | 69.56% | `test_report.json`, `base_seed_mean` |
| Large Twitter + emoji + FGM | 42/43/44 | 0.731361 ± 0.010301 | 0.741567 | 70.71% | `test_report.json`, `large_twitter_emoji+fgm_seed_mean` |
| FGM winner ensemble | FGM, seeds 42/43/44 | — | 0.748321 | 71.40% | `test_report.json`, `winner_ensemble` |
| Diverse ensemble | top three backbones, seed 42 each | — | 0.756127 | 71.90% | `test_report.json`, `diverse_ensemble` |

The validation comparison suggests the large Twitter + emoji + FGM configuration is stronger than the notebook 09 base configuration. The test numbers are higher again, but they come from a **second use of the test set**, after an adaptive, mostly single-seed screen; the ensembles are secondary aggregates, not independent confirmations. The diverse ensemble is the numerically highest row but has the weakest selection story. Source: `results/bonus/enhancement/BONUS_FULL_REPORT.md` §5–§6; `results/bonus/enhancement/test_report.json`.

### 8.6 Negative and failed experiments

- **Class-weighted CE:** `+0.0019` macro-F-PN over the seed-42 baseline, dropped after one seed.
- **Focal loss:** `−0.0021`, dropped after one seed.
- **Layer-wise LR decay:** `−0.0049`, dropped after one seed.
- **Mean pooling:** best-view three-seed mean `+0.0058` over baseline, but last-epoch mean `−0.0072` and Phase F test mean `−0.0067`; no robust gain.
- **Richer head:** best-view three-seed mean `+0.0067`, but held-out seeds 43/44 barely differ from baseline and it was never test-evaluated; the extra capacity did not establish a benefit.
- **Notebook 09 scheduler:** seed-42 validation macro-F-PN `0.7267` vs `0.7401` for the starting run; dropped.
- **Notebook 09 R-Drop:** `0.7305`; below the starting run.
- **Notebook 09 multitask:** `0.7402` vs `0.7401`; effectively no change.
- **Notebook 09 combined (ArSarcasm-v2; FGM + multitask):** `0.7358` vs `0.7426` for FGM alone; dropped.
- **Notebook 09 mean pooling:** `0.7327`; below the starting large-Twitter+emoji run.
- **EM prior adjustment:** lowered every ensemble. Base ensemble F-PN fell from `0.727211` to `0.702353`; FGM winner ensemble from `0.748321` to `0.733439`; diverse ensemble from `0.756127` to `0.727911`. The adjustment is transductive by construction and is descriptive only.
- **Large-model collapse:** the earlier large run collapsed in all three seeds at various points (the saved seed-42 history has macro-F-PN `0.0` for all 10 epochs; the seed-43 and seed-44 histories collapse after their first useful epoch). In the rerun, seed 44 remained stable through epoch 4 and then collapsed at epoch 5. Best-checkpoint selection salvaged a usable checkpoint but cannot recover the lost epochs. Source: `results/bonus/histories/repro_arabertv02_large_collapsed_seed{42,43,44}/history.csv`; notebook 04 cell 17 output (rerun); `results/bonus/enhancement/BONUS_FULL_REPORT.md` §8.

### 8.7 Limitations, deviations, and test-order disclosure

- **Split mismatch:** the frozen validation class counts differ from the paper's; the paper may not have stratified on sentiment, but that remains an inference. Validation metrics are therefore not computed on identical class proportions.
- **Preprocessing deviations:** no Farasa; conventional email/mention placeholder mapping rather than the paper's apparently swapped prose; replacements before whitespace insertion; a narrower whitespace-insertion rule; added tashkeel/tatweel stripping, selective NFKC, slash replacement, and Fitzpatrick-modifier removal. These are documented and applied identically to all models.
- **Training deviations:** seeds were not specified by the paper; the large run added gradient clipping `1.0`; no scheduler, warmup, weight decay, or mixed precision was used in the Phase E configs. Some runs had mixed CPU/GPU hardware: baseline seed 43 trained epochs 1–8 on CPU and 9–10 on GPU after a resume, and baseline seed 42's device was not recorded. The hardware effect is unmeasured.
- **Seed-44 divergence:** in the final large reproduction, seed 44 was stable through epoch 4 (`validation macro-F-PN` `0.6808`, `0.6941`, `0.6881`, `0.6914`) and collapsed at epoch 5: train loss rose from `0.5210` to `0.5526`, validation macro-F-PN fell to `0.0043`, and it stayed between `0.0000` and `0.0128` through epoch 10. Best-checkpoint selection kept epoch 2 (`0.6941`); the last-epoch curve is not used. Source: `notebooks/bonus/04_train_repro_colab.ipynb`, cell 17 output.
- **Validation contamination:** 13 validation texts also occur in the training split, 6 with different labels; 56 duplicate train rows and 40 rows in 20 conflicting-text groups remain. This can make validation slightly optimistic.
- **Small samples and adaptive rules:** most notebook 09 variants have one seed; the Phase E success rule was relaxed after results were visible; candidate choice was post hoc; the strict-SD secondary check labels both finalists `no_reliable_gain`. No claim of a statistically significant general improvement is supported.
- **Test reuse:** Phase F used the ArSarcasm-v2 test set once for each of six runs. Notebook 09 then scored it again for its candidate set and ensembles. Notebook 04's large-model cell also scores test. For ArSAS, the required §5 evaluation used the test set, and notebook 10 scored it again. These are not independent evaluations, and the later scores are exploratory/selection-biased if used to choose a model or headline.
- **Test-order flag:** notebook 04's markdown says "Keep `CONFIRM_TEST = False` until every choice in notebook 09 is final, so these scores cannot steer it." The committed cell now has `CONFIRM_TEST = True`, and cell 21 contains saved test output. The files do not establish that the large test scoring happened after notebook 09's choices were frozen. Treat the large test row as descriptive, not as a clean pre-registered result. Notebook 10's test cell is also `CONFIRM_TEST = True`, and `results/enhancement_arsas/test_report.json` exists; its ArSAS test row is a second use of the ArSAS test set, not an independent estimate.
- **ArSAS screen deviations:** FGM was started on ArSAS and stopped before completion, so it has no result; only a smoke run is saved (`marbert_raw+fgm_seed42_smoke.json`). Stage 2 kept scheduler, mean pooling, multitask, and R-Drop (cell 11); on seed 42, mean pooling (`0.8481` validation macro F1) and R-Drop (`0.8505`) beat the `large_twitter_emoji` starting point (`0.8472`), while multitask (`0.8419`) and scheduler (`0.8397`) did not. The skipped combined run would therefore have merged mean pooling and R-Drop, not FGM and multitask. Early-stopping patience was changed from `4` to `2` during the study; the change affected winner seeds 43 and 44 only. Sources: `notebooks/bonus/10_arsas_enhancement.ipynb`, cells 7 and 11; `results/enhancement_arsas/{base_seed42,base_seed43,base_seed44,large_twitter_emoji_seed42,large_twitter_emoji+mean_seed42,large_twitter_emoji+multitask_seed42,large_twitter_emoji+rdrop_seed42,large_twitter_emoji+rdrop_seed43,large_twitter_emoji+rdrop_seed44}.json`.

### 8.8 ArSAS Enhancement (notebook 10) — separate from ArSarcasm-v2

> **Dataset boundary.** This subsection is **ArSAS only**. Its numbers must not be compared with, or inserted into, the ArSarcasm-v2 tables above. The two datasets have different labels, splits, and class distributions.

- **Goal:** port the notebook 09 enhancement design to the team's ArSAS splits and test whether backbone, preprocessing, and technique changes improve on the team's existing ArSAS AraBERT baseline.
- **Reference baseline:** the team's `AraBERTv0.2-base` ArSAS test result — accuracy `83.35%`, macro F1 `82.03%`, weighted F1 `83.17%` — from `results/evaluation_metrics.json` and §5 above. This is an ArSAS target only; it has no connection to the ArSarcasm-v2 paper rows.
- **Data:** `18,253` cleaned ArSAS tweets, split `14,601` train / `1,826` validation / `1,826` test, stratified `80/10/10` with seed `42`; class proportions are stable at roughly `39.33% Negative`, `37.05% Neutral`, `23.62% Positive`. ArSAS has no sarcasm or dialect labels, so the speech-act label is used as the auxiliary task. Source: `data/processed/arsas_clean.csv`; `data/splits/train.csv`, `val.csv`, `test.csv`; `notebooks/bonus/10_arsas_enhancement.ipynb`, data cells.
- **Method:** staged screen on seed 42, then confirmation on seeds 42/43/44; base config is `aubmindlab/bert-base-arabertv02`, raw text, batch `16`, learning rate `1e-5`, `10` epochs, max length `256`. Stage 1 varies preprocessing (`raw`, `frozen`, `emoji`) and backbone (base, Twitter AraBERT, MARBERTv2, large, large Twitter). Stage 2 screens scheduler, mean pooling, multitask, and R-Drop on the best stage-1 setup; FGM was started but stopped before completion, and the combined mean-pooling + R-Drop run was skipped. The winner is `large_twitter_emoji+rdrop` (large Twitter AraBERT, emoji-preserving preprocessing, CLS pooling, R-Drop), confirmed across seeds and then evaluated on test once. Selection uses **validation macro F1**, not ArSarcasm-v2's macro-F-PN.
- **Decision rule (fixed before running):** the winner is adopted only if its mean validation macro F1 over seeds 43 and 44 is higher than the baseline's mean on the same seeds. The held-out means are `0.8430` for the winner and `0.8323` for the baseline, so the rule adopts the winner. Source: notebook 10 markdown cell 0; `results/enhancement_arsas/base_seed{43,44}.json`; `results/enhancement_arsas/large_twitter_emoji+rdrop_seed{43,44}.json`.

**Validation results (selection only).** Values are three-seed means at each run's best validation checkpoint; `±` is the sample SD in percentage points.

| Run | Seeds | Validation macro F1 | Validation F-PN | Validation accuracy |
|---|---|---:|---:|---:|
| Baseline (`base`) | 42/43/44 | 83.31% ± 0.18 pp | 82.66% ± 0.18 pp | 84.10% ± 0.22 pp |
| Winner (`large_twitter_emoji+rdrop`) | 42/43/44 | 84.55% ± 0.52 pp | 83.92% ± 0.56 pp | 85.40% ± 0.47 pp |

Source: `results/enhancement_arsas/base_seed{42,43,44}.json`; `results/enhancement_arsas/large_twitter_emoji+rdrop_seed{42,43,44}.json`; `notebooks/bonus/10_arsas_enhancement.ipynb`, cell 14 output (three-seed summary).

**Test results.** The test cell is a single guarded pass: it asserts that `results/enhancement_arsas/test_report.json` does not already exist. Ensembles are secondary aggregates, not separately selected models.

| Run | Validation macro F1 | Test accuracy | Test macro F1 | Test F-PN |
|---|---|---:|---:|---:|
| Baseline, seed mean | 83.31% | 83.28% | 82.25% | 81.27% |
| Winner, seed mean | 84.55% | 84.08% | 83.05% | 82.01% |
| Winner ensemble | — | 84.78% | 83.77% | 82.71% |
| Diverse ensemble | — | 84.99% | 84.08% | 83.12% |
| Team AraBERT reference (TensorFlow) | — | 83.35% | 82.03% | 80.74%* |

\* The team row's F-PN is from `results/evaluation_metrics.json` / §5; `test_report.json` stores only accuracy, macro F1, and weighted F1 for that row. Source for the other rows: `results/enhancement_arsas/test_report.json` (`base_seed_mean`, `large_twitter_emoji+rdrop_seed_mean`, `winner_ensemble`, `diverse_ensemble`, `team AraBERT (TensorFlow)`). The winner ensemble averages the three winner seeds. The diverse ensemble averages the three best distinct backbones at seed 42 (large Twitter AraBERT + emoji, MARBERTv2 + emoji, Twitter AraBERT + emoji).

Against the baseline, the winner adds `+1.25` pp validation macro F1 (exact `1.2455` pp; the rounded table columns differ by `1.24`), `+0.80` pp test macro F1, `+0.80` pp test accuracy, and `+0.74` pp test F-PN. The PyTorch baseline reproduces the team's TensorFlow AraBERT test accuracy and macro F1 within `0.07` and `0.22` pp respectively (`83.28%` vs. `83.35%`; `82.25%` vs. `82.03%`). These differences are descriptive: the ArSAS test set had already been used in §5, so the notebook 10 test scores are a second use, not an independent held-out estimate. Source: computed from the saved JSON files named above.

**Deviations disclosed.** FGM was started on ArSAS and stopped before completion, so it has no result; only the smoke run `marbert_raw+fgm_seed42_smoke.json` is saved. The combined run would have merged mean pooling and R-Drop, the two Stage 2 changes that beat the seed-42 starting point, not FGM and multitask (see §8.7). Early-stopping patience was changed from `4` to `2` during the study; the change affected winner seeds 43 and 44 only. The committed notebook keeps only finished runs. Sources: `notebooks/bonus/10_arsas_enhancement.ipynb`, cells 7 and 11; `results/enhancement_arsas/*.json`.
