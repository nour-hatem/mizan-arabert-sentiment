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
- **Raw Sample Count:** `TODO: raw row count` (not recorded in committed files; `data/raw/arsas_raw.csv` is excluded by `.gitignore` and `src/data/clean_data.py` stdout was not saved).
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
6. **Comparison with Paper Preprocessing:** Wadhawan (2021, Section 3.1) removes HTML line breaks and markup, unwanted characters such as emoticons, characters repeated more than 2 times, and extra spaces; applies Farasa segmentation for select models only; inserts whitespace around non-Arabic digits, English digits/letters, brackets, and between words and numbers; and replaces URLs with `[رابط]`, emails with `[مستخدم]`, and mentions with `[بريد]`. None of those text-cleaning steps were applied to ArSAS (`TODO: reason`).

---

## 4. The Model

### Architecture Block Diagrams

#### A. Paper Re-implementation — `AraBERTv0.2-base` (`TFBertForSequenceClassification`)

Source: `notebooks/02_arabert_training.ipynb` Cell 4 (`model.summary()`) and `results/arabert_model/config.json`. *(Deviation from paper's submitted Subtask 2 model: the paper submitted `AraBERTv0.2-large` after comparing 8 models on validation, whereas we implemented `AraBERTv0.2-base`; `TODO: reason`.)*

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
| Model Variant | 8 compared on val; **`AraBERTv0.2-large`** submitted for Subtask 2 *(also tested `AraBERTv0.2-base` on val)* | **`aubmindlab/bert-base-arabertv02`** (`TFBertForSequenceClassification`) (`TODO: reason`) | `TextVectorization` + `Embedding(128)` + `LSTM(64)` + `Dense(3)` |
| Farasa Segmentation | Select models only (No for `v0.2`) | No | No |
| Text Cleaning | Remove HTML, emoticons, repeats `>2`, extra spaces; insert spaces; URL/email/mention placeholders | Conflict & duplicate row removal only (`TODO: reason`) | Conflict & duplicate row removal only |
| Max Sequence Length | `256` | `256` | `100` |
| Batch Size | `40` (`base`) / `4` (`large`) | **`16`** (`TODO: reason`) | `32` |
| Optimizer | Adam (`epsilon = 1e-8`) | Adam (`epsilon = 1e-8`) | Adam |
| Learning Rate | `1e-5` | `1e-5` | `1e-3` |
| Epochs Planned / Run | `10` / `10` | `10` / `10` | `15` / `4` (EarlyStopping `patience = 3` on `val_loss`) |
| Loss Function | Not specified | `SparseCategoricalCrossentropy(from_logits=True)` | `sparse_categorical_crossentropy` |
| Class Weights | Not specified | `False` (`USE_CLASS_WEIGHTS = False`) | Not used |
| Checkpoint Selection | Not specified | `val_loss` (saved **Epoch 1**) (`TODO: reason`) | `val_loss` (restored **Epoch 1**) |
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
3. **Model Size Deviation (`AraBERTv0.2-base` vs. `AraBERTv0.2-large`):** Whereas the paper submitted `AraBERTv0.2-large` for Subtask 2 test evaluation, our ArSAS implementation fine-tuned `AraBERTv0.2-base` (`135.2M` params). `TODO: reason`.
4. **Batch Size Deviation (`16` vs. `40`):** `notebooks/02_arabert_training.ipynb` used `BATCH_SIZE = 16` instead of the paper's `40`, resulting in `913` optimization steps per epoch on `14,601` training samples instead of `366`. `TODO: reason`.
5. **Omitted Paper Preprocessing:** Unlike Wadhawan (2021, Section 3.1), ArSAS training did not apply HTML/emoticon removal, repeated-character collapsing, spacing insertion, or URL/email/mention placeholder replacement, which also creates a preprocessing mismatch with `app/app.py` (`src.bonus.preprocessing.preprocess_text`) at inference time. `TODO: reason`.
6. **Checkpoint Selection on `val_loss`:** In `notebooks/02_arabert_training.ipynb`, `ModelCheckpoint` monitored `val_loss` and restored Epoch 1 (`val_loss = 0.4094`, `val_accuracy = 0.8352`), even though `val_loss` rose while `val_accuracy` was still improving up to Epoch 4 (`0.8472`, `val_loss = 0.4599`). `TODO: reason`.

---

## 7. What Each Member Did

Based on commits reachable on `main` (`eff293b` to `cf1c157`):

- **Nour Hatem (`nour-hatem`)** (`TODO: full name`): Initialized repository skeleton, `.gitignore`, and `requirements.txt` (`eff293b`, `d376091`), and created/merged `src/bonus/`, `configs/bonus/`, `notebooks/bonus/01`–`08`, `data/splits/arsarcasm_v2/`, and `results/bonus/` via PR #1 (`1408a0e`).
- **`3li7ssan808`** (`TODO: full name`): Implemented ArSAS loading, cleaning, and stratified splitting (`src/data/`, `data/processed/arsas_clean.csv`, `data/splits/`, `configs/class_weights.json`, conflict/duplicate logs; `c823be1`).
- **`Alitarek3102005`** (`TODO: full name`): Fine-tuned `AraBERTv0.2-base` on ArSAS and saved history and curves (`notebooks/02_arabert_training.ipynb`, `results/arabert_history.json`, `results/arabert_curves.png`; `44ab014`).
- **`Abda11ah255`** (`TODO: full name`): Trained the `LSTM(64)` baseline on ArSAS and saved history and curves (`notebooks/train_baseline.ipynb`, `results/baseline_history.json`, `results/baseline_curves.png`; `2b56022`, `3c3647b`; model weights also on unmerged `origin/member3-baseline` `1963a94`).
- **`Zako10`** (`TODO: full name`): Ran ArSAS test-set evaluation and generated metrics, predictions, confusion matrices, and ROC/PR curves (`notebooks/ArSAS_Evaluation.ipynb`, `results/baseline_lstm_model.keras`, `results/evaluation_metrics.json`, `results/test_predictions.csv`, `results/confusion_matrices.png`, `results/roc_pr_curves.png`; `2b9cf3e`).
- **`omargaber` / `Omargabergad`** (`TODO: full name`): Built the Gradio demo app, demo screenshots, and initial `README.md` via PRs #2–#4 (`app/app.py`, `.gitignore`, `README.md`, `assets/demo_*.png`; `fde5410`–`cf1c157`).
