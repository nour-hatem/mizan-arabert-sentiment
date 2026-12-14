# Mizan — Arabic Sentiment Analysis with AraBERT

An end-to-end Deep Learning project for **Arabic Sentiment Analysis** on Twitter data, re-implementing **AraBERT v0.2** (`aubmindlab/bert-base-arabertv02`) from Wadhawan (2021) alongside a unidirectional **`LSTM(64)`** baseline model on the **ArSAS** dataset, plus a **multi-model Gradio** demo app that serves three selectable checkpoints (team AraBERT, ArSAS winner, and ArSarcasm-v2 winner).

---

## Reference Paper & Datasets

- **Paper:** Anshul Wadhawan (2021). *AraBERT and Farasa Segmentation Based Approach For Sarcasm and Sentiment Detection in Arabic Tweets*. Proceedings of the Sixth Arabic Natural Language Processing Workshop (WANLP 2021) / [arXiv:2103.01679](https://arxiv.org/abs/2103.01679).
- **New Dataset (Primary Project Dataset — ArSAS):** Elmadany, A., Mubarak, H., & Magdy, W. (2018), *ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets*. Public Hugging Face dataset: [Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets).
- **Paper Dataset (ArSarcasm-v2):** Abu Farha et al. (2021), WANLP 2021 Shared Task 2. Public repository: [https://github.com/iabufarha/ArSarcasm-v2](https://github.com/iabufarha/ArSarcasm-v2).

---

## Project Structure

```text
mizan-arabert-sentiment/
├── app/
│   ├── app.py                  # Multi-model Gradio demo web application
│   ├── model_registry.py       # Checkpoint registry, exact preprocessing, and loaders
│   └── verify_models.py        # Load and parity checks for every app checkpoint
├── assets/                     # Demo UI screenshots
├── configs/
│   ├── bonus/                  # Bonus experiment YAML configurations
│   └── class_weights.json      # Balanced class weights computed on ArSAS train split
├── data/
│   ├── processed/
│   │   └── arsas_clean.csv     # Cleaned ArSAS dataset (18,253 rows)
│   └── splits/
│       ├── train.csv           # ArSAS training split (14,601 rows)
│       ├── val.csv             # ArSAS validation split (1,826 rows)
│       ├── test.csv            # ArSAS held-out test split (1,826 rows)
│       └── arsarcasm_v2/       # ArSarcasm-v2 splits
├── notebooks/
│   ├── 02_arabert_training.ipynb   # AraBERT v0.2 fine-tuning on ArSAS
│   ├── train_baseline.ipynb        # Unidirectional LSTM(64) baseline training on ArSAS
│   ├── ArSAS_Evaluation.ipynb      # Held-out test evaluation for AraBERT and LSTM baseline
│   └── bonus/                      # Additional experiment notebooks
├── report/
│   └── report.md               # Final project report
├── results/
│   ├── arabert_curves.png      # AraBERT train/validation loss & accuracy curves
│   ├── arabert_history.json    # AraBERT per-epoch history (10 epochs)
│   ├── baseline_curves.png     # LSTM baseline train/validation loss & accuracy curves
│   ├── baseline_history.json   # LSTM baseline per-epoch history (4 epochs, early-stopped)
│   ├── baseline_lstm_model.keras   # Trained unidirectional LSTM(64) baseline weights
│   ├── confusion_matrices.png  # Test confusion matrices for AraBERT and LSTM baseline
│   ├── duplicate_ids.csv       # ArSAS duplicate Tweet ID audit log
│   ├── duplicate_texts.csv     # ArSAS duplicate Tweet text audit log
│   ├── evaluation_metrics.json # Test metrics and classification reports
│   ├── label_conflicts.csv     # Removed conflicting-label ArSAS rows
│   ├── roc_pr_curves.png       # One-vs-rest ROC and Precision-Recall curves
│   ├── test_predictions.csv    # Per-sample test predictions and class probabilities
│   └── bonus/                  # Additional experiment artifacts
├── src/
│   ├── bonus/                  # Modular PyTorch training/evaluation utilities
│   ├── data/
│   │   ├── load_data.py        # Downloads ArSAS from Hugging Face
│   │   ├── clean_data.py       # Removes label conflicts and duplicates
│   │   └── split_data.py       # Creates stratified 80/10/10 splits and class weights
│   ├── evaluation/
│   ├── models/
│   └── training/
├── requirements.txt            # Core dependencies
└── requirements-bonus.txt      # PyTorch experiment dependencies
```

---

## Setup

1. Clone the repository and create a Python virtual environment:

   ```bash
   git clone https://github.com/nour-hatem/mizan-arabert-sentiment.git
   cd mizan-arabert-sentiment
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install all required packages (including `transformers>=4.44,<5`, `tensorflow`, `tf-keras`, `torch`, `datasets`, `scikit-learn`, and `gradio`):

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** `transformers>=4.44,<5` is bounded below `5.0` because `TFAutoModelForSequenceClassification`, used by `notebooks/02_arabert_training.ipynb` and `notebooks/ArSAS_Evaluation.ipynb`, was removed in `transformers>=5`. The app uses the PyTorch `transformers` classes in `app/model_registry.py`. For the PyTorch-only modules under `src/bonus/`, `pip install -r requirements-bonus.txt` can be used instead.

---

## How to Run

### 1. Data Preparation (ArSAS)

The cleaned dataset (`data/processed/arsas_clean.csv`) and splits (`data/splits/{train,val,test}.csv`) are already committed. To regenerate them from scratch from the repository root:

```bash
python src/data/load_data.py
mkdir -p data/raw
mv arsas_raw.csv data/raw/arsas_raw.csv
python src/data/clean_data.py
python src/data/split_data.py
```

### 2. Model Training

- **AraBERT v0.2 (`aubmindlab/bert-base-arabertv02`):** Run `notebooks/02_arabert_training.ipynb` (executed on Kaggle GPU; writes `results/arabert_model/`, `results/arabert_history.json`, and `results/arabert_curves.png`).
- **Baseline (`LSTM(64)`):** Run `notebooks/train_baseline.ipynb` (executed on Kaggle GPU; writes `results/baseline_lstm_model.keras`, `results/baseline_history.json`, and `results/baseline_curves.png`).

### 3. Test-Set Evaluation

Run `notebooks/ArSAS_Evaluation.ipynb` (executed on Google Colab GPU) with `results/baseline_lstm_model.keras`, the saved `results/arabert_model/` files, `data/splits/val.csv`, and `data/splits/test.csv`. This outputs `results/evaluation_metrics.json`, `results/test_predictions.csv`, `results/confusion_matrices.png`, and `results/roc_pr_curves.png`.

### 4. Interactive Gradio Demo App (multi-model)

The app is **multi-model**: choose one of three checkpoints from the **Model** dropdown. Only the selected checkpoint stays in memory, and the app reads saved metrics from tracked result files; it never trains or scores a test set. The weight files are excluded from Git and must be placed as follows from the repository root:

| App entry | Model | Place weights at | Additional files |
|---|---|---|---|
| `ArSAS` | `large_twitter_emoji+rdrop` (seed 42, PyTorch) | `~/mizan-models/arsas/best.pt` | None; config/tokenizer are loaded from `aubmindlab/bert-large-arabertv02-twitter` |
| `ArSarcasm-v2` | `large_twitter_emoji+fgm` (seed 42, PyTorch) | `~/mizan-models/arsarcasm/best.pt` | None; config/tokenizer are loaded from `aubmindlab/bert-large-arabertv02-twitter` |
| `Team AraBERT` | `AraBERTv0.2-base` (TensorFlow) | `results/arabert_model/tf_model.h5` | `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `vocab.txt` in `results/arabert_model/` |

The `results/arabert_model/` directory is excluded from Git via `.gitignore`. The two `.pt` checkpoints are FP16 state dictionaries and are cast to FP32 for CPU inference; the TensorFlow HDF5 file is converted to the matching PyTorch BERT module at load time.

Launch the interface from the repository root:

```bash
python app/app.py
```

Optional: run `python app/verify_models.py` to load all three checkpoints and check them against their saved prediction files.
