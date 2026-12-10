# Mizan — Arabic Sentiment Analysis with AraBERT

An end-to-end Deep Learning project for **Arabic Sentiment Analysis** on Twitter data (ArSAS / ArSarcasm-v2), re-implementing and enhancing **AraBERT v0.2** (`aubmindlab/bert-base-arabertv02`) alongside a BiLSTM baseline model and an interactive **Gradio** web application.

---

## Project Structure

```text
mizan-arabert-sentiment1/
├── app/
│   └── app.py                  # Interactive Gradio demo web application
├── assets/                     # Demo UI screenshots and visual assets
├── configs/                    # YAML/JSON training & experiment configurations
├── data/
│   ├── processed/              # Cleaned datasets
│   └── splits/                 # Train / Validation / Test splits
├── notebooks/                  # Training, evaluation, and bonus experiment notebooks
├── report/                     # Final project report and figures
├── results/                    # Evaluation metrics, curves, confusion matrices, and local model dir
├── src/
│   ├── bonus/                  # Modular PyTorch/AraBERT enhancement & multi-seed pipeline
│   ├── data/                   # Data loading, cleaning, and splitting scripts
│   ├── evaluation/             # Evaluation scripts
│   ├── models/                 # Model architectures
│   └── training/               # Training loops
├── requirements.txt            # Core dependencies
└── requirements-bonus.txt      # Bonus experiment dependencies