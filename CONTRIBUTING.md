# Contributing Guidelines

1. **Branching & Pull Requests**
   - Create feature or documentation branches from an up-to-date `main` branch.
   - Keep `main` clean: merge completed work via Pull Requests rather than leaving final notebooks or results on unmerged branches.

2. **Data & Model Artifacts**
   - Do not commit raw datasets (`data/raw/`), model checkpoints (`checkpoints/`, `*.pt`, `*.bin`, `*.safetensors`), or `results/arabert_model/` (excluded via `.gitignore`).
   - Keep `data/splits/` frozen once generated; all model tuning and checkpoint selection must use the validation split only, and the held-out test set must be evaluated once per final model.

3. **Documentation & Reproducibility**
   - Pin or bound critical dependencies in `requirements.txt` and `requirements-bonus.txt` (e.g., `transformers>=4.44,<5` for TensorFlow compatibility).
   - Fix random seeds (`SEED = 42` in the main pipeline) and document any hyperparameter or preprocessing changes relative to the reference paper in `report/report.md`.
