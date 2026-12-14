# Bonus sentiment-enhancement context

Prepared on 2026-12-12 on branch `feat/sentiment-enhancement`, created from
`main` at commit `cf1c157` after confirming that `feat/bonus-experiments`
(`a4d7004`) is an ancestor of `main`. The working tree was clean before the
branch was created.

Scope: this document covers only `src/bonus`, `configs/bonus`,
`notebooks/bonus`, `results/bonus`, and the two ArSarcasm-v2 data folders.
`data/splits/arsarcasm_v2/test.csv` was **not** opened or parsed for this
audit. The raw test file was also not opened. Test numbers quoted below come
from already-committed `results/bonus` artifacts.

---

## 1. File tree and sizes

Sizes are bytes. `__pycache__` is untracked and ignored by Git.

### 1.1 `src/bonus/`

```text
src/bonus/
  15549  aggregate.py
  42118  ASSUMPTIONS.md
   6010  data.py
  13052  eda.py
  15720  enhancement_aggregate.py
   8689  evaluate.py
  21710  final_eval.py
      0  .gitkeep
     73  __init__.py
   7633  model.py
  15437  phase_g_plots.py
  22458  phase_g.py
   8776  preprocessing.py
  11222  screening.py
  25638  train.py
   1291  utils.py
  __pycache__/  (14 .pyc files, 255852 bytes total; untracked/ignored, omitted)
```

Tracked: all files above except `__pycache__`.

### 1.2 `configs/bonus/`

```text
configs/bonus/
    669  enh_class_weighted_ce.yaml
    666  enh_focal_loss.yaml
    682  enh_layerwise_lr_decay.yaml
    655  enh_mean_pooling_seed43.yaml
    655  enh_mean_pooling_seed44.yaml
    655  enh_mean_pooling.yaml
    712  enh_richer_head_seed43.yaml
    712  enh_richer_head_seed44.yaml
    712  enh_richer_head.yaml
      0  .gitkeep
    864  repro_arabertv02_base_seeds.yaml
    666  repro_arabertv02_base.yaml
    234  split.yaml
```

Tracked: all YAML files and `.gitkeep`.

### 1.3 `notebooks/bonus/`

```text
notebooks/bonus/
  147838  01_eda.ipynb
   63746  02_preprocessing_split.ipynb
    1750  03_train_repro.ipynb
  221914  04_train_repro_colab.ipynb
    6636  05_baseline_seeds_colab.ipynb
  130010  06_enhancement_screening_colab.ipynb
   10102  07_enhancement_rerun_colab.ipynb
    5518  08_phase_f_final_evaluation_colab.ipynb
       0  .gitkeep
```

Tracked: all notebooks and `.gitkeep`.

### 1.4 `results/bonus/`

```text
results/bonus/
      0  .gitkeep
   4138  phase_e/phase_e_rerun_summary.csv
   5428  phase_e/phase_e_rerun_summary.md
    788  phase_f/baseline_seed42_metrics.json
  25927  phase_f/baseline_seed42_test_predictions.csv
    763  phase_f/baseline_seed43_metrics.json
  25927  phase_f/baseline_seed43_test_predictions.csv
    790  phase_f/baseline_seed44_metrics.json
  25927  phase_f/baseline_seed44_test_predictions.csv
   3842  phase_f/manifest.json
    789  phase_f/mean_pooling_seed42_metrics.json
  25927  phase_f/mean_pooling_seed42_test_predictions.csv
    788  phase_f/mean_pooling_seed43_metrics.json
  25927  phase_f/mean_pooling_seed43_test_predictions.csv
    775  phase_f/mean_pooling_seed44_metrics.json
  25927  phase_f/mean_pooling_seed44_test_predictions.csv
   3373  phase_f/phase_f_test_summary.csv
   3184  phase_f/phase_f_test_summary.md
    764  phase_g/dialect_groups.csv
 204087  phase_g/figures/confusion_matrices.png
 110892  phase_g/figures/confusion_matrices_summed.png
  72052  phase_g/figures/per_class_f1_test.png
 538144  phase_g/figures/training_validation_curves.png
 346958  phase_g/figures/validation_curves_comparison.png
   1385  phase_g/label_shift.csv
   1481  phase_g/paired_tests.csv
   5605  phase_g/phase_g_tables.md
    659  phase_g/prediction_balance.csv
    433  phase_g/sarcasm_groups.csv
```

Tracked: all files above.

### 1.5 `data/raw/arsarcasm_v2/`

```text
data/raw/arsarcasm_v2/
  585081  testing_data.csv
 2393168  training_data.csv
```

Tracked: **none**. `data/raw/` is ignored by `.gitignore`.

### 1.6 `data/splits/arsarcasm_v2/`

```text
data/splits/arsarcasm_v2/
       0  .gitkeep
  516656  test.csv
 1915374  train.csv
  213803  validation.csv
```

Tracked: `.gitkeep`, `test.csv`, `train.csv`, `validation.csv`. All are in
Git. Other `data/splits` files outside this folder belong to other work and
were not inspected.

### 1.7 Git tracking summary for the two data folders

| File | Tracked by Git | Notes |
|---|---:|---|
| `data/raw/arsarcasm_v2/training_data.csv` | No | `data/raw/` is ignored |
| `data/raw/arsarcasm_v2/testing_data.csv` | No | `data/raw/` is ignored; not opened |
| `data/splits/arsarcasm_v2/train.csv` | Yes | frozen split |
| `data/splits/arsarcasm_v2/validation.csv` | Yes | frozen split |
| `data/splits/arsarcasm_v2/test.csv` | Yes | not opened in this audit |
| `data/splits/arsarcasm_v2/.gitkeep` | Yes | placeholder |

---

## 2. How the training code works

### 2.1 Entry points

Command line:

```bash
python -m src.bonus.train --config configs/bonus/repro_arabertv02_base.yaml
python -m src.bonus.train --config configs/bonus/repro_arabertv02_base.yaml --resume
```

Python API:

- `run_training(...)` is the main trainer. It accepts a YAML path or a config
  dict, optional output/train/validation overrides, epoch and sample limits,
  a device override, a per-call epoch limit, and a `resume` flag.
- `generate_validation_predictions_from_checkpoint(...)` rebuilds a model from
  `checkpoint_best.pt` and writes `validation_predictions.csv`; validation
  data only.
- `run_smoke_checks(...)` runs the CPU smoke workflow on 200 train / 200
  validation rows and exercises resume reproducibility.
- `run_notebook_workflow(..., smoke_mode=True)` is the notebook entry point;
  smoke mode is the safe default.
- `evaluate.evaluate_test_once(...)` and
  `evaluate_test_once_with_predictions(...)` are the explicit held-out test
  paths. They create an exclusive marker before reading the test CSV.
- `final_eval.run_preflight(...)` and `final_eval.run_final_evaluation(...)`
  implement the Phase F hash-guarded, one-attempt test evaluation.
- `aggregate.aggregate_runs(...)` and
  `enhancement_aggregate.aggregate_enhancement_rerun(...)` build validation
  summaries.
- `phase_g.run_phase_g_tables(...)` and `phase_g_plots.run_phase_g_plots(...)`
  build descriptive tables and figures from committed artifacts.

### 2.2 Data loading

`train._read_frame(csv_path, max_samples=None)` reads a CSV with pandas,
requires at least `text` and `label`, keeps only those two columns, casts
`label` to `int`, optionally takes the first `max_samples` rows, and rejects
empty frames. It explicitly raises `ValueError` if the basename is
`test.csv`; the trainer is not allowed to read a file with that name.

`TextDataset` tokenizes one text at a time with
`AutoTokenizer.from_pretrained(model_cfg["name"])`, `truncation=True`,
`max_length=training.max_length` (256), and `padding=False`. Padding is done
per batch in `_collate_batch`, so each batch is padded only to its longest
example. The training `DataLoader` uses `shuffle=True`,
`num_workers=0`, a seeded `torch.Generator`, and the tokenizer collate
function. Validation uses `shuffle=False` and the same batch size.

`evaluate._TextDataset` and `_pad_batch` repeat the same dynamic-padding
pattern. Evaluation creates its own generator seeded with 0 so evaluation
does not consume the training RNG trajectory.

### 2.3 Preprocessing and split

`preprocessing.preprocess_text(text)` is the single cleaning function for
train, validation, and test. It:

1. Converts NaN to `""` and HTML-unescapes text.
2. Removes HTML breaks/tags and normalizes line breaks/tabs to spaces.
3. Replaces URLs, emails, and mentions with `[رابط]`, `[بريد]`, and
   `[مستخدم]`, using private-use sentinels so later steps cannot break them.
4. Normalizes Arabic Presentation Forms with selective NFKC.
5. Removes emoticons and emoji/symbol/invisible/private-use characters,
   tashkeel, tatweel, and Fitzpatrick modifiers.
6. Collapses runs of more than two identical non-digit characters to two.
7. Inserts spaces around Latin runs, Western digit runs, and square brackets.
8. Restores placeholders, replaces `/` with ` - `, and collapses whitespace.

`data.LABEL_TO_ID = {"NEG": 0, "NEU": 1, "POS": 2}` and
`ID_TO_LABEL = {0: "NEG", 1: "NEU", 2: "POS"}` are fixed. The split is
stratified on sentiment only:

```python
train_test_split(
    raw_train,
    test_size=validation_fraction,  # 0.1
    random_state=seed,              # 42
    shuffle=True,
    stratify=labels,
)
```

`configs/bonus/split.yaml` records seed 42, validation fraction 0.1, raw
train/test paths, and output directory `data/splits/arsarcasm_v2`.
`data.save_splits` writes exactly `text,label` as UTF-8 CSV.

### 2.4 Model

`model.build_model(model_name, num_labels, *, architecture, loss,
model_params, loss_params, class_counts)` uses independently registered
factories:

- `sequence_classification` → `AutoModelForSequenceClassification.from_pretrained`
  (the baseline).
- `mean_pooling` → `EncoderHead(richer=False)`: BERT encoder, masked mean
  pooling over `last_hidden_state`, dropout, then a linear classifier.
- `richer_head` → `EncoderHead(richer=True)`: BERT encoder, masked mean
  pooling, dropout, `Linear(hidden, hidden_size)`, activation
  (`relu`/`gelu`/`tanh`), dropout, `Linear(hidden_size, num_labels)`.
- New linear layers are initialized with zero bias and normal weights using
  the encoder's `initializer_range`.
- `layerwise_parameter_groups(model, learning_rate, decay)` creates
  non-overlapping BERT parameter groups with `lr = base_lr * decay**exponent`;
  embeddings get the highest exponent, lower layers decay more. It requires a
  BERT/RoBERTa encoder with `.encoder.layer`.

### 2.5 Loss

- `cross_entropy` → `nn.CrossEntropyLoss()`.
- `class_weighted_ce` → inverse-frequency weights
  `N / (K * n_c)` from training-split class counts, then
  `nn.CrossEntropyLoss(weight=...)`.
- `focal_loss` → multiclass focal loss with
  `-((1 - p_t)**gamma) * log(p_t)` and mean reduction, default `gamma=2.0`,
  no class weights.

### 2.6 Training loop

The frozen baseline configuration is:

- model `aubmindlab/bert-base-arabertv02`, 3 labels,
  `sequence_classification`, cross entropy.
- batch size 40, max length 256, 10 epochs.
- Adam, learning rate `1e-5`, epsilon `1e-8`, weight decay `0.0`.
- `scheduler: null` and `warmup_steps: 0`; the trainer rejects any other
  values.
- `mixed_precision: false` by default.
- default device: CUDA if available, otherwise CPU; explicit override allowed.

Each epoch: shuffle training batches, forward pass, loss, backward, optimizer
step, accumulate example-weighted training loss and training predictions;
then run the full validation split and compute metrics. Validation loss is
also example-weighted. The history row contains prefixed train/validation
aggregate metrics, per-class metrics, losses, and a JSON-encoded confusion
matrix. `history.csv` is rewritten after each epoch.

### 2.7 Metrics

`evaluate.calculate_metrics(labels, predictions)` uses fixed label IDs and
`zero_division=0`:

- accuracy.
- weighted precision, recall, F1, weighted by true-class support.
- per-class precision, recall, F1 for `NEG`, `NEU`, `POS`.
- `macro_f_pn = (F1_POS + F1_NEG) / 2.0`. This is the official-style metric
  used for checkpoint selection and the paper comparison; it ignores `NEU`.
- confusion matrix with rows = true labels and columns = predicted labels in
  `NEG, NEU, POS` order.

`final_eval` also derives three-class `macro_f1 = mean(F1_NEG, F1_NEU,
F1_POS)` for reporting, but it is not used for selection.

### 2.8 Checkpoints and resume

Artifacts in each run directory:

- `checkpoint_best.pt`: written when validation `macro_f_pn` strictly
  improves; ties keep the earlier epoch.
- `checkpoint_last.pt`: epoch commit marker, written after the epoch's
  history and validation predictions have been written.
- `history.csv`: one row per completed epoch.
- `validation_predictions.csv`: zero-based row index, true label ID, and
  predicted label ID for the best epoch.
- `config.json`: config, resolved paths, effective run settings, seed, and Git
  commit hash.

Checkpoint payload: model state, optimizer state, completed epoch, full
history, best macro F-PN, Python/NumPy/Torch/CUDA RNG states, DataLoader
generator state, and AMP scaler state. Writes are atomic: a temporary file in
the same directory is saved and then `os.replace`d.

On resume, the trainer loads `checkpoint_last.pt`, restores model,
optimizer, epoch, history, best score, RNG, loader generator, and scaler,
rewrites `history.csv`, and continues from the next epoch. If `config.json`
exists, the current config snapshot must match it exactly; a mismatch raises
an error. If it does not exist, the trainer warns that the earlier run cannot
be verified and records the current config. `max_epochs_this_call` can limit
how many epochs one call performs.

### 2.9 Seeds and determinism

`utils.set_seed(seed)` sets `PYTHONHASHSEED`, Python `random`, NumPy, Torch,
and all CUDA devices. The trainer calls it before tokenizer/model creation,
requests `torch.use_deterministic_algorithms(True, warn_only=True)`, seeds the
DataLoader generator, and saves/restores RNG and loader states. GPU runs are
not guaranteed bit-identical even with these settings. The split seed and the
training seed are both 42 by default, but they are separate controls.

### 2.10 Key function signatures

```python
# src/bonus/train.py
class TextDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: Any, max_length: int)
    def __len__(self) -> int
    def __getitem__(self, index: int) -> dict[str, Any]

def run_training(
    config: dict[str, Any] | str | Path,
    *,
    output_dir: str | Path | None = None,
    train_csv: str | Path | None = None,
    validation_csv: str | Path | None = None,
    max_train_samples: int | None = None,
    max_validation_samples: int | None = None,
    epochs: int | None = None,
    device: str | None = None,
    max_epochs_this_call: int | None = None,
    resume: bool = False,
) -> pd.DataFrame

def generate_validation_predictions_from_checkpoint(
    config: dict[str, Any] | str | Path = "configs/bonus/repro_arabertv02_base.yaml",
    *,
    output_dir: str | Path | None = None,
    output_csv: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]

def run_smoke_checks(config_path: str | Path, output_root: str | Path) -> dict[str, Any]
def run_notebook_workflow(
    config_path: str | Path = "configs/bonus/repro_arabertv02_base.yaml",
    *,
    smoke_mode: bool = True,
) -> Any
def main() -> None

# src/bonus/data.py
def load_config(path: str | Path) -> dict[str, Any]
def map_sentiment_labels(frame: pd.DataFrame, label_column: str = "sentiment") -> pd.Series
def to_text_label_frame(frame: pd.DataFrame) -> pd.DataFrame
def split_train_validation(
    raw_train: pd.DataFrame,
    seed: int,
    validation_fraction: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]
def build_splits(
    raw_train_path: str | Path,
    raw_test_path: str | Path,
    seed: int,
    validation_fraction: float = 0.1,
) -> dict[str, pd.DataFrame]
def save_splits(splits: dict[str, pd.DataFrame], output_dir: str | Path) -> dict[str, Path]

# src/bonus/preprocessing.py
def preprocess_text(text: str) -> str
def sanity_check_table() -> pd.DataFrame

# src/bonus/model.py
def build_model(
    model_name: str,
    num_labels: int,
    *,
    architecture: str = "sequence_classification",
    loss: str = "cross_entropy",
    model_params: dict[str, object] | None = None,
    loss_params: dict[str, object] | None = None,
    class_counts: Sequence[int] | None = None,
) -> ModelBundle
def layerwise_parameter_groups(model: nn.Module, learning_rate: float, decay: float)

# src/bonus/evaluate.py
def calculate_metrics(
    labels: list[int] | np.ndarray,
    predictions: list[int] | np.ndarray,
) -> dict[str, Any]
def evaluate_model_on_csv(
    model: torch.nn.Module,
    tokenizer: Any,
    csv_path: str | Path,
    *,
    batch_size: int,
    max_length: int,
    device: str | torch.device,
) -> dict[str, Any]
def evaluate_model_on_csv_with_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    csv_path: str | Path,
    *,
    batch_size: int,
    max_length: int,
    device: str | torch.device,
    max_samples: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]
def evaluate_test_once(
    model: torch.nn.Module,
    tokenizer: Any,
    test_csv: str | Path,
    run_dir: str | Path,
    *,
    batch_size: int,
    max_length: int,
    device: str | torch.device,
) -> dict[str, Any]
def evaluate_test_once_with_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    test_csv: str | Path,
    run_dir: str | Path,
    *,
    batch_size: int,
    max_length: int,
    device: str | torch.device,
) -> tuple[dict[str, Any], pd.DataFrame]

# src/bonus/utils.py
def set_seed(seed: int) -> None
def capture_rng_state() -> dict[str, Any]
def restore_rng_state(state: dict[str, Any]) -> None

# src/bonus/final_eval.py
def run_preflight(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_f",
) -> dict[str, Any]
def run_final_evaluation(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_f",
) -> dict[str, Any]

# src/bonus/aggregate.py
def aggregate_runs(
    output_dirs: dict[int, str | Path],
    *,
    summary_csv: str | Path,
    summary_markdown: str | Path,
) -> dict[str, Any]

# src/bonus/enhancement_aggregate.py
def aggregate_enhancement_rerun(
    *,
    summary_csv: str | Path = "checkpoints/bonus/phase_e_rerun_summary.csv",
    summary_markdown: str | Path = "checkpoints/bonus/phase_e_rerun_summary.md",
) -> dict[str, Any]

# src/bonus/phase_g.py
def run_phase_g_tables(
    project_root: str | Path,
    output_dir: str | Path = "results/bonus/phase_g",
) -> dict[str, str]

# src/bonus/phase_g_plots.py
def run_phase_g_plots(project_root, output_dir=None) -> list[Path]
```

---

## 3. How the notebooks run on Colab

### 3.1 Common pattern

The Colab notebooks do **not** clone the repository or download the data.
They assume the project has already been synced/uploaded to Google Drive at:

```text
/content/drive/MyDrive/mizan-arabert-sentiment
```

They mount Drive with:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then they `os.chdir(project_root)` and insert the project root into
`sys.path`, so `from src.bonus...` works. The tracked `data/splits` CSVs come
with the repository. Raw data under `data/raw` is not tracked, so a fresh
clone only has the split files, not the raw CSVs. Checkpoints are not tracked
either; on Colab they live under the Drive project directory
`checkpoints/bonus/...`, which preserves them across runtime restarts.

Dependencies are installed with:

```python
%pip install -q -r requirements-bonus.txt
```

`requirements-bonus.txt` is **unpinned**:

```text
torch
transformers
pandas
scikit-learn
numpy
pyyaml
```

`requirements.txt` is also unpinned and additionally lists `datasets`,
`matplotlib`, `seaborn`, `gradio`. No notebook output records exact resolved
versions (the pip cells have no captured output). Notebook metadata shows
Colab GPU runtimes for `04`, `06`, and `07` (`gpuType: T4`); `05` and `08`
declare Python 3 but no GPU type; local notebooks `01`–`03` record Python
3.14.10 in their metadata. Therefore exact Colab package versions are **not
recorded** and must be captured in any new run.

Checkpoint/output paths used by the notebooks:

- Baseline seed 42: `checkpoints/bonus/repro_arabertv02_base`
- Baseline seeds 43/44: `checkpoints/bonus/repro_arabertv02_base_seed43`,
  `..._seed44`
- Mean pooling: `checkpoints/bonus/enh_mean_pooling_seed42`,
  `..._seed43`, `..._seed44`
- Richer head: `checkpoints/bonus/enh_richer_head_seed42`,
  `..._seed43`, `..._seed44`
- Other screening candidates: `checkpoints/bonus/enh_<candidate>_seed42`
- Smoke: `checkpoints/bonus/repro_arabertv02_base/smoke` or
  `checkpoints/bonus/enh_smoke/<candidate>`
- Phase E summary: `checkpoints/bonus/phase_e_rerun_summary.{csv,md}`
- Phase F outputs: `results/bonus/phase_f/`
- Phase G outputs: `results/bonus/phase_g/`

### 3.2 `01_eda.ipynb` — 21 cells

Raw-data EDA, not Colab-specific. It walks upward from the current directory
until it finds `data/raw`.

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Title, paper reference, raw-data-only warning. |
| 1 | code | Find repo root, import `bonus.eda`, set pandas display options. |
| 2 | markdown | Section 1: load both raw files. |
| 3 | code | `eda.load_split` on raw train/test, print shapes/columns/head. |
| 4 | markdown | Section 2: check whether test sentiment labels are real. |
| 5 | code | `check_sentiment_labels` for train/test; held-out warning for test. |
| 6 | markdown | Section 3: sentiment distribution. |
| 7 | code | Sentiment counts/percentages, POS share, bar chart. |
| 8 | markdown | Section 4: character and whitespace-token lengths. |
| 9 | code | `text_lengths`, describe/quantiles, length histograms. |
| 10 | markdown | Section 5: 256-token limit. |
| 11 | code | Load AraBERT tokenizer; `tokenizer_lengths`; summarize max 256. |
| 12 | markdown | Explain tokens-per-word and URL/mention/hashtag effects. |
| 13 | code | `marker_breakdown` per split. |
| 14 | markdown | Section 6: duplicates, missing values, train/test overlap. |
| 15 | code | `duplicate_summary`, `missing_summary`, exact and normalized overlap. |
| 16 | markdown | Conflicting sentiment labels among repeated training tweets. |
| 17 | code | `conflicting_sentiment_duplicates` on train; print examples. |
| 18 | markdown | Section 7: dialect distribution. |
| 19 | code | `dialect_distribution` train/test, bar chart. |
| 20 | markdown | Summary: row counts, label shift, token limit, duplicates, overlap. |

### 3.3 `02_preprocessing_split.ipynb` — 23 cells

Preprocessing and split creation, not Colab-specific.

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Title; frozen preprocessing and 90:10 split; test labels unused. |
| 1 | code | Find repo root; import `bonus.data`, `eda`, `preprocessing`, `utils`. |
| 2 | markdown | Section 1: preprocessing sanity checks. |
| 3 | code | `sanity_check_table`; asserts all expected before/after examples. |
| 4 | markdown | Section 2: load split config and build split. |
| 5 | code | Load `configs/bonus/split.yaml`, `set_seed(42)`, `build_splits`. |
| 6 | markdown | Fixed label mapping. |
| 7 | code | `label_mapping_table`. |
| 8 | markdown | Split sizes and class counts vs paper. |
| 9 | code | `class_count_table`, `compare_to_paper`. |
| 10 | markdown | Section 3: save preprocessed splits. |
| 11 | code | `save_splits`; print paths and saved columns. |
| 12 | markdown | Section 4: token statistics before/after preprocessing. |
| 13 | code | Load tokenizer; `token_statistics` for raw/processed train/test. |
| 14 | markdown | Did the train/test tokens-per-word gap shrink? |
| 15 | code | Compute before/after gap and whether it shrank. |
| 16 | markdown | Section 5: marker breakdown before/after. |
| 17 | code | Recompute URL/mention/hashtag breakdown for all stages. |
| 18 | markdown | Section 6: final `[UNK]` audit. |
| 19 | code | Recorded pre-pass UNK counts vs current train/validation UNK summary. |
| 20 | markdown | Characters that still tokenize alone as `[UNK]`. |
| 21 | code | Count such characters; show top 15 with codepoint/name. |
| 22 | markdown | Summary: 29/29 checks, split counts, class counts, duplicates, token limits, `[UNK]`, test isolation. |

### 3.4 `03_train_repro.ipynb` — 2 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Smoke workflow description: 200 train/200 validation rows, two same-seed runs, resume to epoch 2, no test evaluation. |
| 1 | code | `run_notebook_workflow(smoke_mode=True)` from repo root. |

### 3.5 `04_train_repro_colab.ipynb` — 15 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Colab workflow: check project, run smoke checks, regenerate seed-42 validation predictions; full training disabled. |
| 1 | code | Mount Drive. |
| 2 | code | Mount Drive again; set `project_root` to Drive path; `chdir`; add to `sys.path`. |
| 3 | code | `%pip install -q -r requirements-bonus.txt`. |
| 4 | code | Check `.git`, HEAD commit, train/validation split files, seed-42 run directory contents; import `generate_validation_predictions_from_checkpoint`. |
| 5 | markdown | Smoke checks section. |
| 6 | code | `run_notebook_workflow(smoke_mode=True)`; display results. |
| 7 | markdown | Seed-42 validation predictions section. |
| 8 | code | If `checkpoint_best.pt` exists, regenerate validation predictions and display metrics/head. |
| 9 | markdown | Optional full training warning. |
| 10 | code | Set `RUN_TRAINING=False`, `RESUME=True`. |
| 11 | code | If enabled, start/resume with guards against overwriting an existing run. |
| 12 | markdown | History summary section. |
| 13 | code | Read `history.csv`; show selected metrics and best validation macro F-PN epoch. |
| 14 | code | Empty cell. |

### 3.6 `05_baseline_seeds_colab.ipynb` — 7 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Three-seed baseline: seed 42 verification only, seeds 43/44 train/resume. |
| 1 | code | Mount Drive; set project root; `chdir`; add to path; import pandas/torch. |
| 2 | code | `%pip install -q -r requirements-bonus.txt`. |
| 3 | code | Load three-seed config; verify seed-42 history has epochs 1–10 and both checkpoints; define output dirs; switches for seeds 43/44. |
| 4 | code | `aggregate.run_self_test()`. |
| 5 | code | Loop seeds 43/44: skip complete runs; otherwise write a temporary per-seed YAML under `/content/`, require CUDA, and call `run_training(..., device='cuda', resume=...)`. |
| 6 | code | If all three histories exist, `aggregate_runs` to write the seed summary CSV/Markdown. |

### 3.7 `06_enhancement_screening_colab.ipynb` — 8 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Phase E validation-only screening with seed 42. |
| 1 | code | Mount Drive; set project root; `chdir`; add to path; import pandas/yaml/torch. |
| 2 | code | `%pip install -q -r requirements-bonus.txt`. |
| 3 | code | Import screening helpers; run baseline-equivalence, candidate-config, loss/init, and tiny-model checks. |
| 4 | markdown | Optional smoke runs section. |
| 5 | code | Optional smoke runs on 200 train/200 validation rows in separate `enh_smoke` directories. |
| 6 | markdown | Seed-42 screening runs; failures are printed and the loop continues. |
| 7 | code | Loop candidates with `RUN_CANDIDATES` (only `layerwise_lr_decay` enabled by default); skip complete runs; resume from `checkpoint_last.pt`; call `run_training`; then `screen_candidates()` if baseline history and Phase D summary exist. |

### 3.8 `07_enhancement_rerun_colab.ipynb` — 8 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Phase E rerun for `richer_head` and `mean_pooling` on seeds 43/44; validation only. |
| 1 | code | Mount Drive; verify project root; `chdir`; add to path. |
| 2 | code | Device override (`cuda` by default); `nvidia-smi` check. |
| 3 | markdown | Run four experiments; completion requires epochs 1–10 and `checkpoint_last.pt`. |
| 4 | code | Loop four configs; skip complete; refuse inconsistent partial state; resume; compare recorded device to current device; call `run_training`; print completion/device table. |
| 5 | markdown | Validation-only report section. |
| 6 | code | `aggregate_enhancement_rerun()`; display report. |
| 7 | code | Empty cell. |

### 3.9 `08_phase_f_final_evaluation_colab.ipynb` — 9 cells

| Cell | Type | Summary |
|---:|---|---|
| 0 | markdown | Two-stage final test evaluation; warnings: no `git pull` between stages, never rerun evaluation, review manifest first. |
| 1 | code | Mount Drive; set project root; `chdir`; add to path; print Git commit and `git status --short`. |
| 2 | code | CUDA check; `ALLOW_CPU=False`; raise if CUDA unavailable. |
| 3 | markdown | Stage 1: preflight. |
| 4 | code | `run_preflight(project_root)`; print per-run checks; print manifest path/device. |
| 5 | markdown | STOP: download and review `results/bonus/phase_f/manifest.json`; do not pull between stages. |
| 6 | markdown | Stage 2: single test evaluation. |
| 7 | code | `CONFIRM_RUN_TEST=False` guard; after manual review set True once; `run_final_evaluation(project_root)`. |
| 8 | code | Print `phase_f_test_summary.md` and list Phase F files. |

---

## 4. All config files (full content)

### `configs/bonus/split.yaml`

```yaml
# Data preparation settings for the ArSarcasm-v2 bonus work.
seed: 42
validation_fraction: 0.1
train_file: data/raw/arsarcasm_v2/training_data.csv
test_file: data/raw/arsarcasm_v2/testing_data.csv
output_dir: data/splits/arsarcasm_v2
```

### `configs/bonus/repro_arabertv02_base.yaml`

```yaml
# Reproduction baseline for the AraBERT v02 sentiment experiment.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: sequence_classification
  loss: cross_entropy

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/repro_arabertv02_base
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/repro_arabertv02_base_seeds.yaml`

```yaml
# Three-seed reproduction of the frozen AraBERT v02 baseline.
# All model, data, and training values match repro_arabertv02_base.yaml.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: sequence_classification
  loss: cross_entropy

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  seeds: [42, 43, 44]
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/repro_arabertv02_base
  output_dirs:
    42: checkpoints/bonus/repro_arabertv02_base
    43: checkpoints/bonus/repro_arabertv02_base_seed43
    44: checkpoints/bonus/repro_arabertv02_base_seed44
```

### `configs/bonus/enh_mean_pooling.yaml`

```yaml
# Phase E: masked mean pooling only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: mean_pooling
  loss: cross_entropy
  params:
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_mean_pooling_seed42
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_mean_pooling_seed43.yaml`

```yaml
# Phase E: masked mean pooling only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: mean_pooling
  loss: cross_entropy
  params:
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 43
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_mean_pooling_seed43
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_mean_pooling_seed44.yaml`

```yaml
# Phase E: masked mean pooling only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: mean_pooling
  loss: cross_entropy
  params:
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 44
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_mean_pooling_seed44
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_richer_head.yaml`

```yaml
# Phase E: one-hidden-layer classification head only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: richer_head
  loss: cross_entropy
  params:
    hidden_size: 256
    activation: relu
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_richer_head_seed42
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_richer_head_seed43.yaml`

```yaml
# Phase E: one-hidden-layer classification head only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: richer_head
  loss: cross_entropy
  params:
    hidden_size: 256
    activation: relu
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 43
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_richer_head_seed43
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_richer_head_seed44.yaml`

```yaml
# Phase E: one-hidden-layer classification head only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: richer_head
  loss: cross_entropy
  params:
    hidden_size: 256
    activation: relu
    dropout: 0.1

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 44
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_richer_head_seed44
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_class_weighted_ce.yaml`

```yaml
# Phase E: inverse-frequency weighted cross entropy only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: sequence_classification
  loss: class_weighted_ce

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_class_weighted_ce_seed42
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_focal_loss.yaml`

```yaml
# Phase E: unweighted focal loss only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: sequence_classification
  loss: focal_loss
  loss_params:
    gamma: 2.0

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_focal_loss_seed42
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

### `configs/bonus/enh_layerwise_lr_decay.yaml`

```yaml
# Phase E: layer-wise learning-rate decay only.
model:
  name: aubmindlab/bert-base-arabertv02
  num_labels: 3
  architecture: sequence_classification
  loss: cross_entropy

data:
  train_file: data/splits/arsarcasm_v2/train.csv
  validation_file: data/splits/arsarcasm_v2/validation.csv

training:
  seed: 42
  batch_size: 40
  max_length: 256
  epochs: 10
  mixed_precision: false
  layerwise_lr_decay: 0.9
  optimizer:
    name: Adam
    learning_rate: 0.00001
    epsilon: 0.00000001
    weight_decay: 0.0
  scheduler: null
  warmup_steps: 0

paths:
  output_dir: checkpoints/bonus/enh_layerwise_lr_decay_seed42
  smoke_output_dir: checkpoints/bonus/repro_arabertv02_base/smoke
```

---

## 5. Previous validation and test results

Source: `results/bonus/phase_e/phase_e_rerun_summary.csv` and
`results/bonus/phase_f/phase_f_test_summary.csv`. “Best” is the earliest epoch
with maximum validation macro F-PN; “last” is epoch 10.

### 5.1 Validation, best view (primary)

| Method | Seed | Best epoch | Accuracy | Weighted F1 | Macro F-PN |
|---|---:|---:|---:|---:|---:|
| baseline | 42 | 10 | 0.743426 | 0.743152 | 0.710815 |
| baseline | 43 | 4 | 0.739442 | 0.739086 | 0.697765 |
| baseline | 44 | 2 | 0.752191 | 0.752530 | 0.717223 |
| mean_pooling | 42 | 3 | 0.749801 | 0.750330 | 0.720893 |
| mean_pooling | 43 | 4 | 0.741036 | 0.740309 | 0.699941 |
| mean_pooling | 44 | 2 | 0.755378 | 0.756636 | 0.722222 |
| richer_head | 42 | 3 | 0.751394 | 0.752316 | 0.728032 |
| richer_head | 43 | 4 | 0.741833 | 0.741740 | 0.706762 |
| richer_head | 44 | 8 | 0.741833 | 0.743041 | 0.711170 |
| baseline | mean | — | 0.745020 | 0.744923 | 0.708601 |
| baseline | std | — | 0.006522 | 0.006895 | 0.009916 |
| mean_pooling | mean | — | 0.748738 | 0.749092 | 0.714352 |
| mean_pooling | std | — | 0.007230 | 0.008233 | 0.012498 |
| richer_head | mean | — | 0.745020 | 0.745699 | 0.715321 |
| richer_head | std | — | 0.005520 | 0.005767 | 0.011226 |

### 5.2 Validation, last view (secondary)

| Method | Seed | Epoch | Macro F-PN |
|---|---:|---:|---:|
| baseline | 42 | 10 | 0.710815 |
| baseline | 43 | 10 | 0.694308 |
| baseline | 44 | 10 | 0.703597 |
| mean_pooling | 42 | 10 | 0.694416 |
| mean_pooling | 43 | 10 | 0.694949 |
| mean_pooling | 44 | 10 | 0.688545 |
| richer_head | 42 | 10 | 0.702654 |
| richer_head | 43 | 10 | 0.699216 |
| richer_head | 44 | 10 | 0.695878 |
| baseline | mean | — | 0.702907 |
| baseline | std | — | 0.008275 |
| mean_pooling | mean | — | 0.692636 |
| mean_pooling | std | — | 0.003553 |
| richer_head | mean | — | 0.699249 |
| richer_head | std | — | 0.003388 |

### 5.3 Test, six fixed Phase F runs

`richer_head` and the dropped candidates were never evaluated on test.

| Method | Seed | Accuracy | Weighted F1 | Macro F-PN | Three-class macro F1 |
|---|---:|---:|---:|---:|---:|
| baseline | 42 | 0.683667 | 0.678247 | 0.703034 | 0.628981 |
| baseline | 43 | 0.682000 | 0.681177 | 0.706390 | 0.639636 |
| baseline | 44 | 0.688333 | 0.684788 | 0.713046 | 0.642680 |
| mean_pooling | 42 | 0.691667 | 0.689920 | 0.717495 | 0.650676 |
| mean_pooling | 43 | 0.650333 | 0.657673 | 0.674065 | 0.624474 |
| mean_pooling | 44 | 0.686667 | 0.682277 | 0.710763 | 0.640104 |
| baseline | mean | 0.684667 | 0.681404 | 0.707490 | 0.637099 |
| baseline | std | 0.003283 | 0.003276 | 0.005096 | 0.007194 |
| mean_pooling | mean | 0.676222 | 0.676623 | 0.700775 | 0.638418 |
| mean_pooling | std | 0.022559 | 0.016850 | 0.023375 | 0.013182 |

### 5.4 Phase G reading

- Paired test comparison, `mean_pooling` minus baseline: seed 42 macro F-PN
  +0.014461, seed 43 −0.032325, seed 44 −0.002283; mean −0.006716 with 95%
  bootstrap interval [−0.013595, +0.000350].
- Exact McNemar raw p-values: seed 42 0.187, seed 43 1.07e−6, seed 44 0.777.
  The sign flips across seeds; seed 43 drives the mean.
- Test label shift: observed test accuracy is 0.0572–0.0745 below the
  accuracy expected from the best-epoch validation confusion matrix rescaled
  to the test class counts. The test set is much more NEG-heavy and much less
  NEU-heavy than validation.
- Group results are point estimates averaged over seeds. Dialect groups under
  100 rows (`levant`, `magreb`) are flagged unreliable. Sarcasm=True is about
  821 of 3,000 test rows and has much lower macro F-PN than Sarcasm=False.
- No Phase G result changes the candidate, checkpoints, or success rule.

---

## 6. Train and validation data audit

Method note: the saved split files contain only `text,label`. Sarcasm and
dialect are not stored there. To report them, the frozen split was reproduced
with `src/bonus/data.py` (`split.yaml`: seed 42, validation fraction 0.1,
stratified on sentiment) and the reproduced `text,label` frames were checked
to be exactly equal to `data/splits/arsarcasm_v2/train.csv` and
`validation.csv` before joining the raw metadata. The raw training file was
read for this audit; the raw test file and `test.csv` were not opened.

### 6.1 Columns and row counts

| File | Columns | Rows | Missing |
|---|---|---:|---|
| `train.csv` | `text`, `label` | 11,293 | 0 |
| `validation.csv` | `text`, `label` | 1,255 | 0 |

The raw training file has columns `tweet`, `sarcasm`, `sentiment`, `dialect`
and 12,548 rows; the split totals match 12,548. The split CSV label IDs are
`NEG=0`, `NEU=1`, `POS=2`.

### 6.2 Sentiment distribution

| Split | NEG (0) | NEU (1) | POS (2) | Total |
|---|---:|---:|---:|---:|
| train | 4,159 (36.828%) | 5,172 (45.798%) | 1,962 (17.374%) | 11,293 |
| validation | 462 (36.813%) | 575 (45.817%) | 218 (17.371%) | 1,255 |

### 6.3 Sarcasm distribution

| Split | False | True | Total |
|---|---:|---:|---:|
| train | 9,324 (82.564%) | 1,969 (17.436%) | 11,293 |
| validation | 1,056 (84.143%) | 199 (15.857%) | 1,255 |

### 6.4 Dialect distribution

| Split | msa | egypt | gulf | levant | magreb | Total |
|---|---:|---:|---:|---:|---:|---:|
| train | 7,710 (68.272%) | 2,403 (21.279%) | 582 (5.154%) | 559 (4.950%) | 39 (0.345%) | 11,293 |
| validation | 852 (67.888%) | 272 (21.673%) | 62 (4.940%) | 65 (5.179%) | 4 (0.319%) | 1,255 |

### 6.5 Whitespace-token length percentiles

Computed on the preprocessed `text` column with `str.split()` (no arguments),
i.e. whitespace tokens, not AraBERT subwords. Percentiles use NumPy’s linear
interpolation.

| Split | n | Mean | Std | Min | p1 | p5 | p25 | p50 | p75 | p90 | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 11,293 | 15.717 | 6.962 | 1 | 2 | 5 | 11 | 16 | 20 | 24 | 26 | 36 | 65 |
| validation | 1,255 | 15.875 | 7.008 | 1 | 2 | 5 | 11 | 16 | 21 | 24 | 26 | 32 | 65 |

No whitespace-token length is close to the 256-token model limit. The EDA
notebook reports the maximum AraBERT token length as 152 for train, also well
below 256.

### 6.6 Duplicates and conflicting labels

Exact string equality on the preprocessed split text.

| Split | Rows | Unique texts | Duplicate rows | Conflicting texts | Rows in conflicts |
|---|---:|---:|---:|---:|---:|
| train | 11,293 | 11,237 | 56 | 20 | 40 |
| validation | 1,255 | 1,255 | 0 | 0 | 0 |

The raw training portion has 49 duplicate `tweet` rows; preprocessing raises
the duplicate count to 56 because cleaning maps some distinct raw strings to
the same text. `ASSUMPTIONS.md` records 25 repeated training tweets with
conflicting sentiment labels covering 50 rows in the full raw training file.
After the split, 20 conflicting texts (40 rows) remain in train and
validation has none; the other 5 conflicts were split across train and
validation (inference from the counts and the fact that validation has no
duplicate texts).

### 6.7 Train/validation overlap

| Check | Value |
|---|---:|
| Unique validation texts also in train | 13 |
| Share of validation unique texts | 1.036% |
| Validation rows whose text appears in train | 13 |
| Shared texts with different train/validation labels | 6 |

Example conflicting overlaps include texts beginning with `" RT [مستخدم] :`
and a `"تصويت مصر...` text; the labels differ between splits. This overlap is
small but is a real leakage/contamination risk for validation-based
selection.

---

## 7. Relevant `ASSUMPTIONS.md` points and experiment risks

The full file is `src/bonus/ASSUMPTIONS.md`. The points most relevant to a new
sentiment-enhancement phase are:

### 7.1 Frozen decisions

- **Preprocessing is frozen.** `preprocess_text` is the only cleaning
  function and is applied identically to train, validation, and test. It
  includes paper steps plus documented deviations: no Farasa, selective
  whitespace insertion, tashkeel/tatweel stripping, Fitzpatrick removal,
  selective NFKC on Arabic Presentation Forms, and slash replacement.
- **The split is frozen.** Seed 42, 90:10, stratified on sentiment only.
  Train 11,293 / validation 1,255, matching the paper totals. The paper’s
  validation class counts differ by about 20–25 rows, suggesting (inference,
  not fact) that the paper did not stratify on sentiment.
- **Duplicates are kept.** No rows are dropped, deduplicated, or relabelled.
  The 25 raw conflicting tweets and all duplicates remain. The split can put
  conflicting copies on both sides.
- **Label IDs are fixed.** `NEG=0`, `NEU=1`, `POS=2`.
- **Test isolation is mandatory.** Test labels are real held-out gold. They
  were never used for training, tuning, or model selection. The trainer
  accepts only train/validation paths and rejects a file named `test.csv`.
  Test evaluation is a separate one-attempt function guarded by an exclusive
  marker created before reading the CSV.
- **Checkpoints and config snapshots.** The last checkpoint is the canonical
  resume state. The best checkpoint is selected by strict improvement in
  validation macro F-PN; ties keep the earlier epoch. Resume requires a
  matching `config.json` where one exists.
- **Metric definition.** Macro F-PN is `(F1_POS + F1_NEG) / 2`; it ignores
  NEU. Accuracy and weighted F1 are reported alongside it. Confusion matrix
  rows are true labels and columns predicted labels in NEG, NEU, POS order.

### 7.2 Historical results and post-hoc choices

- Phase E initially screened five candidates on seed 42. `class_weighted_ce`,
  `focal_loss`, and `layerwise_lr_decay` were dropped after single-seed
  screening; their best F-PN gains over the seed-42 baseline were +0.0019,
  −0.0021, and −0.0049.
- `mean_pooling` and `richer_head` were rerun on seeds 43/44. The primary
  success rule was changed on 2026-12-02, **after** the results were known,
  from a strict standard-deviation rule to “three-seed mean macro F-PN is
  strictly higher than the baseline mean.” The strict SD and majority checks
  remain as secondary labels (`no_reliable_gain` for both candidates).
- `mean_pooling` was chosen as the Phase F candidate using only seeds 43/44:
  mean best-view macro F-PN `mean_pooling` 0.7111, `richer_head` 0.7090,
  baseline 0.7075. The difference is within noise and the choice was made
  after seeing the numbers.
- Seed 42 was used to pick the two candidates, so including it in their
  three-seed means is optimistic. Use held-out seeds for honest comparison.
- Phase F test results did not confirm the validation advantage of
  `mean_pooling`; its three-seed test macro F-PN is lower than baseline, with
  seed 43 as a low outlier. All differences are comparable to seed noise, and
  no significance claim is made.

### 7.3 Things that could break or bias a new experiment

| Risk | Why it matters | Practical implication |
|---|---|---|
| Reusing the test set for selection | Test was already evaluated once for six fixed Phase F runs. Repeated test looks turn it into a tuning set and invalidate the “held-out” claim. | Select and tune on validation only. If a final test comparison is needed, freeze the candidate and evaluate once, with a new documented protocol. |
| Train/validation overlap and duplicates | 13 validation texts appear in train; 6 have different labels. 20 train texts have conflicting labels. A stronger model can memorize these and inflate validation. | Report validation with this caveat. A deduplicated/grouped split would be cleaner but breaks comparability with the frozen baseline; if used, rerun the baseline on the same split. |
| Validation/test label shift | Validation is NEU-heavy; test is NEG-heavy and NEU-light (Phase G). Validation macro F-PN may not transfer. | Do not over-optimize one validation number. Report per-class and prediction balance. Consider class-balanced or shift-robust evaluation as a diagnostic, not as test tuning. |
| Small validation and seed variance | Validation n=1,255; test n=3,000. Baseline validation macro F-PN SD is ~0.0099 and test SD ~0.0051; `mean_pooling` test SD is ~0.0234. | Treat differences below roughly one seed SD as noise. Use multiple seeds and paired comparisons; report uncertainty. |
| Post-hoc rule changes and candidate selection | Phase E rule changed after results; candidate chosen after seeing seeds 43/44. | Pre-register the new success rule and candidate set before running. Avoid selecting on the same seeds used to report. |
| Non-uniform hardware | Baseline seed 43 ran epochs 1–8 on CPU and 9–10 on GPU; baseline seed 42 device unrecorded; candidate runs on T4. `mean_pooling` seed 43 is a test outlier. | Record device, precision, package versions, and commit per run. Use one device/precision for all new runs; do not resume across devices if avoidable. |
| Raw data and checkpoints are not tracked | Fresh clones have `data/splits` but not `data/raw` or `checkpoints/`. The Phase F checkpoints exist only on Drive. | Plan data/checkpoint availability explicitly. Do not assume the repo contains raw CSVs or trained weights. |
| Unpinned dependencies | `requirements-bonus.txt` and `requirements.txt` have no versions; notebook pip outputs are empty. Colab images change. | Pin versions for the new phase and record `pip freeze`/GPU/Python details. |
| Deprecated AMP call | `torch.cuda.amp.GradScaler` emits a FutureWarning and is deprecated in newer Torch. | Use `torch.amp.GradScaler('cuda', ...)` or the current API in new code; keep behavior documented. |
| `data.py` imports `eda.py` → matplotlib | `requirements-bonus.txt` does not list matplotlib, although Colab usually has it. | A clean environment may fail on `src.bonus.data` import. Add matplotlib or avoid importing EDA from data paths. |
| Config quirks | `repro_arabertv02_base_seeds.yaml` contains `training.seeds`, but `run_training` only reads `training.seed`; notebooks override seeds manually. Seed-specific candidate configs have separate output dirs. | Do not assume the `seeds` list is used by the trainer. Pass `seed` explicitly or generate per-seed configs. |
| Metric blind spot | Macro F-PN ignores NEU, which is the largest validation class but much smaller on test. | Report accuracy, weighted F1, three-class macro F1, per-class F1, and confusion matrices alongside F-PN. |
| Long-tail subgroups | `magreb` has 39 train / 4 validation rows; `levant` has 559 / 65; sarcasm=True is 17.4% train / 15.9% validation. | Subgroup estimates are unstable; flag small groups and avoid strong claims. |
| Frozen max length 256 | Whitespace lengths max 65; AraBERT max observed 152. Truncation is not a current problem. | Changing max length is unlikely to help, but if changed, rerun the baseline for comparability. |

### 7.4 Bottom line for a new experiment

The cleanest defensible path is to keep the frozen preprocessing, split, and
metric, select only on validation with multiple seeds, pre-register the
success rule and candidate set, record device/package/commit provenance, and
reserve any test evaluation for one final frozen candidate. Improvements
should be judged against the baseline on the same seeds and split, with
per-class and confusion-matrix evidence, not only a single macro F-PN number.
