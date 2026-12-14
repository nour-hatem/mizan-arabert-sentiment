# Bonus work full report: ArSarcasm-v2 sentiment

## Scope and evidence

This record covers `notebooks/bonus/01_eda.ipynb` through `09_sentiment_enhancement_colab.ipynb`, `src/bonus`, `configs/bonus`, `results/bonus`, and the ArSarcasm-v2 folders. The requested branch contents were inspected with `git show` for `main`, `feat/bonus-experiments`, and `feat/sentiment-enhancement`; the active branch is `feat/sentiment-enhancement`. Google Drive result files and checkpoint histories/configs were copied to `/tmp/bonus_drive` using the requested `rclone` commands; both completed successfully. The report relies on saved notebook outputs and result files. Neither `data/splits/arsarcasm_v2/test.csv` nor the raw ArSarcasm test file was opened.

Unless a row says otherwise, validation scores below use the 1,255-row validation set; test scores are from saved result artifacts only. F-PN means `(F1_NEG + F1_POS) / 2`. Per-class F1 order is NEG / NEU / POS. “Epochs” means completed epochs recorded in that run’s saved history; it does not imply that a planned 10-epoch schedule finished. Scores are shown at the saved best validation epoch, with earliest epoch used for ties where the saved workflow says so. “not available” means no qualifying saved result was found. Run-level values name their source file in the table; settings refer to the named config or notebook source.

## 1. Timeline and outcomes

| Stage | Purpose and work | Outcome and evidence |
|---|---|---|
| Notebook 01, Phase A | Inspect raw training and held-out test metadata, sentiment, dialect, sarcasm, lengths, tokenization, duplicates, conflicts, missingness, overlap, and URL/mention/hashtag markers. Helpers are in `src/bonus/eda.py`. | Data has the expected schema; sentiment labels are real; train has duplicate/conflicting labels and train/test overlap. The detailed figures and counts are summarized in §2. Source: `notebooks/bonus/01_eda.ipynb`, summary cell and preceding output cells; `src/bonus/ASSUMPTIONS.md`, Phase A. |
| Notebook 02, Phase B | Implement and audit the common text preprocessor, create the fixed stratified split, freeze label IDs and write preprocessed split files. | 29 sanity checks passed; 11,293 train and 1,255 validation rows; preprocessing frozen. Test was preprocessed for later evaluation, not used for selection. Source: `notebooks/bonus/02_preprocessing_split.ipynb`, summary cell; `configs/bonus/split.yaml`. |
| Notebook 03, Phase C | Introduce the reusable trainer, sequence-classification baseline, checkpoint/resume, metrics, smoke checks, and explicit test-evaluation guard. | The trainer has validation-based checkpoint selection and reproducibility safeguards. Smoke runs are workflow checks and excluded from performance claims. Source: `notebooks/bonus/03_train_repro.ipynb`; `src/bonus/train.py`; `results/bonus/histories/repro_arabertv02_base/`. |
| Notebook 04, Phase C | Train the paper-style AraBERT v02 **base** model on the full split in Colab. | The normal base run is the baseline. The notebook also contains an AraBERTv0.2-large baseline still in progress; that run and its cells/results are excluded here as requested. Source: `notebooks/bonus/04_train_repro_colab.ipynb`; `configs/bonus/repro_arabertv02_base.yaml`; saved baseline result tables. |
| Notebook 05, Phase D | Repeat the base baseline over seeds and aggregate validation metrics. | Three-seed baseline histories and saved test evaluation later form the Phase F comparison. Seed-to-seed results are not identical. Source: `notebooks/bonus/05_baseline_seeds_colab.ipynb`; `results/bonus/histories/repro_arabertv02_base_seed{43,44}/`; `results/bonus/phase_e/phase_e_rerun_summary.md`. |
| Notebook 06, Phase E screening | Screen five individual changes on seed 42: masked mean pooling, richer head, class-weighted CE, focal loss, and layer-wise LR decay. Run smoke checks first. | Mean pooling and richer head advanced; class-weighted CE, focal loss, and layer-wise LR decay did not. The latter were dropped after their seed-42 validation results were visible. Source: `notebooks/bonus/06_enhancement_screening_colab.ipynb`; `results/bonus/histories/enh_*_seed42/`; `src/bonus/ASSUMPTIONS.md`, Phase E. |
| Notebook 07, Phase E rerun | Rerun mean pooling and richer head on seeds 43 and 44, compare them with the baseline, and select a candidate for the final evaluation. | `mean_pooling` was chosen based on held-out-seed best-view F-PN, even though the gain is small and does not survive the last-epoch view or the later test comparison. Selection and the post-result rule changes are disclosed in §7. Source: `results/bonus/phase_e/phase_e_rerun_summary.md`. |
| Notebook 08, Phase F | Preflight and perform a single guarded test evaluation for three baseline and three mean-pooling runs; retain predictions for descriptive paired analysis. | Six runs passed preflight and were evaluated once. Saved test results are in `results/bonus/phase_f/`; no test-based reselection was recorded. Source: `notebooks/bonus/08_phase_f_final_evaluation_colab.ipynb`; `results/bonus/phase_f/manifest.json`; `phase_f_test_summary.md`. |
| Phase G, after notebook 08 | Describe the Phase F outputs with paired tests, class-prior reweighting, dialect/sarcasm group summaries, and plots. No model was evaluated again. | The observed difference changes direction by seed; these analyses did not change the candidate or headline claims. Source: `results/bonus/phase_g/phase_g_tables.md`, `paired_tests.csv`, `label_shift.csv`, `dialect_groups.csv`, and `sarcasm_groups.csv`. |
| Notebook 09, sentiment enhancement | Start a separate metric-improvement workflow: compare backbones and emoji-retaining preprocessing, then screen optimizer/scheduler, pooling, multitask, FGM, R-Drop, and combinations. It scores a candidate set and ensembles on test in a later cell. | Saved full-run validation JSONs exist for the 17 runs tabulated in §5; separate smoke results are excluded. `test_report.json` records a second use of test in this phase. All 17 saved histories ended by the notebook’s early-stopping rule after four epochs without validation F-PN improvement. Source: `notebooks/bonus/09_sentiment_enhancement_colab.ipynb`; `results/bonus/enhancement/*.json`. |

## 2. Data and EDA

### Data sizes, labels, and splits

The raw training file contains 12,548 rows and the raw test file 3,000 rows. The raw schema is `tweet`, `sarcasm`, `sentiment`, `dialect`. The label mapping is `NEG=0`, `NEU=1`, `POS=2`. The frozen split is stratified on sentiment only with seed 42 and a 10% validation fraction. It has 11,293 train rows and 1,255 validation rows, matching the paper’s total split sizes. These figures are sourced from `notebooks/bonus/01_eda.ipynb` summary and `notebooks/bonus/02_preprocessing_split.ipynb` summary / `configs/bonus/split.yaml`.

| Split | NEG | NEU | POS | Total |
|---|---:|---:|---:|---:|
| Raw official training file | 4,621 (36.83%) | 5,747 (45.80%) | 2,180 (17.37%) | 12,548 |
| Frozen train | 4,159 (36.828%) | 5,172 (45.798%) | 1,962 (17.374%) | 11,293 |
| Frozen validation | 462 (36.813%) | 575 (45.817%) | 218 (17.371%) | 1,255 |

Sources: `notebooks/bonus/01_eda.ipynb`, sentiment distribution and summary cells; `notebooks/bonus/02_preprocessing_split.ipynb`, split/class count output; `results/bonus/enhancement/CONTEXT.md`, §6. The paper’s split counts are train 4,139 / 5,197 / 1,957 and validation 482 / 550 / 223 (NEG / NEU / POS), as shown in notebook 02’s paper comparison. The exact total split sizes match; the class counts differ. The notebook’s inference that the paper may not have stratified on sentiment is not established fact.

Sarcasm and dialect metadata were not copied into the frozen `text,label` split files; the split audit joined them back from raw training metadata after verifying the split rows. Counts below are sourced from `results/bonus/enhancement/CONTEXT.md`, §6.

| Split | Sarcasm false | Sarcasm true | MSA | Egyptian | Gulf | Levantine | Maghrebi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 9,324 (82.564%) | 1,969 (17.436%) | 7,710 (68.272%) | 2,403 (21.279%) | 582 (5.154%) | 559 (4.950%) | 39 (0.345%) |
| Validation | 1,056 (84.143%) | 199 (15.857%) | 852 (67.888%) | 272 (21.673%) | 62 (4.940%) | 65 (5.179%) | 4 (0.319%) |

Notebook 01 reports 12,548 train and 3,000 test rows. Its saved summary says test sentiment counts are POS 575 (19.17%), NEG 1,677 (55.90%), and NEU 748 (24.93%); this is a pronounced shift toward NEG and away from NEU versus training. This label-shift observation is descriptive, not a correction. Source: saved output in `notebooks/bonus/01_eda.ipynb`, “Summary” cell. The ArSarcasm test CSVs themselves were not opened for this report.

### Duplicates, conflicts, overlap, missingness, lengths

- Notebook 01 found 16 exact duplicate full rows / 61 repeated tweet rows in raw train and 2 / 4 in raw test; no missing or empty fields. It found 25 repeated raw training tweets spanning 50 rows with conflicting sentiment. Source: `notebooks/bonus/01_eda.ipynb`, duplicate/conflict and summary cells; `src/bonus/ASSUMPTIONS.md`, Phase A.
- Exact train/test text overlap is 2 tweets and stays 2 after trimming and collapsing whitespace; the same two tweets are 0.07% of the test set. The audit does not lowercase or Unicode-normalize. Source: notebook 01 overlap output and `src/bonus/ASSUMPTIONS.md`, Phase A review decisions.
- In the frozen preprocessed split, exact train duplicates comprise 56 duplicate rows (11,237 unique texts among 11,293); 20 conflicting texts involve 40 train rows. Validation has no repeated texts. Thirteen validation texts also appear in train, and 6 shared texts have different labels. Source: `results/bonus/enhancement/CONTEXT.md`, §§6.6–6.7. This creates a small validation contamination risk.
- Notebook 01 reports no raw tweet over the 256 AraBERT token limit (maximum 152 train, 173 test, with `[CLS]` and `[SEP]` counted). The notebook 02 audit says no preprocessing rows were dropped and no preprocessed tweet was empty. Sources: the respective notebook summary cells and `src/bonus/ASSUMPTIONS.md`, Phase B.

## 3. Preprocessing and departures from the paper

`src/bonus/preprocessing.py::preprocess_text` is the frozen, common Phase A–F preprocessor. Notebook 09 intentionally compares it (`frozen`, which removes emoji) against its separate lightweight `emoji` function, which keeps emoji. Notebook 09’s emoji function is therefore an experiment variant, not a change to the frozen pipeline. Sources: `src/bonus/preprocessing.py`, `src/bonus/ASSUMPTIONS.md`, Phase B, and notebook 09’s “Data” cell.

The frozen pipeline performs HTML unescaping and conservative HTML-tag removal; removes emoticons, emoji and unwanted invisible/control/private-use characters; replaces URLs, emails, and mentions with `[رابط]`, `[بريد]`, and `[مستخدم]`; strips tashkeel and tatweel; caps repeated non-digit characters at two; selectively normalizes Arabic Presentation Forms; replaces slash with ` - `; inserts whitespace around Latin runs, Western digit runs, and square brackets; and collapses whitespace. The exact regexes and order are in `src/bonus/preprocessing.py` and `src/bonus/ASSUMPTIONS.md`.

Documented paper deviations/implementation choices:

| Choice | What was done and why | Source |
|---|---|---|
| Farasa | Not used: the selected `bert-base-arabertv02` is not the paper’s pre-segmented input variant. | `src/bonus/ASSUMPTIONS.md`, Phase B |
| Placeholder assignment | Email → `[بريد]`, mention → `[مستخدم]`; the paper prose appears to swap them, so the conventional AraBERT mapping is used. | Same |
| Replacement order and URL boundaries | URL/email/mention spans are replaced before whitespace insertion; URL matching stops at whitespace, `#`, or non-ASCII so glued hashtag/Arabic text is retained. This differs in order from the paper’s listed steps. | Same |
| Whitespace insertion | Spaces are inserted around Latin/digit runs and square brackets, rather than every non-Arabic/Latin/digit/bracket punctuation character. BERT BasicTokenizer handles much punctuation; `#COVID19` becomes `# COVID 19`, while Arabic hashtags remain attached. | Same |
| Extra normalization | Strip tashkeel and tatweel, remove Fitzpatrick skin-tone modifiers, apply NFKC only to Arabic Presentation Forms, and replace slash with ` - `. These are documented choices based on AraBERT convention / train-validation `[UNK]` audit; these preprocessing choices are frozen. | Same |
| Repetition and safety patterns | Cap >2 repeated non-digit characters; remove only recognized emoticons and actual HTML tag forms to avoid damaging ordinary text such as `Naxos` or `<3 ... >_<`. | Same |
| Duplicates and split | Keep all rows, including conflicting duplicate labels; stratify on sentiment only. No rows were removed. | Same |

Notebook 02 reports 29/29 preprocessing sanity checks passed. It reports train `[UNK]` total decreasing from 1,150 immediately before the final added pass to 229 after it, and validation from 174 to 29. These counts exclude test and are sourced from notebook 02’s final `[UNK]` audit output. `ASSUMPTIONS.md` cautions that earlier larger before/after numbers came from a scratch regex and are not the final pipeline’s numbers.

## 4. Methods tried, settings, and observed value

| Method | Definition and saved settings | Evidence/outcome |
|---|---|---|
| AraBERT v02 base | `aubmindlab/bert-base-arabertv02`, standard sequence-classification pooler/head, cross-entropy; Phase E config uses Adam, LR 1e-5, batch 40, max length 256, 10 planned epochs, no weight decay, scheduler, warmup, or mixed precision. | Baseline. See validation tables and Phase F test results. Sources: `configs/bonus/repro_arabertv02_base.yaml`; Phase F result files. |
| AraBERT v02 large | `aubmindlab/bert-large-arabertv02`, standard pooler/head. The notebook 04 large baseline is excluded because still in progress; notebook 09’s screening run is included. | Notebook 09 full run is in table §5. The notebook 09 validation baseline row for this model did poorly on F-PN relative to base; it has no test result in `test_report.json`. Source: `results/bonus/enhancement/large_seed42.json`. |
| Twitter AraBERT / MARBERT backbones | Base/large Twitter AraBERT and `UBC-NLP/MARBERTv2` were screened. Twitter checkpoints lack pooler weights, so notebook 09 uses the last hidden state at `[CLS]` for classification. | Single-seed comparisons; large Twitter + emoji is the strongest base configuration family. No base-backbone claim should be read as multi-seed unless listed that way. Sources: notebook 09 model cell and full-run JSONs. |
| Emoji-retaining preprocessing | Notebook 09 `emoji` light cleaning keeps emoji as separated tokens; replaces URL/email/mention placeholders, strips tashkeel/tatweel, caps repeats, and trims whitespace. | Mixed: emoji variant with base Twitter improved F-PN versus its frozen counterpart by a small amount, while MARBERT emoji was slightly higher than frozen; comparisons are single-seed. Sources: `twitter_seed42.json`, `twitter_emoji_seed42.json`, `marbert_seed42.json`, `marbert_emoji_seed42.json`. |
| Masked mean pooling | Mean of last hidden states over unmasked tokens; bypasses model pooler. Phase E dropout 0.1, linear three-class head. Notebook 09 uses the same masked pooling option. | Phase E best-view average was above baseline, but its last-view and Phase F test average were below baseline. In notebook 09, one-seed F-PN was below the base large-Twitter+emoji start. No robust general gain shown. Sources: `configs/bonus/enh_mean_pooling.yaml`; phase E / phase F tables; notebook 09 result JSONs. |
| Richer classification head | On top of mean pooling: dropout 0.1 → Linear(256) → ReLU → dropout 0.1 → Linear(3). | Phase E three-seed best-view F-PN mean barely exceeded mean pooling, but held-out seed comparison and last view did not establish a useful gain. Source: `configs/bonus/enh_richer_head.yaml`; `results/bonus/phase_e/phase_e_rerun_summary.md`. |
| Class-weighted CE | Inverse-frequency weights `N/(K*n_c)` from training labels, no other change. | Seed-42 best validation F-PN gain over same baseline: +0.0019; dropped at screening. Source: `src/bonus/ASSUMPTIONS.md`, Phase E; saved history/config. |
| Focal loss | Unweighted focal loss, gamma 2, mean per-example loss. | Seed-42 best validation F-PN change −0.0021 versus baseline; dropped. Source: same. |
| Layer-wise LR decay | Factor 0.9 from the top encoder layer down; embeddings use base LR × 0.9^L, classifier/pooler/top layer use configured LR. | Seed-42 best validation F-PN change −0.0049; dropped. Source: same. |
| Scheduler / weight decay / warmup | Notebook 09 setting: AdamW, LR 2e-5, weight decay 0.01, linear schedule, 10% warmup. | `large_twitter_emoji+sched` did not exceed its seed-42 start F-PN (0.7267 vs 0.7401). Sources: JSONs `large_twitter_emoji+sched_seed42.json` and `large_twitter_emoji_seed42.json`; exact settings in notebook 09 Stage 2. |
| Multi-task learning | Add sarcasm and dialect classifiers from the shared representation; each auxiliary cross-entropy loss has coefficient 0.3. | `large_twitter_emoji+multitask` F-PN 0.7402 vs 0.7401 start at seed 42, effectively no visible gain at saved precision. Source: corresponding two notebook 09 JSONs and `compute_loss` cell. |
| FGM | One extra adversarial pass perturbs word embeddings in the direction of normalized embedding gradient; original embeddings restored after pass. | `large_twitter_emoji+fgm` seed-42 F-PN is slightly above start; three-seed validation mean is given in §5. It is not proof of a test improvement: test use is separate and one-shot per run. Sources: notebook 09 `train_step`; corresponding JSONs and `test_report.json`. |
| R-Drop | Two dropout passes per batch; average the two task losses and add symmetric KL agreement loss between sentiment logits. | Seed-42 large Twitter+emoji F-PN is below the starting run. Source: corresponding JSONs and notebook 09 `train_step`. |
| Combined changes | Combine selected FGM and multitask changes. | Combined seed-42 run F-PN 0.7358, below the single FGM seed-42 run at 0.7426; not a gain. Source: `large_twitter_emoji+combined_seed42.json` and `large_twitter_emoji+fgm_seed42.json`. |
| Probability ensembles | Average saved per-seed probabilities: base ensemble; winner/FGM ensemble; diverse ensemble of top different backbones. | Notebook 09 `test_report.json` reports all three; test scores are in §6. The `diverse_ensemble` is numerically highest among the listed phase-2 test aggregates, but it was evaluated on the already-used test set and is not an independent generalization estimate. |
| EM prior adjustment | Iteratively adjust predicted probabilities to an estimated class prior over the unlabeled test batch (100 iterations); transductive by construction. | All three shift-adjusted ensemble rows are below their unadjusted counterpart on accuracy and F-PN in `test_report.json`. Descriptive only; no selection claim. |

## 5. Validation results

### Phase E: base-model screening and reruns

This table gives every full Phase E baseline/candidate run at its saved best validation macro F-PN epoch, including the seed-42 screening candidates and seeds 43/44 reruns. Completed epochs and the per-class F1 values are read from the corresponding saved `history.csv`; configs are under `configs/bonus/`. The nine baseline/mean-pooling/richer-head rows are also listed in `results/bonus/phase_e/phase_e_rerun_summary.md`.

| Method | Seed | Best epoch | Epochs completed | Accuracy | Weighted F1 | Macro F1 | F-PN | F1 NEG / NEU / POS |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | 42 | 10 | 10 | 0.743426 | 0.743152 | 0.726145 | 0.710815 | 0.768756 / 0.756806 / 0.652874 |
| Baseline | 43 | 4 | 10 | 0.739442 | 0.739086 | 0.718812 | 0.697765 | 0.761497 / 0.760908 / 0.634033 |
| Baseline | 44 | 2 | 10 | 0.752191 | 0.752530 | 0.736605 | 0.717223 | 0.761800 / 0.775369 / 0.672646 |
| Mean pooling | 42 | 3 | 10 | 0.749801 | 0.750330 | 0.734848 | 0.720893 | 0.773645 / 0.762757 / 0.668142 |
| Mean pooling | 43 | 4 | 10 | 0.741036 | 0.740309 | 0.724178 | 0.699941 | 0.736225 / 0.772652 / 0.663657 |
| Mean pooling | 44 | 2 | 10 | 0.755378 | 0.756636 | 0.740610 | 0.722222 | 0.769231 / 0.777385 / 0.675214 |
| Richer head | 42 | 3 | 10 | 0.751394 | 0.752316 | 0.738228 | 0.728032 | 0.780851 / 0.758621 / 0.675214 |
| Richer head | 43 | 4 | 10 | 0.741833 | 0.741740 | 0.724148 | 0.706762 | 0.763754 / 0.758921 / 0.649770 |
| Richer head | 44 | 8 | 10 | 0.741833 | 0.743041 | 0.726447 | 0.711170 | 0.767094 / 0.757001 / 0.655246 |
| Class-weighted CE | 42 | 6 | 10 | 0.744223 | 0.744492 | 0.727004 | 0.712667 | 0.775000 / 0.755677 / 0.650334 |
| Focal loss | 42 | 3 | 10 | 0.741036 | 0.741392 | 0.725693 | 0.708715 | 0.756757 / 0.759649 / 0.660674 |
| Layer-wise LR decay | 42 | 6 | 10 | 0.749801 | 0.748064 | 0.727059 | 0.705905 | 0.773196 / 0.769366 / 0.638614 |
| Baseline mean | — | — | — | 0.745020 | 0.744923 | 0.727188 | 0.708601 | — |
| Baseline sample SD | — | — | — | 0.006522 | 0.006895 | 0.008942 | 0.009916 | 0.004106 / 0.009751 / 0.019308 |
| Mean pooling mean | — | — | — | 0.748738 | 0.749092 | 0.733212 | 0.714352 | — |
| Mean pooling sample SD | — | — | — | 0.007230 | 0.008233 | 0.008337 | 0.012498 | 0.020450 / 0.007464 / 0.005826 |
| Richer head mean | — | — | — | 0.745020 | 0.745699 | 0.729608 | 0.715321 | — |
| Richer head sample SD | — | — | — | 0.005520 | 0.005767 | 0.007554 | 0.011226 | 0.009062 / 0.001033 / 0.013392 |

Phase E mean and SD entries use the three seed rows and sample SD (`ddof=1`), calculated from the corresponding saved histories; single-seed candidates have no across-seed SD. Held-out seeds 43/44 best-view means were baseline 0.707494, mean pooling 0.711082, richer head 0.708966 F-PN. In last-epoch view those means were baseline 0.698952, mean pooling 0.691747, richer head 0.697547. Source: `phase_e_rerun_summary.md`. The mean-pooling validation advantage was best-view-only. Single-seed screens’ F-PN changes over the seed-42 baseline were class-weighted CE +0.0019, focal loss −0.0021, and layer-wise LR decay −0.0049. Source: `src/bonus/ASSUMPTIONS.md`, Phase E.

### Notebook 09: all non-smoke full-run validation records

These are every non-smoke JSON run found in `results/bonus/enhancement/` other than the aggregate `test_report.json`. Notebook 09’s `run()` stops when `epoch - 1 - best_epoch >= 4`; each of the 17 saved histories has exactly `best_epoch + 4` epochs and fewer than the configured 10 maximum. Thus each is early-stopped under the implemented rule, rather than an incomplete run. Epoch count is the length of that JSON’s `history` array. Source file is specified per row. Values are rounded to four decimals for readability; source precision is preserved in the JSON.

| Run / result file | Seed | Best epoch | Epochs completed | Accuracy | Weighted F1 | Macro F1 | F-PN | F1 NEG / NEU / POS |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `base_seed42.json` | 42 | 4 | 8 | 0.7442 | 0.7452 | 0.7280 | 0.7111 | 0.7672 / 0.7617 / 0.6550 |
| `base_seed43.json` | 43 | 3 | 7 | 0.7514 | 0.7503 | 0.7303 | 0.7073 | 0.7656 / 0.7764 / 0.6489 |
| `base_seed44.json` | 44 | 4 | 8 | 0.7466 | 0.7454 | 0.7249 | 0.7033 | 0.7675 / 0.7680 / 0.6392 |
| `large_seed42.json` | 42 | 2 | 6 | 0.7522 | 0.7493 | 0.7257 | 0.6979 | 0.7656 / 0.7814 / 0.6302 |
| `twitter_seed42.json` | 42 | 1 | 5 | 0.7530 | 0.7533 | 0.7363 | 0.7175 | 0.7683 / 0.7740 / 0.6667 |
| `twitter_emoji_seed42.json` | 42 | 2 | 6 | 0.7482 | 0.7476 | 0.7309 | 0.7171 | 0.7768 / 0.7584 / 0.6575 |
| `marbert_seed42.json` | 42 | 4 | 8 | 0.7618 | 0.7618 | 0.7453 | 0.7285 | 0.7812 / 0.7789 / 0.6758 |
| `marbert_emoji_seed42.json` | 42 | 5 | 9 | 0.7649 | 0.7653 | 0.7477 | 0.7328 | 0.7945 / 0.7775 / 0.6711 |
| `large_twitter_emoji_seed42.json` | 42 | 5 | 9 | 0.7705 | 0.7700 | 0.7528 | 0.7401 | 0.8042 / 0.7783 / 0.6759 |
| `large_twitter_emoji+sched_seed42.json` | 42 | 1 | 5 | 0.7546 | 0.7555 | 0.7414 | 0.7267 | 0.7709 / 0.7709 / 0.6825 |
| `large_twitter_emoji+mean_seed42.json` | 42 | 2 | 6 | 0.7697 | 0.7705 | 0.7525 | 0.7327 | 0.7869 / 0.7921 / 0.6784 |
| `large_twitter_emoji+multitask_seed42.json` | 42 | 5 | 9 | 0.7697 | 0.7691 | 0.7519 | 0.7402 | 0.8061 / 0.7753 / 0.6743 |
| `large_twitter_emoji+fgm_seed42.json` | 42 | 5 | 9 | 0.7649 | 0.7644 | 0.7500 | 0.7426 | 0.8024 / 0.7649 / 0.6828 |
| `large_twitter_emoji+fgm_seed43.json` | 43 | 3 | 7 | 0.7625 | 0.7614 | 0.7422 | 0.7224 | 0.7830 / 0.7817 / 0.6618 |
| `large_twitter_emoji+fgm_seed44.json` | 44 | 5 | 9 | 0.7673 | 0.7671 | 0.7473 | 0.7291 | 0.7961 / 0.7837 / 0.6620 |
| `large_twitter_emoji+rdrop_seed42.json` | 42 | 2 | 6 | 0.7641 | 0.7643 | 0.7480 | 0.7305 | 0.7808 / 0.7830 / 0.6803 |
| `large_twitter_emoji+combined_seed42.json` | 42 | 3 | 7 | 0.7777 | 0.7758 | 0.7556 | 0.7358 | 0.8017 / 0.7952 / 0.6700 |

The run configs are embedded in these result JSONs. The 17 full runs comprise three base seeds, one large baseline, Twitter/MARBERT/backbone preprocessing screens, and technique screens. Notebook 09 smoke JSONs (including 200-row runs) are excluded. The three-seed aggregates calculated from the saved run JSONs use sample SD (`ddof=1`):

| Notebook 09 method | Seeds | Accuracy mean ± SD | Weighted F1 mean ± SD | Macro F1 mean ± SD | F-PN mean ± SD | NEG F1 mean ± SD | NEU F1 mean ± SD | POS F1 mean ± SD |
|---|---|---|---|---|---|---|---|---|
| Base AraBERT (`base_seed42/43/44.json`) | 42, 43, 44 | 0.747410 ± 0.003651 | 0.746975 ± 0.002889 | 0.727731 ± 0.002720 | 0.707246 ± 0.003886 | 0.766774 ± 0.000988 | 0.768699 ± 0.007412 | 0.647719 ± 0.007965 |
| Large Twitter AraBERT + emoji + FGM (`...fgm_seed42/43/44.json`) | 42, 43, 44 | 0.764940 ± 0.002390 | 0.764306 ± 0.002884 | 0.746493 ± 0.003989 | 0.731361 ± 0.010301 | 0.793837 ± 0.009908 | 0.776755 ± 0.010336 | 0.668886 ± 0.012068 |

These means/SDs are recalculations from the `best` fields in the listed saved JSON result files. They are descriptive across only three seeds; the FGM candidate’s larger F-PN variation matters. Other notebook 09 methods have one full seed each, so seed mean/SD: not available.

## 6. Test results and paper comparison

### Phase F test evaluation: six Phase E runs

The Phase F test table is sourced exclusively from `results/bonus/phase_f/phase_f_test_summary.md` and `phase_f_test_summary.csv`; per-class values are included because the saved summary contains them. Test used the original held-out 3,000 rows once for each of six runs.

| Method | Seed | Accuracy | Weighted F1 | F-PN | Macro F1 | F1 NEG / NEU / POS |
|---|---:|---:|---:|---:|---:|---|
| Baseline | 42 | 0.683667 | 0.678247 | 0.703034 | 0.628981 | 0.786350 / 0.480874 / 0.619718 |
| Baseline | 43 | 0.682000 | 0.681177 | 0.706390 | 0.639636 | 0.773683 / 0.506128 / 0.639098 |
| Baseline | 44 | 0.688333 | 0.684788 | 0.713046 | 0.642680 | 0.779403 / 0.501949 / 0.646690 |
| Mean pooling | 42 | 0.691667 | 0.689920 | 0.717495 | 0.650676 | 0.778491 / 0.517037 / 0.656500 |
| Mean pooling | 43 | 0.650333 | 0.657673 | 0.674065 | 0.624474 | 0.730423 / 0.525292 / 0.617708 |
| Mean pooling | 44 | 0.686667 | 0.682277 | 0.710763 | 0.640104 | 0.777097 / 0.498785 / 0.644430 |
| Baseline mean | — | 0.684667 | 0.681404 | 0.707490 | 0.637099 | 0.779812 / 0.496317 / 0.635169 |
| Baseline sample SD | — | 0.003283 | 0.003276 | 0.005096 | 0.007194 | 0.006344 / 0.013536 / 0.013908 |
| Mean pooling mean | — | 0.676222 | 0.676623 | 0.700775 | 0.638418 | 0.762004 / 0.513705 / 0.639546 |
| Mean pooling sample SD | — | 0.022559 | 0.016850 | 0.023375 | 0.013182 | 0.027358 / 0.013564 / 0.019852 |

Phase F did not support an across-seed mean-pooling improvement on accuracy, weighted F1, or F-PN; three-class macro F1 was marginally higher. The seed-43 mean-pooling run was notably lower. Phase G’s paired results also change sign by seed; its bootstrap intervals reflect test-sample noise, not training-seed variability. Source: `results/bonus/phase_g/paired_tests.csv` and `phase_g_tables.md`.

### Notebook 09 test evaluation: separate second test use

Notebook 09 explicitly describes this as a second use of test after the previous bonus phase. Aggregate results are only the saved values in `results/bonus/enhancement/test_report.json`; no per-seed test table or standard deviation is available there for the seed-mean model entries.

| Model / ensemble | Seeds / membership | Accuracy | Weighted F1 | F-PN | Macro F1 | F1 NEG / NEU / POS | Source |
|---|---|---:|---:|---:|---:|---|---|
| Base seed mean | seeds 42/43/44 | 0.695556 | 0.691482 | 0.719208 | 0.649243 | 0.786198 / 0.509314 / 0.652217 | `enhancement/test_report.json`, `base_seed_mean` |
| Large Twitter + emoji + FGM seed mean | seeds 42/43/44 | 0.707111 | 0.701236 | 0.741567 | 0.659706 | 0.798466 / 0.495985 / 0.684667 | Same, `large_twitter_emoji+fgm_seed_mean` |
| Base ensemble | base model, seeds 42/43/44 | 0.702667 | 0.698247 | 0.727211 | 0.656555 | 0.792239 / 0.515244 / 0.662182 | Same, `base_ensemble` |
| FGM winner ensemble | large Twitter + emoji + FGM, seeds 42/43/44 | 0.714000 | 0.708505 | 0.748321 | 0.667555 | 0.804393 / 0.506024 / 0.692249 | Same, `winner_ensemble` |
| Diverse ensemble | top three distinct backbones, seed 42 each | 0.719000 | 0.711856 | 0.756127 | 0.671265 | 0.808410 / 0.501543 / 0.703843 | Same, `diverse_ensemble` |
| Base ensemble, EM adjusted | base ensemble | 0.660333 | 0.608601 | 0.702353 | 0.529566 | 0.798978 / 0.183990 / 0.605728 | Same, `base_ensemble_shift_adjusted` |
| FGM winner ensemble, EM adjusted | winner ensemble | 0.692333 | 0.649534 | 0.733439 | 0.583882 | 0.809564 / 0.284768 / 0.657315 | Same, `winner_ensemble_shift_adjusted` |
| Diverse ensemble, EM adjusted | diverse ensemble | 0.680667 | 0.625199 | 0.727911 | 0.548540 | 0.813550 / 0.189798 / 0.642271 | Same, `diverse_ensemble_shift_adjusted` |

The normal base test values in `results/bonus/enhancement/baselines_test.csv` are accuracy 68.47%, weighted F1 68.14%, F-PN 70.75%, and macro F1 63.71%; the file also records paper large test values of 69.83% accuracy, 65.31% macro F1, and 72.55% F-PN (weighted F1 not available). Notebook 04’s test cell writes this CSV and calculates its `our large` row by calling `score_large` for each configured seed. That row belongs to the AraBERTv0.2-large baseline run excluded from this report, so its metrics are omitted. The separate `test_report.json` above records a three-seed base average of 69.56% accuracy; these are different base aggregates and should not be conflated.

### Paper comparison, split and model made explicit

| Paper value | Split and model | Result and source |
|---|---|---|
| Paper base | Paper’s own train/validation split; AraBERT v02 base | Validation accuracy 74.98%, weighted F1 74.90%; F-PN and per-class F1 not available. Source: `results/bonus/enhancement/baselines_validation.csv` (`paper base`). |
| Project base | Project frozen validation split; AraBERT v02 base | Three-seed best results are in §5; the `baselines_validation.csv` comparison row says accuracy 74.50%, weighted F1 74.49%, F-PN 70.86%. The paper/project validation splits differ in class counts. |
| Paper large | Paper’s own test split; AraBERT v02 large | Accuracy 69.83%, macro F1 65.31%, F-PN 72.55%, weighted F1 not available. Source: `baselines_test.csv` (`paper large`). The paper validation table lists large accuracy 76.41% and weighted F1 76.20%; source: `baselines_validation.csv`. |
| Project large / notebook 09 large+FGM | Project split and notebook 09 run | Notebook 09 large+FGM test seed mean is 70.71% accuracy and 74.16% F-PN, but it is a distinct model/configuration and a second use of test. It is not a like-for-like reproduction of paper large. Source: `enhancement/test_report.json`. |

The paper’s base test metrics are unavailable. Project base test scores therefore cannot be presented as beating the paper base. Comparisons to paper large test values are not like-for-like because run/model setup and split/evaluation history differ. No claim of statistically significant general improvement is supported by these aggregate scores.

## 7. Decisions and rule changes

- Checkpoint selection throughout the project uses best validation macro F-PN; ties keep the earliest epoch. Phase F test checkpoints were selected before the test pass. Sources: `src/bonus/ASSUMPTIONS.md`, Phase C/F; `src/bonus/final_eval.py`.
- Phase E first screened candidates on seed 42, then reran mean pooling and richer head on seeds 43/44. The rule changed after results were visible: on Dec 1 the “all seeds” directional requirement was relaxed to a majority; on Dec 2 the primary rule changed to “three-seed mean best-view F-PN strictly exceeds baseline mean.” The former strict standard-deviation rule remained secondary and both candidates were marked `no_reliable_gain` by it. Source: `src/bonus/ASSUMPTIONS.md`, Phase E rule history; `results/bonus/phase_e/phase_e_rerun_summary.md`.
- `mean_pooling` was selected over `richer_head` based on held-out seeds 43/44 best-view validation F-PN means: 0.711082 vs 0.708966, against baseline 0.707494. This judgment was made after results were visible; gains are small and not robust in the last-epoch view. Source: phase E summary.
- Phase F consumed test once per six runs. Phase G later analyzed those saved predictions without another model evaluation. Notebook 09 then evaluated test again; that is a second test use and should be treated as exploratory / potentially selection-biased if its result is used to choose a model or claim improvement. Source: `results/bonus/enhancement/CONTEXT.md`, Phase F and notebook 09; `TEST_USED.marker`; notebook 09 text.
- Notebook 09’s staged validation screen selected the best Stage 1 run then compared individual techniques, combining apparent winners. It subsequently used three seeds for base and FGM, but single seeds for most other variants. That selective experimental design makes the winning comparison optimistic. Source: notebook 09 stage descriptions and result JSON inventory.

## 8. Problems encountered and handling

- **Duplicate/conflicting labels and overlap:** retained all official rows to preserve the paper’s data volume; documented exact-match audits and train/validation overlap risk. Sources: `ASSUMPTIONS.md`; EDA notebook; context audit.
- **Colab Drive space / partial histories:** Phase E records that layer-wise decay and richer-head first histories were truncated when Drive filled; they were rerun from scratch on GPU, and console-only values were excluded. Source: `src/bonus/ASSUMPTIONS.md`, Phase E.
- **Resume / hardware inconsistency:** Phase E records a baseline seed-43 run moved from CPU for epochs 1–8 to GPU for epochs 9–10; effect is unmeasured. A richer-head seed-43 run was renamed during a cell rerun and restored; a partial duplicate remains. Source: same assumptions file and copied Drive histories/configs.
- **Colab/Kaggle and Drive sync:** Notebook 09’s setup cell uses Kaggle secrets, `/kaggle` paths, and periodic rclone sync to Drive. The supplied context says the run moved from Colab to Kaggle after GPU limits; notebook artifacts verify Kaggle execution/sync setup, but do not independently establish exactly when or why the transition happened. Source: notebook 09 setup cell and `results/bonus/enhancement/CONTEXT.md`.
- **Notebook 09 early stopping / suspected collapse:** the `run()` function stops after four epochs without validation F-PN improvement. All 17 non-smoke saved histories have exactly `best_epoch + 4` entries, confirming they ended under that rule. The supplied context reports that some large-model curves collapsed mid-training and suspects mixed precision, but the saved histories and configs do not establish that cause. Source: notebook 09 `run()` cell and `results/bonus/enhancement/*.json`; collapse/cause is contextual and unverified.
- **Twitter model pooler:** Twitter checkpoints do not ship pooler weights; notebook 09 uses `[CLS]` hidden state. Source: notebook 09 Stage 1 text/code. This is verified in the notebook; the actual checkpoint files were not loaded.
- **Test label shift:** Phase G compares validation-derived expectations with saved observed test scores. Across Phase F runs, observed accuracy is below the class-prior-rescaled validation expectation by 0.0572–0.0745; prior shift alone therefore does not explain the absolute decline. Source: `results/bonus/phase_g/label_shift.csv`. This is descriptive, not a correction.
- **Notebook 10:** built for ArSAS and not run.

## 9. Status, limitations, and claims supported

| Component | Status |
|---|---|
| EDA and split/preprocessing audit (01–02) | Finished and saved. |
| Reproduction baseline and Phase E screening/reruns (03–07) | Finished for reported normal base and listed candidates; histories/configs saved. The notebook 04 large baseline is still running/in progress and excluded. |
| Phase F test evaluation (08) | Finished once per six selected runs; saved with manifest and predictions. |
| Phase G descriptive analysis | Finished from saved outputs; no model evaluation. |
| Notebook 09 full runs | Early-stopped: 17 saved non-smoke run JSONs all ended according to the four-epochs-without-improvement rule. The base and large-Twitter+emoji+FGM three-seed groups have three saved seed results each. |
| Notebook 09 test scoring | Finished and saved in `test_report.json`; this is a second test use. |
| Notebook 10 ArSAS notebook | Not run. |

These records support the factual claims that the split and preprocessing were audited, the listed methods were tried, and saved validation/test metrics had the reported values. They show a Phase E best-epoch validation mean F-PN increase for mean pooling, but not a consistent last-epoch or Phase F test improvement. Notebook 09 shows higher saved validation and second-use test aggregates for the large Twitter+emoji+FGM configuration than for the notebook 09 base aggregate, and higher reported test ensemble scores; because most methods have one seed, all those runs used early stopping, experimental selection was adaptive, and test was reused, they do not establish a robust unbiased improvement or a like-for-like win over the paper. Test differences should not be read as independent confirmation.

Known limits include validation overlap/conflicting labels, a shifted test label distribution, small seed counts, early-stopping on many single-seed notebook 09 comparisons, hardware inconsistency in a Phase E baseline, adaptive candidate/rule decisions, and the second test use in notebook 09. Missing values were left as “not available”; no performance numbers were reconstructed from the forbidden test CSVs or model checkpoints.
