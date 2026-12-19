# RAT-SNN

**A Representation-Aware Temporal Spiking Neural Network for EEG Emotion Recognition**

RAT-SNN learns two complementary views of a sequence of differential entropy (DE) frames. The Global pathway retains the full electrode–band pattern and uses five PLIF layers. The Regional pathway centers each band across electrodes and encodes differences from 27 bilateral pairs. Each pathway averages window logits within a trial. Validation predictions select the fusion weight and temperatures.

This repository contains the model, input converters, fixed evaluation protocols, controlled comparisons, inference-cost analysis and reporting code. Users obtain the EEG features from the dataset providers. Results and checkpoints are generated locally.

## Quick start

Use Python 3.12 and run commands in the repository root. The pinned stack uses PyTorch 2.5.1, NumPy 2.1.3 and SciPy 1.14.1. For a CUDA 12.4 installation:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m unittest -v test_protocols
python run.py profile --device cpu
```

For CPU-only use, replace `cu124` with `cpu`. On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The tests and architecture profile work without the original data. For an optional, longer integration check, run `python smoke_test.py`. This trains one unit per study on generated inputs using the SEED-V layout, checks the common reference, and discards the temporary outputs.

## Data preparation

Use the released moving-average DE files for [SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html) and [SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html), and released EEG DE files for [SEED-V](https://bcmi.sjtu.edu.cn/home/seed/seed-v.html). Obtain access under the providers' terms. Replace the input paths below.

```bash
python prepare_data.py seed --root /path/to/ExtractedFeatures --out data/SEED
python prepare_data.py seediv --root /path/to/eeg_feature_smooth --out data/SEED-IV
python prepare_data.py seedv --root /path/to/EEG_DE_features --out data/SEED-V
python run.py all --check
```

- **SEED** uses dated subject files and `label.mat` in the feature directory (or specify `--labels`). Trials use `de_movingAve1` through `de_movingAve15`. Preprocessed raw EEG alone does not contain those features.
- **SEED-IV** expects session folders `1`, `2`, `3` with dated subject MAT files and 24 `de_movingAve` arrays per session. Check the session labels in `prepare_data.py` against the release. Use `--labels` with a JSON object keyed by session if needed.
- **SEED-V** expects one trusted `subjectID_123.npz` archive per subject, with serialized data and label dictionaries indexed 0–44. Keep only one copy per subject. The native reader validates the channel order, dimensions and labels. Use `python test_seedv_native.py --sample /path/to/1_123.npz` for a single trusted archive.
- **Other numeric exports** can use `python prepare_data.py indexed --dataset SEED-V --index trials.csv --out data/SEED-V`. CSV columns are `subject,session,trial,label,path,key,layout`. Paths are relative to the CSV. Use one-based subject/session/trial IDs, zero-based labels, MAT/NPZ keys (blank for NPY), and `L62B`, `62LB` or `LB62` axis order. Inputs must contain the same DE features and labels as the corresponding release.

The converter writes a manifest and checksum for every trial. Each trial contains finite frames shaped `[L,62,5]` in the order defined by `rat_snn_core/electrode_metadata.py`. Frame duration is 1 s on SEED and 4 s on SEED-IV and SEED-V. The default window contains four frames at stride one. Window construction follows trial partitioning. The sensitivity study requires at least eight frames in every SEED-V trial.

## Experiment commands

```bash
python run.py personalized --dataset SEED-IV --device cuda --limit 1
python run.py personalized --dataset SEED-IV --device cuda
python run.py all --dataset SEED-IV --device cuda
python run.py all --device cuda
python run.py all --summary
```

The first command trains one new unit with the full training schedule. Repeating a command resumes from completed records and intermediate checkpoints. The last command rebuilds summaries without training. Use `--data` and `--out` to set the data and results roots. Without `--dataset`, the runner visits all applicable datasets. Use a dataset filter if only one dataset is available. See `python run.py --help`.

| Study argument | Paper output | Datasets | Sessions | Runs per subject and session |
| --- | --- | --- | --- | --- |
| `personalized` | Table 3 and Fig. 5, trial-level predictions | All three | 1–3 | 10 |
| `loso` | Table 4, session-wise leave-one-subject-out | All three | 1–3 | 10 |
| `ablation` | Tables 5–6, pathways, fusion, spatial components and fixed LIF | All three | 1–3 | 10 |
| `loso-ablation` | Fig. 2, eight cross-subject conditions | SEED-IV, SEED-V | 1 | 10 |
| `matched` | Table 7, matched single-layer PLIF and GRU | SEED-IV, SEED-V | 1–3 | 10 |
| `sensitivity` | Fig. 3, nine one-factor configurations | SEED-V | 1 | 10 |
| `transfer` | Table 8, target-only and source-pretrained conditions | SEED-IV, SEED-V | 1–3 | 10 |
| `retention` | Fig. 4, held-out source accuracy before and after adaptation | SEED-IV, SEED-V | 1–3 | 10 |
| `firing` | Fig. 6, layer-wise spiking on held-out windows | SEED-V | 1–3 | 1 (seed 0) |

`all` schedules these studies. Architecture profiling is a separate command, so latency can be measured on an idle GPU.

```bash
python run.py profile
python run.py profile --device cuda --timing
```

The profile counts trainable parameters and dense matrix FLOPs on a single FP32 input of shape `[1,4,62,5]`. A multiply–accumulate counts as two FLOPs. Linear layers and GRU gate matrices are included. Timing uses initialized weights, Gaussian inputs, 50 warm-ups and 300 measured passes per model, shuffled order and synchronization around each GPU pass. The two branches run sequentially. Measurements exclude transfers, trial pooling and fusion. The output includes every latency measurement. For firing rates, the runner restores seed-0 personalized checkpoints, weights test windows equally across the three blocks of each session, then averages sessions per subject.

## Protocols and controls

### Personalized evaluation

| Dataset | Target training/test partition | Validation within target training trials |
| --- | --- | --- |
| SEED | First 9 trials for training, last 6 for testing. | 3 class-balanced folds: 6 adaptation and 3 validation trials. |
| SEED-IV | Last 2 trials of each class for testing, 16 training and 8 test trials. | 4 class-balanced folds: 12 adaptation and 4 validation trials. |
| SEED-V | Three blocks: trials 1–5, 6–10, and 11–15, each block is tested once. | The other two blocks alternate between adaptation and validation. |

Each SEED-V block must contain one trial per class. Its three test blocks are pooled within a subject–session/run before calculating metrics.

For a target subject–session unit, source units sharing either the target subject or the target session index are excluded. Source standardization is fitted separately for each source subject–session unit. Target validation uses statistics fitted only on the current adaptation trials. Final adaptation fits statistics on all target training trials. Rehearsal retains each source unit's standardization.

### Cross-subject evaluation

LOSO evaluation is performed separately within each session. SEED and SEED-IV use 15 outer folds, and SEED-V uses 16. Source-only inner LOSO provides validation predictions for fusion selection and determines the training duration for each pathway.

In each inner fold, one common trial-balanced standardizer is fitted on the inner-training subjects and applied unchanged to the validation subject. Final training refits it on all outer-fold source subjects and applies it unchanged to the test subject. The test subject supplies no training data, standardization statistics, or selection criteria. No target adaptation is performed.

## Training defaults

| Setting | Global | Regional |
| --- | --- | --- |
| Optimizer | AdamW | AdamW |
| Personalized source-pretraining epochs | 8 | 4 |
| Personalized adaptation epochs | 12 | 6 |
| Source-training trials per class per batch | 4 | 3 |
| Windows sampled per selected trial | 4 | 4 |
| Source-training learning rate | `3e-4` | `1e-3` |
| Adaptation learning rate | `3e-4` | `3e-4` |
| Weight decay | `1e-3` | `1e-3` |
| Label smoothing | `0.05` | `0.05` |
| Trial-loss weight | `0.5` | `0.5` |
| Firing-rate penalty weight | `0.005` | — |
| Target firing rate | `0.15` | — |
| Gradient clipping norm | `5` | `5` |
| Rehearsal weight | `0.5` | `0.5` |

Batch size depends on the selected trials and training stage. During adaptation, each batch includes all current target adaptation trials, with four windows per trial, and an equally sized class-balanced source rehearsal batch. The adaptation objective is `(L_target + 0.5 * L_source) / 1.5`, and the two losses are combined in one optimizer update.


### Controlled comparisons

- **Common reference.** Each subject, session and seed has one cached full-model pair. The personalized result, the corresponding ablation reference, transfer S2, sensitivity default and seed-0 spike measurements reuse these weights where applicable. In the same results directory, the summary checks the shared trial predictions and validation selections against the main record when available.
- **LOSO.** Inner validation uses a maximum of 100 epochs and patience 30. The main study retains the stopping epoch. The session-1 ablation restores the lowest-validation-loss epoch. Final retraining on all source subjects uses the ceiling of the median of the corresponding inner-fold epochs separately for each pathway.
- **Ablation.** Unaffected branches are reused. The variants remove band recalibration, centering or bilateral differences, or freeze the PLIF parameters at initialization. Equal logits and unscaled weighted logits use the same underlying predictions as the full model.
- **Matched encoders.** Six networks cross standardized DE, centered DE and centered DE with bilateral differences with one 64-unit PLIF or GRU layer. Each uses eight pretraining and twelve adaptation epochs, four trials per class for source batches, the same learning rate (0.0003), no dropout and no rate penalty. Fusion pairs the first and third inputs within each family.
- **Sensitivity.** Sweep window length (1, 4, 8), trial-loss weight (0, 0.5, 1), firing penalty (0, 0.005, 0.01) and rehearsal weight (0, 0.5, 1). Each sweep shares the middle default and changes only one setting.
- **Transfer.** S0 starts from the random initialization and trains on target trials only. Each validation fold uses at least 12 and at most 100 epochs with patience 20. The selected duration is the ceiling of the median best epoch. S0_fixed uses 12 Global and six Regional target epochs. S1 and S2 share source-pretrained states, target batches and target dropout streams. S1 omits rehearsal. S2 includes it. Each condition selects fusion independently.
- **Source retention.** The last chronological trial of each class in each eligible source unit is held out before fitting any statistics, pretraining or rehearsal. The source pool is therefore smaller than in transfer. Each condition selects its own fusion on target out-of-fold logits, then holds these parameters constant before and after adaptation. SEED-V source changes are averaged across its three block models. Source change is after minus before. The paired difference compares change with and without rehearsal.

## Logit fusion

For each trial, average all eligible window logits separately for each pathway, then fuse:

$$
\bar{\mathbf z}^{\mathrm f}_q
=(1-\lambda_{\mathrm r})\frac{\bar{\mathbf z}^{\mathrm g}_q}{T_{\mathrm g}}
+\lambda_{\mathrm r}\frac{\bar{\mathbf z}^{\mathrm r}_q}{T_{\mathrm r}}.
$$

The final prediction is the class with the largest fused logit. Fusion combines temperature-scaled **logits**, with softmax used to evaluate candidate negative log-likelihood.

The search contains 592 candidates: `lambda_r = 0.05 + 0.025*j`, for `j = 0, ..., 36`, and each temperature in `{0.8, 1.0, 1.2, 1.4}`. Candidates maximize Macro-F1 on concatenated out-of-fold trial predictions. Ties are resolved by higher ACC, lower NLL, temperatures closer to one, weight closer to 0.5, and finally ascending candidate order.

Selection is separate for each target unit/run, each SEED-V held-out block/run, or each outer LOSO fold/run. Selected parameters remain fixed during the corresponding test evaluation.


## Results and reproducibility

Seeds 0–9 are fixed by the experiment plan. A full three-session study contains 450 units on SEED and SEED-IV and 480 on SEED-V. Session-1 recognition uses 150 or 160 units. The firing study contains 48 units. A unit is one subject, session and seed. Its trial-level ACC and Macro-F1 are computed after pooling any disjoint test blocks. Runs are averaged within each subject. The summary uses the mean, sample SD and sample variance across subjects. Paired differences use within-subject differences before rounding.

Under `results/<dataset>/<study>/`:

- `records/` holds per-unit metrics and validation-selected fusion results. `status.json` lists coverage when summarizing.
- `subjects.csv` contains subject means. `summary.csv` includes condition and paired statistics. Scores are percentages, differences and SDs are in percentage points and variances are in squared percentage points. The underlying JSON metrics are fractions.
- `personalized/predictions.csv` and `personalized/confusion.json` trace Fig. 5 to the same test predictions as Table 3. Each row is normalized after summing integer counts. The ten runs reuse the test trials. Class support across all runs is 900, 900 and 1440 predictions for SEED, SEED-IV and SEED-V.
- Transfer uses `S0`, `S0_fixed`, `S1` and `S2`. In the retention study, target `full_fusion` corresponds to rehearsal and `S1` to its omission. Source metrics use `S1_fused` and `S2_fused`. The identifier `dasm` in component keys denotes bilateral differences.

Keep the dataset-level `config.json`, `cache/` and study folders together for resumption. The runner locks one dataset per writer and verifies the data and code hashes, software versions, device type and thread count. With changed settings use a new output root. The runner skips verified finished units. Incomplete comparisons have no final summary. A stopped inner training loop may restart its current fold.

The entry point for the paper is `run.py`. The original low-level Python evaluation interfaces remain available for custom experiments with their own random streams. Historical output files are not bundled. Exact agreement with a particular historical run depends on the original inputs, seeds, software and checkpoints.

## Code map

| Module under `rat_snn_core/` | Purpose |
| --- | --- |
| `settings.py`, `evaluation_protocols.py`, `data_standardization.py` | Budgets, folds, normalization, windows |
| `global_pathway.py`, `regional_pathway.py`, `spiking_neurons.py` | Encoders, surrogate derivatives and resets |
| `training_personalization.py`, `trial_batch_sampling.py`, `pathway_objectives.py` | Sampling and optimization |
| `studies.py`, `components.py`, `scratch.py` | Shared reference, component training, LOSO, transfer |
| `matched_models.py`, `matched.py`, `sensitivity.py` | Encoder and hyperparameter controls |
| `source_retention_audit.py`, `efficiency.py` | Held-out retention, FLOPs, timing and activity |
| `trial_logit_fusion.py`, `evaluation_metrics.py`, `report.py` | Selection, trial metrics, subject-level reports |
