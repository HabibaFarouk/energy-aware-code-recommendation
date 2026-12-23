# Energy Cost vs. Predictive Benefit of Machine Learning Models for Energy-Aware Code Recommendation

Bachelor thesis project at HTW Berlin, Faculty 2: Ingenieurwissenschaften – Technik und Leben, Betriebliche Umweltinformatik.

## Project goal

This repository studies whether machine-learning models can look at two functionally equivalent implementations of the same programming task and predict which one uses less energy. The thesis compares the energy cost of training and running the recommender with the energy savings that a correct recommendation can deliver.

The central question is:

What is the trade-off between the energy spent on model training and inference and the energy that the recommendation can save in practice?

The project addresses three main research questions:

- RQ1: How much energy do the models consume during training and inference?
- RQ2: What is the trade-off between predictive quality and energy use?
- RQ3: How many correct recommendations are needed before the energy saved outweighs the energy spent?

## For reviewers: where to find things

**The notebooks prepare the data, produce the quality results and do the analysis. Every
energy measurement reported in the thesis comes from the scripts in `scripts/`, run on the
LRZ testbed.** Earlier versions of this project measured energy locally with CodeCarbon,
inside the notebooks. That approach was replaced once testbed access was available; what
remains of it is marked as superseded and is not the source of any reported figure.

The four places most relevant to the measurement and the analysis:

| Question | Where |
|---|---|
| How are `s`, `l` and `p` derived from the out-of-fold predictions? | `Notebooks/06_final_analysis.ipynb`, break-even section; output in `Results/break_even_analysis.csv`. `scripts/recompute_break_even.py` reproduces it and adds a second reference |
| How are the 15 static features computed? | `Notebooks/03_feature_engineering.ipynb`, cell 1 (`extract_static_features`), copied verbatim into `scripts/measure_feature_extraction.py` so the measured code is the code that produced the features |
| How is energy measured, and how is the idle baseline handled? | `measurement_utils.py`: `EnergyCounter` (RAPL, polled every 30 s for wraparound) and `_paired_idle` (sampled after each task for its own duration, capped at 300 s, then scaled) |
| Which runs are used, which are excluded, and why? | `Results/resource_measurements/<newest>_merged_testbed/merge_provenance.json`; excluded runs are kept, not deleted, under `Results/archive_excluded/` with a README |
| How reliable are the dataset's own labels? | `scripts/check_energy_time_linearity.py`. Energy and runtime were recorded from the same executions and power is nearly constant, so the faster version should also be the lower-energy one. They agree on 53.8 % of pairs differing by under 1 J and on 99.9 % of pairs differing by over 1 kJ, which bounds how much of the models' weakness on small-gap pairs can be theirs |

Two things worth knowing before reading the numbers:

- **The current merged run is the newest `*_merged_testbed` folder** under `Results/resource_measurements/`. Notebook 06 picks the newest folder with a complete set of measurements, so it needs no editing when a new merge is made. It holds ten CodeBERT repetitions on the validated dataset.
- **The reported feature configuration is B** (the 15 difference features), which is what `Data/Processed/models/<dataset>/training_metadata.json` records as selected. All three configurations were measured and are reported in the thesis appendix.

Energy is reported on two boundaries throughout: *model-only* (the model's own training or inference) and *end-to-end* (including turning source code into model input). For CodeBERT the two coincide, because encoding is already inside its measurement. `scripts/compute_end_to_end_breakeven.py` combines them.

## Where things run: laptop vs. testbed

This project runs in two places, and it is important to keep them separate:

- **Your laptop** runs every notebook that produces the *predictive-quality* results
  (accuracy, balanced accuracy, ROC-AUC, F1). These numbers are deterministic given a
  fixed random seed, so they never need to be repeated to be trustworthy.
- **The LRZ testbed** (baltikum/kaunas) runs the `scripts/` folder, which repeats
  training and inference several times to get a *statistically reliable energy
  measurement*. Energy and timing have real measurement noise (background
  processes, thermal effects, OS scheduling), so these repetitions average that
  noise out. The testbed also gives real hardware energy readings via Intel RAPL
  counters, instead of the software estimate (CodeCarbon) a laptop falls back to.

Repeating training does **not** change accuracy — it only makes the energy numbers
more reliable. See `scripts/measure_tabular_models.py` and
`scripts/measure_codebert.py` for the testbed-side code, and their docstrings for
why RAPL hardware counters work automatically there.

## What the project actually implements

This repository is a working research workflow, not a general-purpose app. The current implementation includes:

- loading and cleaning the paired benchmark data from the Energy-Smells dataset
- feature extraction from Python source using `ast` and `tokenize`
- training data construction with pairwise comparisons and randomization to avoid positional bias (and a dedicated check that measures accuracy before vs. after this randomization)
- grouped cross-validation by programming problem to prevent leakage
- models for binary recommendation:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - majority-class baseline
  - frozen CodeBERT-based embedding experiment
- feature configurations:
  - Config A: per-version static features
  - Config B: feature differences
  - Combined: per-version + difference features
- energy/resource measurement for training and inference, repeated multiple times for reliability, using real hardware RAPL counters on the testbed (or CodeCarbon's software estimate as a fallback)
- comparison of model quality vs. measured energy cost and break-even analysis
- final analysis notebooks and saved result artifacts

## Methodology

The project uses the public Energy-Smells benchmark dataset, which contains paired Python implementations of the same programming task, together with measured energy, runtime, and memory values for both versions. The dataset contains 21,428 pairs across 1,232 programming problems.

The classification task is to predict whether the first or second implementation uses less energy. The target label is:

- `energy_winner = 1`: V1 uses less energy
- `energy_winner = 0`: V0 uses less energy

Equal-energy pairs are treated as ties and excluded from training. Each pair's V0/V1 orientation is randomly swapped with probability 0.5 before training, so a model cannot win by learning "the version listed second tends to use less energy" instead of learning from the code itself. `Notebooks/04b_swap_sensitivity_check.ipynb` explicitly measures how much accuracy would have looked inflated without this swap.

The model inputs are static source-code features such as:

- program length
- number of loops
- nesting depth
- conditionals
- function calls
- imports
- other AST-derived counts and code-structure proxies

Measured energy, runtime, and memory are not used as model features because they would leak the label.

## Repository structure

- `Notebooks/`: analysis and modeling pipeline (runs on your laptop)
- `scripts/`: standalone energy-measurement scripts (run on the LRZ testbed)
- `Data/Raw/`: raw benchmark inputs
- `Data/Processed/`: cleaned and feature-engineered datasets and trained model metadata
- `Results/`: evaluation metrics, plots, and measurement outputs
- `experiment_utils.py`: training and evaluation helpers (shared by notebooks and testbed scripts)
- `measurement_utils.py`: energy/resource measurement utilities (shared by notebooks and testbed scripts)

## Notebook workflow (run on your laptop, in order)

1. [01_data_understanding.ipynb](Notebooks/01_data_understanding.ipynb)
   Loads the raw paired benchmark files, validates quality, and writes cleaned data.

2. [02_exploratory_analysis.ipynb](Notebooks/02_exploratory_analysis.ipynb)
   Summarizes energy, runtime, and memory outcomes and problem-level patterns.

3. [03_feature_engineering.ipynb](Notebooks/03_feature_engineering.ipynb)
   Extracts static features, randomly swaps each pair's V0/V1 orientation, and builds the training dataset with pairwise winner labels.

4. [04_model_training_measurment.ipynb](Notebooks/04_model_training_measurment.ipynb)
   **Cells 1–8: quality only.** Trains and evaluates Logistic Regression, Random Forest, and XGBoost on both prepared datasets using problem-grouped cross-validation. Run these cells on your laptop to get accuracy/ROC-AUC — no repetition needed, this is deterministic.
   **Cells 9–10: local energy measurement (optional/legacy).** Measures training and inference resources using software-based monitoring (CodeCarbon). This still works, but the testbed scripts (see below) give more trustworthy hardware-measured numbers and should be treated as the primary source for the thesis's reported energy figures.

5. [04b_swap_sensitivity_check.ipynb](Notebooks/04b_swap_sensitivity_check.ipynb)
   Measures accuracy **before** (original, un-swapped V0/V1 order) and **after** (the randomized order used everywhere else) swapping, for the same models and cross-validation. Added per supervisor feedback.

6. [05_codebert_quality.ipynb](Notebooks/05_codebert_quality.ipynb)
   Trains the frozen CodeBERT embedding model with a Logistic Regression head **once** per dataset, to get accuracy/ROC-AUC quickly without the cost of repeated embedding extraction. Use this for CodeBERT's quality numbers on your laptop.

   The local CodeBERT measurement notebook that used to sit here has moved to
   [Notebooks/archive/](Notebooks/archive/README.md), with a note explaining what replaced it.
   Its quality numbers are produced by step 6 above and its energy numbers by
   `scripts/measure_codebert.py`.

8. [06_final_analysis.ipynb](Notebooks/06_final_analysis.ipynb)
   Reads the saved artifacts for both datasets and model families and evaluates predictive quality, measured energy trade-offs, and break-even points. It distinguishes direct sensor measurements from unavailable energy readings and linear inference extrapolations.

Any `codebert_1024` results and model files still present under `Results/` are historical. They came from an earlier experiment that changed the pretrained positional embeddings, are not part of the current pipeline, and must not be read as current 512-token results.

## Testbed scripts (run on LRZ baltikum/kaunas, not your laptop)

These reuse the exact same `measurement_utils.py` / `experiment_utils.py` functions as the notebooks above — only where they run differs.

- [scripts/measure_tabular_models.py](scripts/measure_tabular_models.py)
  Measures Logistic Regression, Random Forest, and XGBoost training/inference energy, repeated 10 times per model/feature-configuration/dataset, per supervisor feedback.

- [scripts/measure_codebert.py](scripts/measure_codebert.py)
  Measures CodeBERT training/inference energy. One repetition per invocation; ten repetitions were accumulated across separate testbed runs and merged (see `merge_provenance.json`). A single validated repetition takes about 6.1 hours.

- [scripts/measure_feature_extraction.py](scripts/measure_feature_extraction.py)
  Measures the energy of static feature extraction, both over the whole dataset (the one-off cost of preparing training data) and over a sample of pairs (the per-recommendation cost). Without this the tabular models and CodeBERT are costed on different boundaries. The extraction function is copied verbatim from Notebook 03.

- [scripts/measure_tabular_blocks.py](scripts/measure_tabular_blocks.py)
  Re-measures tabular training and inference in blocks of at least 30 s, since a single Logistic Regression fit takes under a second and sits near the resolution of a 30 s polling interval. Ten blocks per model, each idle-paired, so a standard deviation can be reported. Rebuilds the fitted fold models first if they are absent, as they are not tracked in git.

- [scripts/merge_validated_runs.py](scripts/merge_validated_runs.py)
  Merges separate testbed runs into one folder for Notebook 06, renumbering repetitions and recording every included and excluded run in `merge_provenance.json`. Has a `--dry-run` mode. Alters no measured value.

- [scripts/archive_excluded_runs.py](scripts/archive_excluded_runs.py)
  Moves runs that the thesis does not use into `Results/archive_excluded/`, with a README giving the reason for each. Nothing is deleted.

- [scripts/compute_end_to_end_breakeven.py](scripts/compute_end_to_end_breakeven.py)
  Combines the model measurements with the feature-extraction measurements and recomputes break-even on both cost boundaries.

- [scripts/make_thesis_figures.py](scripts/make_thesis_figures.py)
  Regenerates the three thesis figures from the result CSVs and the out-of-fold predictions.

The three scripts below run on the laptop, not the testbed, because they read the parquet data.
They re-use measurements rather than making new ones, and fit nothing:

- [scripts/compute_zero_cost_baselines.py](scripts/compute_zero_cost_baselines.py)
  Scores the strategies that cost nothing to train — keeping the original submission, choosing at
  random, and one-line rules such as "prefer the version with fewer tokens" — so the models can be
  compared against what is free. Also reports what it costs to run both versions and measure them.

- [scripts/recompute_break_even.py](scripts/recompute_break_even.py)
  Recomputes break-even against two references: the status quo, which is what Notebook 06 uses, and
  arbitrary choice, which removes the benchmark's ordering. Writes `Results/break_even_recomputed.csv`.
  Its status-quo rows reproduce Notebook 06 exactly, which is the check that it is correct.

- [scripts/bootstrap_break_even.py](scripts/bootstrap_break_even.py)
  Confidence intervals for the above, resampling whole problems rather than pairs. Writes
  `Results/break_even_bootstrap.csv`.

- [scripts/check_truncation.py](scripts/check_truncation.py)
  How many programs exceed CodeBERT's 512-token window, and whether its accuracy differs between
  pairs that fit and pairs that were cut off. Scores the tabular models on the same split as a
  control, since they read features rather than tokens. Needs the tokeniser, so it runs in the
  project's virtual environment. Writes `Results/<dataset>/truncation.csv`.

- [scripts/check_energy_time_linearity.py](scripts/check_energy_time_linearity.py)
  Fits the dataset's energy against its runtime, which tests the assumption that a saving scales
  with how often the chosen version runs, and then reports how often the faster version of a pair is
  also the lower-energy one, broken down by the size of the energy difference. That second number
  measures how far the dataset's labels can be trusted at each scale. Writes
  `Results/energy_time_linearity.csv` and `Results/label_agreement_by_gap.csv`.

- `scripts/run_*_chunk.sh` and [scripts/run_testbed_measurements.sh](scripts/run_testbed_measurements.sh)
  The bash files passed to `pos commands launch <node> --infile scripts/<file>.sh`. Each sets up a virtual environment, checks that RAPL counters are visible on the node, runs its measurement, and pushes the results back to this repository so they survive the nightly node wipe. Credentials live only in the node's local git config and are never committed.

- [scripts/requirements.txt](scripts/requirements.txt)
  Starter dependency list for the testbed's Python environment. Replace with the exact versions from your laptop (`pip freeze`) before a real measurement run, so the testbed measures the same library versions used for the quality results.

**Prerequisite:** the testbed scripts expect `Data/Processed/` to exist, so Notebooks 01-03 must have been run and their output committed. In practice the node clones this repository, which already contains the processed parquet files. The fitted fold models under `Data/Processed/models/` are *not* committed, so `scripts/measure_tabular_blocks.py` rebuilds them on the node before measuring.

## Data sources and labels

The raw inputs in `Data/Raw/` include:

- `public_validated_energy_results.jsonl`
- `public_significant_energy_diff.jsonl`

The project also recognizes an optional classified-smells dataset, but it is not required for the core recommendation workflow.

The main processed results include:

- cleaned paired benchmark tables
- feature-engineered training datasets
- fold-level model metrics
- out-of-fold predictions
- final analysis CSVs and charts

## Results and artifacts

The project stores generated artifacts in `Results/` and `Data/Processed/`:

- dataset summaries and quality reports
- feature-engineering summaries and manifests
- model performance tables by model and configuration
- fold-level metrics and predictions
- feature importance outputs and ablation experiments
- large energy-difference analysis
- model energy impact vs. baseline comparison
- break-even analysis
- swap-sensitivity (before/after) comparison
- resource/energy measurement summaries and per-run folders (from both local notebook runs and testbed script runs — keep these distinguishable, since local numbers are software estimates and testbed numbers are hardware-measured)

This repository therefore implements the full thesis workflow from data preparation to model comparison and energy trade-off analysis.

## Important note for interpretation

The results are meant to answer a research question, not to provide a production-ready recommender system. The models predict which of two implementations is likely lower-energy; they do not rewrite code or generate an optimized program. The measured resource cost is reported separately from the benchmark outcome analysis and must be interpreted with the selected dataset, feature configuration, and measurement metadata, and with whether it came from a laptop's software estimate or the testbed's hardware measurement.

## Status

The implemented workflow is already present in the repository and includes the data-cleaning, feature-engineering, swap-sensitivity, model-training, measurement, testbed-script, and final-analysis notebooks/scripts and outputs described above.
