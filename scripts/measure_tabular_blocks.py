"""Re-measure tabular training and inference in blocks long enough for RAPL.

Why this script exists
----------------------
The reviewer's point M4. Fitting Logistic Regression takes well under a second
and costs about 8.7 J. The RAPL counter is polled every 30 s and the idle
baseline is scaled from a separate sample, so a single fit sits near the
resolution of the measurement method, yet Table 4.3 reports it to four decimal
places with no spread. The same applies to every tabular inference measurement.

The fix is the one already used for feature extraction: repeat the task inside
one measured block until the block lasts at least 30 s, measure the block, and
divide by the number of repeats. Each block is paired with an idle sample of
its own length, exactly as before, and ten blocks are measured per model so a
standard deviation can be reported.

Nothing about *what* is measured changes. The training workload is the same
grouped 5-fold cross-validation plus a final full fit that
measurement_utils.run_training_measurements performs, and the inference
workload is the same prediction over the saved fold models. Only the block
length changes.

CodeBERT is not included. Its inference block already runs about 107 s, well
past the threshold, and its training runs for six hours.

Usage on a testbed node
-----------------------
    python3 scripts/measure_tabular_blocks.py                  # both datasets
    python3 scripts/measure_tabular_blocks.py --dataset validated
    python3 scripts/measure_tabular_blocks.py --min-block-seconds 45

The validated dataset is always measured first, so stopping early still leaves
the numbers Table 4.3 needs. Expect roughly one hour per dataset.
"""
import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "Data" / "Processed").is_dir()),
    None,
)
if ROOT is None:
    raise FileNotFoundError(
        "Could not find Data/Processed from this script's location. Copy the full "
        "project onto this node first, keeping the same folder layout."
    )
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.model_selection import GroupKFold  # noqa: E402

from measurement_utils import (  # noqa: E402
    MODEL_NAMES,
    _paired_idle,
    _sample_workload_with_codecarbon,
    _write_csv_new,
    export_saved_group_fold_models,
    initialize_resource_experiment,
)

BLOCKS_PER_MODEL = 10
MIN_BLOCK_SECONDS = 30.0
INFERENCE_SAMPLE_PAIRS = 100


def _calibrate(callable_, min_block_seconds):
    """How many repeats make a block of at least min_block_seconds."""
    started = time.perf_counter()
    callable_()
    one = time.perf_counter() - started
    if one <= 0:
        return 1, 0.0
    return max(1, int(min_block_seconds / one) + 1), one


def _measure_blocks(label, work, repeats, state, dataset, model_name, task):
    """Ten measured blocks of `repeats` repetitions each, every one idle-paired."""
    rows = []
    for block in range(1, BLOCKS_PER_MODEL + 1):
        def whole_block():
            for _ in range(repeats):
                work()

        measurement, _ = _sample_workload_with_codecarbon(
            whole_block,
            state["energy_counter"],
            state["logical_cores"],
            state["sampling_interval_seconds"],
        )
        measurement.update({
            "dataset": dataset["dataset_name"],
            "model": model_name,
            "feature_config": dataset["feature_config"],
            "task": task,
            "repetition": block,
            "repeats_per_block": repeats,
            "min_block_seconds": MIN_BLOCK_SECONDS,
            "measurement_device": "cpu",
        })
        idle = _paired_idle(
            measurement["elapsed_seconds"], dataset, model_name,
            dataset["feature_config"], task, block,
        )
        net = None
        if (measurement["actual_energy_joules"] is not None
                and idle["actual_energy_joules"] is not None):
            net = measurement["actual_energy_joules"] - idle["actual_energy_joules"]
        measurement["idle_baseline_energy_joules"] = idle["actual_energy_joules"]
        measurement["net_actual_energy_joules"] = net
        measurement["net_energy_joules_per_repeat"] = (
            net / repeats if net is not None else None
        )
        measurement["seconds_per_repeat"] = measurement["elapsed_seconds"] / repeats
        rows.append(measurement)
        rows.append(idle)
        print(f"      block {block:2d}: {measurement['elapsed_seconds']:6.1f}s  "
              f"net/repeat {'n/a' if net is None else format(net / repeats, '.4f')} J")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default=None,
                        help="Measure only this dataset. Default: all of them, "
                             "validated first.")
    parser.add_argument("--min-block-seconds", type=float, default=MIN_BLOCK_SECONDS)
    args = parser.parse_args()

        # The repository does not ship the fitted fold models: *.joblib is
    # gitignored because of their size, so they have to be fitted on the node.
    # A node may also still hold a checkout from an earlier run, whose models
    # were pickled by a different scikit-learn and do not load here (the
    # decision-tree layout changed between 1.9 and 1.10). Since
    # export_saved_group_fold_models reuses any model file it finds rather than
    # refitting, those have to be removed first. training_metadata.json is kept,
    # because the exporter reads the feature configuration, hyperparameters and
    # seeds from it, and the fold assignment still comes from the saved
    # out-of-fold predictions, so the folds are the ones the thesis reports.
    # All of this happens before any measured block and cannot affect the
    # energy figures.
    # Only the configuration named in each dataset's training_metadata.json can
    # be refitted here, because export_saved_group_fold_models builds that one
    # and no other. The fold models of the remaining configurations come from
    # the repository and were pickled by an older scikit-learn, so they cannot
    # be loaded in this environment -- but initialize_resource_experiment only
    # checks that they exist, and this script measures the configuration that
    # Chapter 4 reports, so they are left in place. Deleting them would leave
    # nothing to rebuild them from and the run would stop before measuring.
    models_root = ROOT / "Data" / "Processed" / "models"
    # Which configuration to rebuild: the one being measured when --dataset names
    # it, otherwise the one each dataset records as selected. These are not always
    # the same -- the validated dataset records config_B while the high-difference
    # subset records combined -- so measuring config_B on the subset needs the
    # override, or the stale models of the recorded configuration are loaded.
    overrides = {}
    if args.dataset and "/" in args.dataset:
        dataset_part, config_part = args.dataset.split("/", 1)
        overrides[dataset_part] = config_part
    for metadata_path in sorted(models_root.glob("*/training_metadata.json")):
        dataset_name = metadata_path.parent.name
        recorded = json.loads(metadata_path.read_text(encoding="utf-8"))["feature_config"]
        target = overrides.get(dataset_name, recorded)
        stale = metadata_path.parent / target / "fold_models"
        if stale.is_dir():
            print(f"Refitting {dataset_name}/{target} in this environment")
            shutil.rmtree(stale)
    export_saved_group_fold_models(ROOT, feature_config_overrides=overrides)
    print("Fold models ready.\n")

    state = initialize_resource_experiment(
        ROOT,
        training_repetitions=BLOCKS_PER_MODEL,
        inference_repetitions=BLOCKS_PER_MODEL,
        inference_passes=1,
        inference_sample_pairs=INFERENCE_SAMPLE_PAIRS,
        sampling_interval_seconds=0.1,
    )
    run_root = state["run_root"]
    print("=" * 72)
    print("Blocked tabular measurement (reviewer point M4)")
    print("Run directory:", run_root)
    print("Energy source:", state["energy_counter"].backend or "UNAVAILABLE")
    if state["energy_counter"].backend is None:
        print("WARNING: no hardware counter found. Stop and pick another node.")
    print(f"Blocks per model: {BLOCKS_PER_MODEL}, minimum block "
          f"{args.min_block_seconds:g}s, each idle-paired.")
    print("=" * 72)

    # validated first, so stopping early still yields what Table 4.3 needs
    names = sorted(state["datasets"], key=lambda n: (n != "validated", n))
    if args.dataset:
        names = [n for n in names if n == args.dataset]
        if not names:
            sys.exit(f"No dataset called {args.dataset!r}. "
                     f"Available: {sorted(state['datasets'])}")

    started_at = datetime.now().astimezone()
    try:
        for name in names:
            dataset = state["datasets"][name]
            print(f"\n--- {name} ({dataset['feature_config']}) ---")

            fold_inputs = {
                fold: frame[dataset["feature_columns"]].astype(float)
                for fold, frame in dataset["fold_data"].items()
            }

            for model_name in MODEL_NAMES:
                # ---------- training ----------
                def train_once(model_name=model_name, dataset=dataset):
                    X, y, groups = dataset["X"], dataset["y"], dataset["groups"]
                    for train_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups):
                        model = state["model_factories"][model_name]()
                        model.fit(X.iloc[train_idx], y.iloc[train_idx])
                        val_X = X.iloc[val_idx]
                        model.predict(val_X)
                        if hasattr(model, "predict_proba"):
                            model.predict_proba(val_X)
                    final = state["model_factories"][model_name]()
                    final.fit(X, y)

                repeats, one = _calibrate(train_once, args.min_block_seconds)
                print(f"  {model_name} training: one pass {one:.2f}s "
                      f"-> {repeats} per block")
                rows = _measure_blocks("training", train_once, repeats, state,
                                       dataset, model_name, "training")
                out = run_root / name / dataset["feature_config"] / "training_blocks"
                out.mkdir(parents=True, exist_ok=True)
                _write_csv_new(out / f"{model_name}.csv", pd.DataFrame(rows))

                # ---------- inference ----------
                fold_models = {
                    fold: joblib.load(dataset["fold_model_dir"]
                                      / f"{model_name}_fold_{fold}.joblib")
                    for fold in dataset["fold_data"]
                }

                def predict_once(fold_models=fold_models):
                    for fold, X_test in fold_inputs.items():
                        model = fold_models[fold]
                        if hasattr(model, "predict_proba"):
                            model.predict_proba(X_test)
                        else:
                            model.predict(X_test)

                repeats, one = _calibrate(predict_once, args.min_block_seconds)
                print(f"  {model_name} inference: one pass {one:.4f}s "
                      f"-> {repeats} per block")
                rows = _measure_blocks("inference", predict_once, repeats, state,
                                       dataset, model_name, "inference")
                out = run_root / name / dataset["feature_config"] / "inference_blocks"
                out.mkdir(parents=True, exist_ok=True)
                _write_csv_new(out / f"{model_name}.csv", pd.DataFrame(rows))
    finally:
        state["energy_counter"].close()

    elapsed = (datetime.now().astimezone() - started_at).total_seconds() / 60
    print(f"\nDone in {elapsed:.0f} min. Results under: {run_root}")
    print("Pull them with git and I will recompute Table 4.3 with SD and durations.")


if __name__ == "__main__":
    main()
