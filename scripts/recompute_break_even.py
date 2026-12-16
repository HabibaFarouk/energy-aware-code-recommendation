"""Recompute break-even against two baselines (reviewer point M1).

Notebook 06 measures the energy a recommendation saves against one baseline:
keeping whatever was originally submitted as V0. In the Energy-Smells dataset
that original is the less efficient version most of the time, so moving away
from it saves energy whether or not the prediction is any good. Measured here,
keeping the original is the wrong choice on 59 % of the validated pairs and
78 % of the high-difference subset, and a coin flip already captures most of
the saving that the models are credited with.

This script reports break-even under that baseline and under a second one:

  status_quo  the original submission is kept unless the model says otherwise.
              What Notebook 06 computes, kept so the two can be compared.
  arbitrary   the developer has one of the two versions with equal probability.
              Saving is the chosen version's energy against the average of the
              two, so the dataset's ordering cancels and what is left is the
              model's ability to tell the pair apart.

Both use the formulas of Section 3.6 unchanged:

    n = ceil(E / (s - e_inf))                       optimistic, correct only
    N = ceil(E / (p*s - (1-p)*l - e_inf))           conservative

with s, l and p taken from each model's own out-of-fold predictions.

Run from the repository root on the machine holding Data/Processed:

    python scripts/recompute_break_even.py

Writes Results/break_even_recomputed.csv. Reads only; fits nothing.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents)
     if (p / "Data" / "Processed").is_dir()),
    None,
)
if ROOT is None:
    sys.exit("Run this from inside the repository (Data/Processed must exist).")

RESULTS = ROOT / "Results"
MEASUREMENTS = RESULTS / "resource_measurements"
DATASETS = {
    "validated": "prepared_training_dataset.parquet",
    "significant": "prepared_significant_training_dataset.parquet",
}
LARGE_GAP_THRESHOLD_J = 50.0


def newest(pattern, must_contain=None):
    """Newest measurement folder matching pattern, optionally containing a path."""
    candidates = sorted(MEASUREMENTS.glob(pattern), reverse=True)
    for folder in candidates:
        if must_contain is None or (folder / must_contain).exists():
            return folder
    return None


def mean_of(frame, column, **filters):
    part = frame
    for key, value in filters.items():
        if key in part.columns:
            part = part.loc[part[key].astype(str).eq(str(value))]
    values = pd.to_numeric(part.get(column), errors="coerce").dropna()
    return float(values.mean()) if len(values) else None


def load_costs(dataset):
    """Training energy per model/config and inference energy per pair."""
    merged = newest("*_merged_testbed", f"{dataset}/training")
    if merged is None:
        sys.exit(f"No merged testbed run with {dataset}/training found.")
    train = pd.read_csv(merged / dataset / "training" / "training_repetitions.csv")
    infer = pd.read_csv(merged / dataset / "inference" / "inference_repetitions.csv")

    costs = {}
    for (model, config), _ in train.groupby(["model", "feature_config"]):
        e_train = mean_of(train, "net_actual_energy_joules",
                          model=model, feature_config=config)
        e_inf = mean_of(infer, "net_actual_energy_joules_per_pair",
                        model=model, feature_config=config)
        if e_train is not None and e_inf is not None:
            costs[(model, config)] = (e_train, e_inf)

    cb_dir = merged / "codebert" / dataset
    if cb_dir.is_dir():
        cb_train = pd.read_csv(cb_dir / "training_measurements.csv")
        cb_infer = pd.read_csv(cb_dir / "inference_measurements.csv")
        e_train = mean_of(cb_train, "net_actual_energy_joules")
        e_inf = mean_of(cb_infer, "net_actual_energy_joules_per_pair")
        name = str(cb_train["model"].iloc[0]) if "model" in cb_train else "codebert"
        config = (str(cb_train["feature_config"].iloc[0])
                  if "feature_config" in cb_train else "codebert_embeddings")
        if e_train is not None and e_inf is not None:
            costs[(name, config)] = (e_train, e_inf)

    # feature extraction: a one-off cost for the whole dataset, and a per-pair
    # cost at recommendation time. Only the tabular models pay it; CodeBERT's
    # encoding is already inside its own measurement.
    feat_run = newest("*", f"features/{dataset}")
    extraction_once = extraction_per_pair = 0.0
    if feat_run is not None:
        ft = pd.read_csv(feat_run / "features" / dataset / "training_measurements.csv")
        extraction_once = mean_of(ft, "net_actual_energy_joules") or 0.0
        per_pair = mean_of(ft, "net_energy_joules_per_pair")
        if per_pair is None:
            fi = feat_run / "features" / dataset / "inference_measurements.csv"
            if fi.is_file():
                per_pair = mean_of(pd.read_csv(fi), "net_actual_energy_joules_per_pair")
        extraction_per_pair = per_pair or 0.0
    return costs, extraction_once, extraction_per_pair, merged.name


def benefit(predicted, winner, e_v0, e_v1, baseline_energy, baseline):
    """p, s and l for one model under one baseline."""
    correct = predicted == winner
    chosen = np.where(predicted == 1, e_v1, e_v0)
    if baseline == "status_quo":
        saving = baseline_energy - chosen
    elif baseline == "arbitrary":
        saving = (e_v0 + e_v1) / 2.0 - chosen
    else:
        raise ValueError(baseline)
    p = float(correct.mean())
    s = float(saving[correct].mean()) if correct.any() else float("nan")
    l = float(-saving[~correct].mean()) if (~correct).any() else float("nan")
    return p, s, l


def payback(energy_j, per_recommendation_j):
    if not np.isfinite(per_recommendation_j) or per_recommendation_j <= 0:
        return None
    return int(math.ceil(energy_j / per_recommendation_j))


def main():
    rows = []
    for dataset, file_name in DATASETS.items():
        path = ROOT / "Data" / "Processed" / file_name
        if not path.is_file():
            print(f"skipping {dataset}: {file_name} not found")
            continue
        frame = pd.read_parquet(path)
        for column in ("result_energy_v0", "result_energy_v1",
                       "energy_winner", "was_swapped"):
            if column not in frame.columns:
                sys.exit(f"{dataset}: column {column} is missing.")

        costs, extraction_once, extraction_per_pair, run_name = load_costs(dataset)
        print(f"\n=== {dataset} ({run_name}) ===")
        print(f"feature extraction: {extraction_once:.1f} J once, "
              f"{extraction_per_pair:.4f} J per pair")

        keys = ["problem_id", "submission_id_v0", "submission_id_v1"]
        energies = frame[keys + ["result_energy_v0", "result_energy_v1",
                                 "energy_winner", "was_swapped"]].rename(
            columns={"result_energy_v0": "_e0", "result_energy_v1": "_e1",
                     "energy_winner": "_winner", "was_swapped": "_swapped"})

        oof_frames = []
        for name in ("model_oof_predictions.parquet",
                     "codebert_oof_predictions.parquet"):
            q = RESULTS / dataset / name
            if q.is_file():
                oof_frames.append(pd.read_parquet(q))
        if not oof_frames:
            print(f"skipping {dataset}: no out-of-fold predictions found")
            continue
        oof = pd.concat(oof_frames, ignore_index=True)
        pred_col = next((c for c in ("y_pred", "prediction", "predicted",
                                     "pred_label", "predicted_label", "pred")
                         if c in oof.columns), None)
        if pred_col is None:
            sys.exit(f"{dataset}: no prediction column. Columns: {list(oof.columns)}")
        oof = oof.drop(columns=[c for c in ("_e0", "_e1", "_winner", "_swapped")
                                if c in oof.columns])
        merged = oof.merge(energies, on=keys, how="inner", validate="many_to_one")

        gap = np.abs(merged["_e1"] - merged["_e0"])
        scopes = {"all pairs": np.ones(len(merged), dtype=bool)}
        if dataset == "validated":
            scopes["large-gap scope"] = (gap > LARGE_GAP_THRESHOLD_J).to_numpy()

        for (model, config), part_all in merged.groupby(["model", "feature_config"]):
            if (model, config) not in costs:
                continue
            e_train, e_inf_model = costs[(model, config)]
            is_codebert = "codebert" in str(model).lower()
            boundaries = {
                "model-only": (e_train, e_inf_model),
                "end-to-end": (e_train, e_inf_model) if is_codebert else
                              (e_train + extraction_once,
                               e_inf_model + extraction_per_pair),
            }
            index = part_all.index
            for scope_name, mask_all in scopes.items():
                mask = pd.Series(mask_all, index=merged.index).loc[index].to_numpy()
                part = part_all.loc[mask]
                if len(part) == 0:
                    continue
                predicted = part[pred_col].to_numpy(dtype=int)
                winner = part["_winner"].to_numpy(dtype=int)
                e0 = part["_e0"].to_numpy(dtype=float)
                e1 = part["_e1"].to_numpy(dtype=float)
                base = np.where(part["_swapped"].to_numpy(dtype=bool), e1, e0)
                for baseline in ("status_quo", "arbitrary"):
                    p, s, l = benefit(predicted, winner, e0, e1, base, baseline)
                    for bname, (energy, e_inf) in boundaries.items():
                        rows.append({
                            "dataset": dataset,
                            "scope": scope_name,
                            "model": model,
                            "feature_config": config,
                            "baseline": baseline,
                            "cost_boundary": bname,
                            "n_pairs": int(len(part)),
                            "accuracy_p": p,
                            "mean_saving_correct_s_j": s,
                            "mean_loss_wrong_l_j": l,
                            "net_per_recommendation_j": p * s - (1 - p) * l,
                            "training_energy_j": energy,
                            "inference_energy_j_per_pair": e_inf,
                            "break_even_n_optimistic": payback(energy, s - e_inf),
                            "break_even_N_conservative": payback(
                                energy, p * s - (1 - p) * l - e_inf),
                        })

    if not rows:
        sys.exit("Nothing computed.")
    table = pd.DataFrame(rows)
    out = RESULTS / "break_even_recomputed.csv"
    table.to_csv(out, index=False)

    show = table.loc[table["feature_config"].isin(["config_B", "codebert_embeddings"])]
    for baseline in ("status_quo", "arbitrary"):
        print(f"\n--- baseline: {baseline} (config B) ---")
        part = show.loc[show["baseline"].eq(baseline)]
        print(part[["dataset", "scope", "model", "cost_boundary", "accuracy_p",
                    "mean_saving_correct_s_j", "mean_loss_wrong_l_j",
                    "net_per_recommendation_j", "break_even_n_optimistic",
                    "break_even_N_conservative"]].to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
