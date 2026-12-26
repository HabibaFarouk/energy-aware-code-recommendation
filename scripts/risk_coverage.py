#!/usr/bin/env python3
"""Risk-coverage analysis: what abstaining on low-confidence pairs buys.

A recommender does not have to answer. If it declines the pairs it is least sure
about, the recommendations it does make are better, and each one saves more
energy on average. The question is whether that pays, because abstaining also
means fewer recommendations per pair seen, and the training energy still has to
be repaid.

This script sorts each model's out-of-fold predictions by confidence,
|y_probability - 0.5|, and recomputes accuracy, saving and break-even at
coverage levels from 100 % down to 10 %. Two break-even counts are reported:

  break_even_N_recommendations  recommendations the model must issue
  break_even_N_pairs_seen       pairs it must be shown to issue that many,
                                i.e. the count above divided by coverage

The second is the one a developer feels. A model that answers on a tenth of its
input and repays after 5 recommendations still has to be shown 50 pairs.

Baselines, cost boundaries, scopes, s, l and the break-even formulas are taken
from scripts/recompute_break_even.py so that the 100 % coverage row of this
table reproduces that script exactly. Run from the repository root:

    python scripts/risk_coverage.py

Writes Results/risk_coverage.csv. Reads only; fits nothing.
"""

import math
import sys

import numpy as np
import pandas as pd

from recompute_break_even import (
    DATASETS,
    LARGE_GAP_THRESHOLD_J,
    RESULTS,
    ROOT,
    benefit,
    load_costs,
    payback,
)

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
PROB_COLUMNS = ("y_probability", "y_prob", "probability", "score", "y_score")
PRED_COLUMNS = ("y_pred", "prediction", "predicted", "pred_label",
                "predicted_label", "pred")


def confidence(probability):
    """Distance from the decision boundary, in [0, 0.5]."""
    return np.abs(np.asarray(probability, dtype=float) - 0.5)


def most_confident(conf, coverage):
    """Indices of the most confident ceil(coverage * n) predictions.

    Ties are broken by position so the selection is deterministic, and the
    returned indices are a nested sequence: a lower coverage is always a subset
    of a higher one.
    """
    n = len(conf)
    k = max(1, int(math.ceil(coverage * n)))
    order = np.lexsort((np.arange(n), -conf))
    return order[:k]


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

        pred_col = next((c for c in PRED_COLUMNS if c in oof.columns), None)
        if pred_col is None:
            sys.exit(f"{dataset}: no prediction column. Columns: {list(oof.columns)}")
        prob_col = next((c for c in PROB_COLUMNS if c in oof.columns), None)
        if prob_col is None:
            print(f"skipping {dataset}: no probability column, so confidence "
                  f"cannot be ranked. Columns: {list(oof.columns)}")
            continue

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
                probability = part[prob_col].to_numpy(dtype=float)
                finite = np.isfinite(probability)
                if not finite.any():
                    print(f"  skipping {model}/{config} ({scope_name}): no "
                          f"predicted probabilities, so confidence cannot be ranked")
                    continue
                if not finite.all():
                    print(f"  {model}/{config} ({scope_name}): "
                          f"{int((~finite).sum())} of {len(probability)} pairs have "
                          f"no probability and rank as least confident")
                    probability = np.where(finite, probability, 0.5)
                conf = confidence(probability)

                for coverage in COVERAGES:
                    take = most_confident(conf, coverage)
                    if len(take) == 0:
                        continue
                    for baseline in ("status_quo", "arbitrary"):
                        p, s, l = benefit(predicted[take], winner[take],
                                          e0[take], e1[take], base[take], baseline)
                        net = p * s - (1 - p) * l
                        for bname, (energy, e_inf) in boundaries.items():
                            n_rec = payback(energy, net - e_inf)
                            rows.append({
                                "dataset": dataset,
                                "scope": scope_name,
                                "model": model,
                                "feature_config": config,
                                "baseline": baseline,
                                "cost_boundary": bname,
                                "coverage": coverage,
                                "n_pairs_in_scope": int(len(part)),
                                "n_answered": int(len(take)),
                                "min_confidence_answered": float(conf[take].min()),
                                "accuracy_p": p,
                                "mean_saving_correct_s_j": s,
                                "mean_loss_wrong_l_j": l,
                                "net_per_recommendation_j": net,
                                "training_energy_j": energy,
                                "inference_energy_j_per_pair": e_inf,
                                "break_even_n_optimistic": payback(energy, s - e_inf),
                                "break_even_N_recommendations": n_rec,
                                "break_even_N_pairs_seen":
                                    None if n_rec is None
                                    else int(math.ceil(n_rec / coverage)),
                            })

    if not rows:
        sys.exit("Nothing computed.")
    table = pd.DataFrame(rows)
    out = RESULTS / "risk_coverage.csv"
    table.to_csv(out, index=False)

    show = table.loc[
        table["feature_config"].isin(["config_B", "codebert_embeddings"])
        & table["cost_boundary"].eq("end-to-end")
        & table["scope"].eq("all pairs")
    ]
    for baseline in ("status_quo", "arbitrary"):
        print(f"\n--- baseline: {baseline}, end-to-end, all pairs ---")
        part = show.loc[show["baseline"].eq(baseline)]
        print(part[["dataset", "model", "coverage", "n_answered", "accuracy_p",
                    "net_per_recommendation_j", "break_even_N_recommendations",
                    "break_even_N_pairs_seen"]].to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
