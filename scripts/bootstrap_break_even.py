"""Bootstrap confidence intervals for the break-even analysis (reviewer point M2b).

Chapter 4 reports p, s, l and the break-even counts as single numbers. They come
from 21,410 pairs over 1,232 problems, so they carry sampling error, and a
difference of a few recommendations between two models may be noise.

This resamples whole problems with replacement, never individual pairs: pairs
from one problem are not independent of each other, and the cross-validation is
grouped by problem for the same reason. For every replicate it recomputes
accuracy, the mean saving and loss, the expected net per recommendation, and
both break-even counts, under both references of Section 3.6. Reported intervals
are percentile intervals.

What the intervals cover: sampling variation in the benefit side only. The
training and inference energies are held at their measured means, because their
own spread is a measurement question, reported separately from the repeated runs.
An interval here therefore answers "would another sample of problems give a
different count", not "would another measurement run".

Run from the repository root on the machine holding Data/Processed:

    python scripts/bootstrap_break_even.py            # 2000 replicates
    python scripts/bootstrap_break_even.py --replicates 500   # quicker

Writes Results/break_even_bootstrap.csv. Reads only; fits nothing.
"""

import argparse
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

sys.path.insert(0, str(ROOT / "scripts"))
try:
    from recompute_break_even import (  # noqa: E402
        DATASETS, LARGE_GAP_THRESHOLD_J, load_costs,
    )
except ImportError:
    sys.exit("scripts/recompute_break_even.py must be present next to this script.")

REPORTED_CONFIGS = ("config_B", "codebert_embeddings")


def ragged_gather(starts, counts, chosen):
    """Row indices for a bootstrap draw of whole groups, without a Python loop."""
    lens = counts[chosen]
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    out = np.ones(total, dtype=np.int64)
    out[0] = starts[chosen[0]]
    if len(chosen) > 1:
        cuts = np.cumsum(lens)[:-1]
        out[cuts] = (starts[chosen[1:]] - starts[chosen[:-1]]
                     - lens[:-1] + 1)
    return np.cumsum(out)


def metrics(predicted, winner, e0, e1, base, baseline):
    correct = predicted == winner
    chosen = np.where(predicted == 1, e1, e0)
    if baseline == "status_quo":
        saving = base - chosen
    else:
        saving = (e0 + e1) / 2.0 - chosen
    p = correct.mean()
    s = saving[correct].mean() if correct.any() else np.nan
    l = -saving[~correct].mean() if (~correct).any() else np.nan
    return float(p), float(s), float(l)


def payback(energy_j, per_rec):
    if not np.isfinite(per_rec) or per_rec <= 0:
        return np.nan
    return float(math.ceil(energy_j / per_rec))


def summarise(name, values, point):
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(values) == 0:
        return {f"{name}": point, f"{name}_ci_low": np.nan, f"{name}_ci_high": np.nan}
    return {
        f"{name}": point,
        f"{name}_ci_low": float(np.percentile(values, 2.5)),
        f"{name}_ci_high": float(np.percentile(values, 97.5)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--all-configs", action="store_true",
                        help="Every feature configuration, not just the reported ones.")
    args = parser.parse_args()

    rows = []
    for dataset, file_name in DATASETS.items():
        path = ROOT / "Data" / "Processed" / file_name
        if not path.is_file():
            print(f"skipping {dataset}: {file_name} not found")
            continue
        frame = pd.read_parquet(path)
        costs, extraction_once, extraction_per_pair, run_name = load_costs(dataset)
        print(f"\n=== {dataset} ({run_name}), {args.replicates} replicates ===")

        keys = ["problem_id", "submission_id_v0", "submission_id_v1"]
        energies = frame[keys + ["result_energy_v0", "result_energy_v1",
                                 "energy_winner", "was_swapped"]].rename(
            columns={"result_energy_v0": "_e0", "result_energy_v1": "_e1",
                     "energy_winner": "_winner", "was_swapped": "_swapped"})
        oof_frames = []
        for name in ("model_oof_predictions.parquet",
                     "codebert_oof_predictions.parquet"):
            q = ROOT / "Results" / dataset / name
            if q.is_file():
                oof_frames.append(pd.read_parquet(q))
        if not oof_frames:
            print(f"skipping {dataset}: no out-of-fold predictions")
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

        selected = merged if args.all_configs else merged.loc[
            merged["feature_config"].isin(REPORTED_CONFIGS)]
        if selected.empty:
            print(f"skipping {dataset}: none of {REPORTED_CONFIGS} present")
            continue

        gap_all = np.abs(selected["_e1"] - selected["_e0"]).to_numpy()
        scopes = {"all pairs": np.ones(len(selected), dtype=bool)}
        if dataset == "validated":
            scopes["large-gap scope"] = gap_all > LARGE_GAP_THRESHOLD_J

        for scope_name, scope_mask in scopes.items():
            scoped = selected.loc[scope_mask]
            # one set of problem draws per scope, shared by every model, so the
            # intervals are paired and two models can be compared on them
            groups = scoped["problem_id"].to_numpy()
            order = np.argsort(groups, kind="stable")
            scoped = scoped.iloc[order]
            groups = groups[order]
            unique, starts, counts = np.unique(groups, return_index=True,
                                               return_counts=True)
            rng = np.random.default_rng(42)
            draws = [rng.integers(0, len(unique), len(unique))
                     for _ in range(args.replicates)]
            n_models = scoped.groupby(["model", "feature_config"]).ngroups
            print(f"  {scope_name}: {len(scoped) // max(n_models, 1):,} pairs per model, "
                  f"{len(unique):,} problems, {n_models} models")

            for (model, config), part in scoped.groupby(["model", "feature_config"]):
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
                # the group layout of this model's rows matches the scope's,
                # because every model predicts on the same pairs
                predicted = part[pred_col].to_numpy(dtype=int)
                winner = part["_winner"].to_numpy(dtype=int)
                e0 = part["_e0"].to_numpy(dtype=float)
                e1 = part["_e1"].to_numpy(dtype=float)
                base = np.where(part["_swapped"].to_numpy(dtype=bool), e1, e0)
                g = part["problem_id"].to_numpy()
                o = np.argsort(g, kind="stable")
                predicted, winner, e0, e1, base = (predicted[o], winner[o],
                                                   e0[o], e1[o], base[o])
                _, m_starts, m_counts = np.unique(g[o], return_index=True,
                                                  return_counts=True)

                for baseline in ("status_quo", "arbitrary"):
                    p0, s0, l0 = metrics(predicted, winner, e0, e1, base, baseline)
                    net0 = p0 * s0 - (1 - p0) * l0
                    reps = {"p": [], "s": [], "l": [], "net": []}
                    for chosen in draws:
                        idx = ragged_gather(m_starts, m_counts, chosen)
                        p, s, l = metrics(predicted[idx], winner[idx], e0[idx],
                                          e1[idx], base[idx], baseline)
                        reps["p"].append(p)
                        reps["s"].append(s)
                        reps["l"].append(l)
                        reps["net"].append(p * s - (1 - p) * l)
                    for bname, (energy, e_inf) in boundaries.items():
                        n_reps = [payback(energy, s - e_inf) for s in reps["s"]]
                        N_reps = [payback(energy, net - e_inf) for net in reps["net"]]
                        row = {
                            "dataset": dataset, "scope": scope_name,
                            "model": model, "feature_config": config,
                            "baseline": baseline, "cost_boundary": bname,
                            "n_pairs": int(len(part)),
                            "n_problems": int(len(m_counts)),
                            "replicates": args.replicates,
                        }
                        row.update(summarise("accuracy_p", reps["p"], p0))
                        row.update(summarise("saving_s_j", reps["s"], s0))
                        row.update(summarise("loss_l_j", reps["l"], l0))
                        row.update(summarise("net_per_recommendation_j",
                                             reps["net"], net0))
                        row.update(summarise("break_even_n", n_reps,
                                             payback(energy, s0 - e_inf)))
                        row.update(summarise("break_even_N", N_reps,
                                             payback(energy, net0 - e_inf)))
                        rows.append(row)

    if not rows:
        sys.exit("Nothing computed.")
    table = pd.DataFrame(rows)
    out = ROOT / "Results" / "break_even_bootstrap.csv"
    table.to_csv(out, index=False)

    for baseline in ("status_quo", "arbitrary"):
        print(f"\n--- baseline: {baseline}, end-to-end ---")
        part = table.loc[table["baseline"].eq(baseline)
                         & table["cost_boundary"].eq("end-to-end")]
        for _, r in part.iterrows():
            print(f"  {r['dataset']:<12}{r['scope']:<18}{str(r['model'])[:28]:<30}"
                  f"p {r['accuracy_p']:.3f} [{r['accuracy_p_ci_low']:.3f},"
                  f"{r['accuracy_p_ci_high']:.3f}]  "
                  f"N {r['break_even_N']:.0f} "
                  f"[{r['break_even_N_ci_low']:.0f},{r['break_even_N_ci_high']:.0f}]")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
