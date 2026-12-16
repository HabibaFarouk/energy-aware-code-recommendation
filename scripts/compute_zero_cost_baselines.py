"""Zero-cost baselines and the counterfactual for the break-even analysis (reviewer point M1).

The break-even counts in the thesis compare a model against doing nothing, and
credit the model with the full measured saving of every correct recommendation.
That is only the right comparison if a developer without the model saves nothing.
This script measures what the alternatives actually achieve, at no training cost:

  always_v0        keep whichever version came first (the status quo)
  random           choose at random, averaged analytically and by simulation
  fewer_<feature>  choose the version with the smaller value of one static feature

For each strategy it reports accuracy p, the mean saving on correct choices s,
the mean loss on wrong ones l, and the expected net energy per recommendation
p*s - (1-p)*l. A model is only worth its energy if it beats the best of these,
so its break-even count should be computed against that margin, not against zero.

It also writes the "measure both" reference: running both versions once costs
their combined energy and is always correct afterwards, which is the alternative
a developer always has.

Run on the machine that holds Data/Processed (the laptop), from the repository
root:

    python scripts/compute_zero_cost_baselines.py

Writes Results/<dataset>/zero_cost_baselines.csv, measure_both_reference.csv and
gap_distribution.csv. Reads only; fits nothing; changes no measured value.
"""

import argparse
import json
import re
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

DATASETS = {
    "validated": "prepared_training_dataset.parquet",
    "significant": "prepared_significant_training_dataset.parquet",
}

# single-feature rules: pick the version with the smaller value. Only features
# where "smaller" is a plausible guess at "cheaper" are worth testing.
HEURISTIC_FEATURES = [
    "ast_node_count", "token_count", "loc", "loop_count",
    "cyclomatic_complexity", "nested_loop_depth", "max_nesting_depth",
    "function_call_count", "builtin_call_count",
]


def find_energy_columns(frame):
    """Locate the per-version energy columns without assuming their exact names."""
    cols = list(frame.columns)
    for v0, v1 in [(c, c.replace("_v0", "_v1")) for c in cols if c.endswith("_v0")]:
        if v1 not in cols:
            continue
        if re.search(r"energy|joule|_j$", v0, flags=re.I):
            if pd.api.types.is_numeric_dtype(frame[v0]):
                return v0, v1
    return None, None


def strategy_metrics(choice, winner, energy_v0, energy_v1, baseline_energy):
    """Score a strategy exactly as Notebook 06 scores the models.

    choice and winner are 0/1 arrays: which version the strategy picks and which
    one actually uses less energy. Saving is measured against baseline_energy,
    the energy of the originally submitted version, which is what a developer
    keeps if nobody intervenes. A wrong call that recommends keeping the
    original therefore costs nothing, and a correct call to switch saves the
    whole difference. Any other definition puts these strategies on a different
    footing from the models and the two cannot be compared."""
    correct = choice == winner
    chosen_energy = np.where(choice == 1, energy_v1, energy_v0)
    saving = baseline_energy - chosen_energy
    p = float(correct.mean())
    s = float(saving[correct].mean()) if correct.any() else 0.0
    l = float(-saving[~correct].mean()) if (~correct).any() else 0.0
    return {
        "accuracy": p,
        "mean_saving_correct_j": s,
        "mean_loss_wrong_j": l,
        "expected_net_per_recommendation_j": p * s - (1.0 - p) * l,
        "share_recommending_a_switch": float((chosen_energy != baseline_energy).mean()),
        "n_pairs": int(len(choice)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default=None, help="Only this dataset.")
    args = parser.parse_args()

    names = [n for n in DATASETS if not args.dataset or n == args.dataset]
    if not names:
        sys.exit(f"No dataset called {args.dataset!r}. Available: {sorted(DATASETS)}")

    for name in names:
        path = ROOT / "Data" / "Processed" / DATASETS[name]
        if not path.is_file():
            print(f"skipping {name}: {path.name} not found")
            continue
        frame = pd.read_parquet(path)
        print(f"\n=== {name}: {len(frame):,} pairs ===")

        e0_col, e1_col = find_energy_columns(frame)
        if e0_col is None:
            print("Could not identify the per-version energy columns.")
            print("Columns present:")
            for c in frame.columns:
                print("   ", c)
            sys.exit("Tell Claude these column names and it will adjust the script.")
        print(f"energy columns: {e0_col} / {e1_col}")

        if "energy_winner" not in frame.columns:
            sys.exit("energy_winner column is missing; cannot score any strategy.")

        energy_v0 = frame[e0_col].to_numpy(dtype=float)
        energy_v1 = frame[e1_col].to_numpy(dtype=float)
        winner = frame["energy_winner"].to_numpy(dtype=int)

        # Notebook 06's baseline policy: keep whatever was originally submitted
        # as V0, before Notebook 03's random swap. Reproduced here so the
        # strategies below are scored on the same footing as the models.
        if "was_swapped" not in frame.columns:
            print("Columns present:")
            for c in frame.columns:
                print("   ", c)
            sys.exit("was_swapped is missing; cannot reproduce the baseline policy.")
        was_swapped = frame["was_swapped"].to_numpy(dtype=bool)
        baseline_energy = np.where(was_swapped, energy_v1, energy_v0)

        gap = np.abs(energy_v1 - energy_v0)
        rows = []

        # status quo: keep the version that came first
        rows.append({"strategy": "always_v0", "kind": "status quo",
                     **strategy_metrics(np.zeros_like(winner), winner,
                                        energy_v0, energy_v1, baseline_energy)})
        rows.append({"strategy": "always_v1", "kind": "status quo",
                     **strategy_metrics(np.ones_like(winner), winner,
                                        energy_v0, energy_v1, baseline_energy)})

        # random choice, simulated with the project seed
        rng = np.random.default_rng(42)
        rows.append({"strategy": "random_seed42", "kind": "random",
                     **strategy_metrics(rng.integers(0, 2, size=len(winner)),
                                        winner, energy_v0, energy_v1,
                                        baseline_energy)})
                # keeping the original submission is the baseline itself, so by
        # construction it saves and loses nothing. Recorded to make that visible.
        rows.append({"strategy": "keep_original_submission", "kind": "status quo",
                     "accuracy": float((winner == was_swapped.astype(int)).mean()),
                     "mean_saving_correct_j": 0.0,
                     "mean_loss_wrong_j": 0.0,
                     "expected_net_per_recommendation_j": 0.0,
                     "share_recommending_a_switch": 0.0,
                     "n_pairs": int(len(winner))})

        # single-feature rules
        for feat in HEURISTIC_FEATURES:
            c0, c1 = f"{feat}_v0", f"{feat}_v1"
            if c0 not in frame.columns or c1 not in frame.columns:
                continue
            a = frame[c0].to_numpy(dtype=float)
            b = frame[c1].to_numpy(dtype=float)
            # pick v1 when it is strictly smaller; break ties toward v0 so the
            # rule is deterministic and never better than it deserves to be
            choice = (b < a).astype(int)
            m = strategy_metrics(choice, winner, energy_v0, energy_v1,
                                 baseline_energy)
            m["tie_share"] = float((a == b).mean())
            rows.append({"strategy": f"fewer_{feat}", "kind": "single feature", **m})

        out_dir = ROOT / "Results" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows).sort_values(
            "expected_net_per_recommendation_j", ascending=False)
        table.to_csv(out_dir / "zero_cost_baselines.csv", index=False)
        print(table[["strategy", "accuracy",
                     "expected_net_per_recommendation_j"]].to_string(index=False))

        # measure-both reference: run both versions once, then always be right
        cost_both = energy_v0 + energy_v1
        with np.errstate(divide="ignore", invalid="ignore"):
            execs = np.where(gap > 0, np.ceil(cost_both / gap), np.inf)
        finite = execs[np.isfinite(execs)]
        pd.DataFrame([{
            "mean_cost_measure_both_j": float(cost_both.mean()),
            "median_cost_measure_both_j": float(np.median(cost_both)),
            "mean_gap_j": float(gap.mean()),
            "median_gap_j": float(np.median(gap)),
            "median_executions_to_repay_measuring_both": float(np.median(finite)),
            "share_pairs_repaid_within_10_executions": float((execs <= 10).mean()),
            "share_pairs_repaid_within_100_executions": float((execs <= 100).mean()),
            "n_pairs": int(len(gap)),
        }]).to_csv(out_dir / "measure_both_reference.csv", index=False)

                # per-model benefit, from the saved out-of-fold predictions, so the
        # models can be compared with the baselines above on the same pairs and
        # the same definition of saving and loss
        oof_path = out_dir / "model_oof_predictions.parquet"
        extra = [out_dir / "codebert_oof_predictions.parquet"]
        oof_frames = []
        for q in [oof_path, *extra]:
            if q.is_file():
                oof_frames.append(pd.read_parquet(q))
        if oof_frames:
            oof = pd.concat(oof_frames, ignore_index=True)
            keys = ["problem_id", "submission_id_v0", "submission_id_v1"]
            pred_col = next(
                (c for c in ("prediction", "predicted", "y_pred", "pred_label",
                             "predicted_label", "pred")
                 if c in oof.columns), None)
            if pred_col is None or not set(keys).issubset(oof.columns):
                print("Could not score the models from the OOF file.")
                print("OOF columns:", list(oof.columns))
            else:
                                # the OOF file carries its own copies of the energy and label
                # columns, so rename the authoritative ones and drop any clash
                # before merging; otherwise pandas suffixes them and the names
                # below no longer exist
                energies = frame[keys + [e0_col, e1_col, "energy_winner",
                                         "was_swapped"]].rename(
                    columns={e0_col: "_e0", e1_col: "_e1",
                             "energy_winner": "_winner",
                             "was_swapped": "_swapped"})
                oof_slim = oof.drop(columns=[c for c in ("_e0", "_e1", "_winner",
                                                         "_swapped")
                                             if c in oof.columns])
                merged = oof_slim.merge(energies, on=keys, how="inner",
                                        validate="many_to_one")
                model_rows = []
                group_cols = [c for c in ("model", "feature_config")
                              if c in merged.columns]
                for key, part in merged.groupby(group_cols, dropna=False):
                    key = key if isinstance(key, tuple) else (key,)
                    m = strategy_metrics(
                                                part[pred_col].to_numpy(dtype=int),
                        part["_winner"].to_numpy(dtype=int),
                        part["_e0"].to_numpy(dtype=float),
                        part["_e1"].to_numpy(dtype=float),
                        np.where(part["_swapped"].to_numpy(dtype=bool),
                                 part["_e1"].to_numpy(dtype=float),
                                 part["_e0"].to_numpy(dtype=float)))
                    model_rows.append(dict(zip(group_cols, key), **m))
                models = pd.DataFrame(model_rows).sort_values(
                    "expected_net_per_recommendation_j", ascending=False)
                models.to_csv(out_dir / "model_benefit_per_recommendation.csv",
                              index=False)
                best = table["expected_net_per_recommendation_j"].max()
                models["margin_over_best_zero_cost_j"] = (
                    models["expected_net_per_recommendation_j"] - best)
                print()
                print(f"best zero-cost strategy nets {best:.1f} J per recommendation")
                show = [*group_cols, "accuracy", "mean_saving_correct_j",
                        "mean_loss_wrong_j", "expected_net_per_recommendation_j",
                        "margin_over_best_zero_cost_j"]
                print(models[show].to_string(index=False))

        # gap distribution, also needed for M2b
        qs = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        pd.DataFrame({
            "quantile": qs,
            "absolute_energy_difference_j": [float(np.quantile(gap, q)) for q in qs],
        }).to_csv(out_dir / "gap_distribution.csv", index=False)
        print(f"median gap {np.median(gap):.1f} J, "
              f"mean cost of measuring both {cost_both.mean():.1f} J")
        print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
