"""Combine the model measurements with the feature-extraction measurements to
give end-to-end energy costs and break-even counts.

Why this is a separate step
---------------------------
Notebook 06 costs each model from the point where its input already exists. For
CodeBERT that is honest, because its measured training and inference energy
already include encoding the source code with the transformer. For the tabular
models it is not: they were measured starting from features that Notebook 03
had already extracted, so the work of turning source code into those 15 numbers
was never counted. The run metadata says so in as many words -- "Prediction-time
feature extraction is excluded because engineered features are prepared by
Notebook 03".

This script closes that gap. It reads the model-only figures that Notebook 06
writes, reads the feature-extraction measurements, and reports both:

  model-only   what Notebook 06 already reports, unchanged
  end-to-end   source code in, prediction out, for every model on the same
               boundary

For the tabular models, end-to-end training energy is the model's training
energy plus one full pass of feature extraction over the dataset, and
end-to-end inference energy per pair is the model's inference energy plus the
extraction of one pair. CodeBERT's two figures are identical, because encoding
is already inside its measurement; that is the point of the comparison, not an
omission.

Break-even is then recomputed from the thesis's own formulas, using each
model's own s and l:

    n = ceil( E_train / (s - e_inf) )
    N = ceil( E_train / (p*s - (1-p)*l - e_inf) )

Usage
-----
    python3 scripts/compute_end_to_end_breakeven.py
    python3 scripts/compute_end_to_end_breakeven.py --feature-run <run_id>

Writes Results/break_even_end_to_end.csv and prints the table.
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = next((p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "Results").is_dir()), None)
if ROOT is None:
    sys.exit("Could not find the project's Results/ folder.")
RESULTS = ROOT / "Results"
MEASUREMENTS = RESULTS / "resource_measurements"

HEADLINE_CONFIGS = {"combined", "codebert_embeddings"}


def _find_feature_run(explicit):
    """The newest run folder that holds feature-extraction measurements."""
    if explicit:
        path = MEASUREMENTS / explicit
        if not (path / "features").is_dir():
            sys.exit(f"{explicit} has no features/ folder.")
        return path
    candidates = sorted(p for p in MEASUREMENTS.glob("*/features") if p.is_dir())
    if not candidates:
        sys.exit(
            "No feature-extraction measurements found under\n  "
            f"{MEASUREMENTS}\nRun scripts/measure_feature_extraction.py on a testbed "
            "node first, then git pull."
        )
    return candidates[-1].parent


def _net(frame, task):
    """Mean net energy of one task's rows, and how many repetitions that was."""
    rows = frame[frame["task"] == task]
    values = pd.to_numeric(rows["net_actual_energy_joules"], errors="coerce").dropna()
    if values.empty:
        sys.exit(f"No net energy values for task '{task}'. Did the run finish?")
    return values.mean(), values.std(), len(values)


def _extraction_costs(run_dir, dataset):
    """(full-dataset extraction J, per-pair extraction J) for one dataset."""
    base = run_dir / "features" / dataset
    train_csv, infer_csv = base / "training_measurements.csv", base / "inference_measurements.csv"
    if not train_csv.is_file() or not infer_csv.is_file():
        return None
    train = pd.read_csv(train_csv)
    full_mean, full_sd, full_n = _net(train, "feature_extraction_training")

    infer = pd.read_csv(infer_csv)
    rows = infer[infer["task"] == "feature_extraction_inference"]
    per_pair = pd.to_numeric(rows["net_energy_joules_per_pair"], errors="coerce").dropna()
    if per_pair.empty:
        sys.exit(f"No per-pair extraction energy for {dataset}.")
    return {
        "full_j": full_mean, "full_sd": full_sd, "full_n": full_n,
        "pair_j": per_pair.mean(), "pair_sd": per_pair.std(), "pair_n": len(per_pair),
    }


def _break_even(e_train, e_inf, p, s, l):
    """The thesis's two formulas. None where the model never pays back."""
    dn, dN = s - e_inf, p * s - (1 - p) * l - e_inf
    n = math.ceil(e_train / dn) if dn > 0 else None
    N = math.ceil(e_train / dN) if dN > 0 else None
    return n, N


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--feature-run", default=None,
                        help="Run id of the feature-extraction measurements. "
                             "Default: the newest one found.")
    parser.add_argument("--all-configs", action="store_true",
                        help="Include every feature configuration, not only the "
                             "ones reported in the thesis.")
    args = parser.parse_args()

    be_path = RESULTS / "break_even_analysis.csv"
    if not be_path.is_file():
        sys.exit(f"Not found: {be_path}\nRe-run Notebook 06 first.")
    be = pd.read_csv(be_path)
    if not args.all_configs:
        be = be[be["feature_config"].isin(HEADLINE_CONFIGS)]

    run_dir = _find_feature_run(args.feature_run)
    print(f"Feature-extraction run: {run_dir.name}")
    print(f"Break-even source     : {be_path.name}\n")

    extraction = {}
    for dataset in sorted(be["dataset"].dropna().unique()):
        cost = _extraction_costs(run_dir, dataset)
        if cost is None:
            print(f"  !! no feature-extraction measurements for '{dataset}'; "
                  "its tabular rows stay model-only.")
            continue
        extraction[dataset] = cost
        print(f"  {dataset}: full-dataset extraction "
              f"{cost['full_j']:,.1f} J (sd {cost['full_sd']:,.1f}, n={cost['full_n']}), "
              f"per pair {cost['pair_j']:.4f} J (n={cost['pair_n']})")
    print()

    out = []
    for _, r in be.iterrows():
        if pd.isna(r["training_energy_j_per_full_fit"]):
            continue  # majority baseline has no trained model
        is_codebert = r["model_family"] == "codebert"
        cost = extraction.get(r["dataset"])
        add_train = 0.0 if (is_codebert or cost is None) else cost["full_j"]
        add_pair = 0.0 if (is_codebert or cost is None) else cost["pair_j"]

        e_train = r["training_energy_j_per_full_fit"]
        e_inf = r["inference_energy_j_per_pair"]
        p, s, l = (r["p_accuracy_in_scope"], r["s_mean_saving_when_correct_j"],
                   r["l_mean_loss_when_incorrect_j"])
        n0, N0 = _break_even(e_train, e_inf, p, s, l)
        n1, N1 = _break_even(e_train + add_train, e_inf + add_pair, p, s, l)
        out.append({
            "dataset": r["dataset"], "model": r["model"],
            "feature_config": r["feature_config"], "pair_scope": r["pair_scope"],
            "training_energy_model_only_j": e_train,
            "feature_extraction_training_j": add_train,
            "training_energy_end_to_end_j": e_train + add_train,
            "inference_energy_model_only_j_per_pair": e_inf,
            "feature_extraction_j_per_pair": add_pair,
            "inference_energy_end_to_end_j_per_pair": e_inf + add_pair,
            "p_accuracy_in_scope": p,
            "s_mean_saving_when_correct_j": s,
            "l_mean_loss_when_incorrect_j": l,
            "n_model_only": n0, "N_model_only": N0,
            "n_end_to_end": n1, "N_end_to_end": N1,
            "extraction_applies": not is_codebert and cost is not None,
        })

    frame = pd.DataFrame(out)
    target = RESULTS / "break_even_end_to_end.csv"
    frame.to_csv(target, index=False)

    show = frame[frame["pair_scope"] == "all_non_tied_pairs"] if "pair_scope" in frame else frame
    print("Break-even, all non-tied pairs (model-only -> end-to-end):\n")
    for dataset in sorted(show["dataset"].unique()):
        print(f"  {dataset}")
        for _, r in show[show["dataset"] == dataset].iterrows():
            mark = "" if r["extraction_applies"] else "   (encoding already included)"
            print(f"    {r['model'][:46]:<46} "
                  f"E {r['training_energy_model_only_j']:>10,.0f} -> {r['training_energy_end_to_end_j']:>10,.0f} J   "
                  f"n {str(r['n_model_only']):>5} -> {str(r['n_end_to_end']):>5}   "
                  f"N {str(r['N_model_only']):>5} -> {str(r['N_end_to_end']):>5}{mark}")
        print()
    print(f"Written: {target}")


if __name__ == "__main__":
    main()
