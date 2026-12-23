"""How much code CodeBERT never sees, and whether it matters (reviewer point m8).

The encoder reads at most 512 tokens per version. Longer programs are cut off,
so for those pairs the model is judging code it has only partly read. Chapter 4
reports CodeBERT as the weakest of the four models without establishing how
often that happens.

This tokenises both versions of every pair with the same tokeniser the
measurement used, reports what share exceeds the limit, and then does the part
that decides whether it matters: it splits the out-of-fold predictions into
pairs where neither version was truncated and pairs where at least one was, and
compares CodeBERT's accuracy on the two. If accuracy is the same, truncation is
a footnote. If it is clearly worse on truncated pairs, the 512-token window is
part of why CodeBERT underperforms and belongs in the threats to validity.

The tabular models are scored on the same split as a control: they read static
features, not tokens, so a gap for them would mean long programs are harder in
general rather than that truncation is doing the damage.

Run from the repository root on the machine holding Data/Processed:

    python scripts/check_truncation.py

Writes Results/<dataset>/truncation.csv. Reads only; fits nothing. Needs the
tokeniser, which transformers will take from its local cache if it is there.
"""

import argparse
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

MODEL_NAME = "microsoft/codebert-base"
MAX_TOKENS = 512
KEYS = ["problem_id", "submission_id_v0", "submission_id_v1"]

# where the source text might live, in the order worth trying
SOURCE_FILES = [
    "prepared_training_dataset.parquet",
    "validated_energy_results.parquet",
    "classified_smells.parquet",
]
DATASET_SOURCES = {
    "validated": ["prepared_training_dataset.parquet",
                  "validated_energy_results.parquet",
                  "classified_smells.parquet"],
    "significant": ["prepared_significant_training_dataset.parquet",
                    "significant_energy_diff.parquet",
                    "classified_smells.parquet"],
}


def find_code_columns(frame):
    """Locate the two columns holding the source text of each version."""
    for v0 in frame.columns:
        # the marker is not always a suffix: the dataset uses
        # code_v0_no_empty_lines / code_v1_no_empty_lines
        if "_v0" not in v0:
            continue
        v1 = v0.replace("_v0", "_v1", 1)
        if v1 == v0 or v1 not in frame.columns:
            continue
        if not any(w in v0.lower() for w in ("code", "source", "src", "text", "body")):
            continue
        sample = frame[v0].dropna().head(20)
        if len(sample) and sample.astype(str).str.len().mean() > 40:
            return v0, v1
    return None, None


def load_source(dataset):
    for name in DATASET_SOURCES.get(dataset, SOURCE_FILES):
        path = ROOT / "Data" / "Processed" / name
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        v0, v1 = find_code_columns(frame)
        if v0 and set(KEYS).issubset(frame.columns):
            print(f"  source text: {name} ({v0} / {v1})")
            return frame[KEYS + [v0, v1]].rename(
                columns={v0: "_code0", v1: "_code1"})
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        sys.exit("transformers is not installed in this environment.")
    print(f"loading tokeniser {MODEL_NAME} ...")
    tokeniser = AutoTokenizer.from_pretrained(MODEL_NAME)

    names = [n for n in DATASET_SOURCES if not args.dataset or n == args.dataset]
    for dataset in names:
        print(f"\n=== {dataset} ===")
        source = load_source(dataset)
        if source is None:
            print("  could not find the source text; columns searched:")
            for name in DATASET_SOURCES[dataset]:
                path = ROOT / "Data" / "Processed" / name
                if path.is_file():
                    print(f"   {name}: {list(pd.read_parquet(path).columns)}")
            continue

        counts = {}
        for side in ("_code0", "_code1"):
            texts = source[side].fillna("").astype(str).tolist()
            lengths = []
            step = 500
            for start in range(0, len(texts), step):
                batch = tokeniser(texts[start:start + step],
                                  add_special_tokens=True,
                                  truncation=False)["input_ids"]
                lengths.extend(len(ids) for ids in batch)
                if start % 5000 == 0:
                    print(f"    {side}: {start:,}/{len(texts):,}", end="\r")
            counts[side] = np.asarray(lengths)
            print(" " * 40, end="\r")

        over0 = counts["_code0"] > MAX_TOKENS
        over1 = counts["_code1"] > MAX_TOKENS
        either = over0 | over1
        allcounts = np.concatenate([counts["_code0"], counts["_code1"]])
        print(f"  tokens per version: median {np.median(allcounts):.0f}, "
              f"90th pct {np.quantile(allcounts, 0.9):.0f}, "
              f"99th pct {np.quantile(allcounts, 0.99):.0f}, "
              f"max {allcounts.max():.0f}")
        print(f"  versions over {MAX_TOKENS} tokens: "
              f"{(allcounts > MAX_TOKENS).mean() * 100:.2f}\u2009%")
        print(f"  pairs with at least one version truncated: "
              f"{either.mean() * 100:.2f}\u2009% ({int(either.sum()):,} pairs)")

        source = source.assign(_tok0=counts["_code0"], _tok1=counts["_code1"],
                               _truncated=either)

        # does it cost CodeBERT anything?
        rows = []
        oof_frames = []
        for name in ("model_oof_predictions.parquet",
                     "codebert_oof_predictions.parquet"):
            q = ROOT / "Results" / dataset / name
            if q.is_file():
                oof_frames.append(pd.read_parquet(q))
        if oof_frames:
            oof = pd.concat(oof_frames, ignore_index=True)
            pred_col = next((c for c in ("y_pred", "prediction", "predicted",
                                         "pred_label", "predicted_label", "pred")
                             if c in oof.columns), None)
            label_col = next((c for c in ("y_true", "label", "energy_winner",
                                          "target") if c in oof.columns), None)
            if pred_col and label_col and set(KEYS).issubset(oof.columns):
                merged = oof.merge(source[KEYS + ["_truncated"]], on=KEYS,
                                   how="inner", validate="many_to_one")
                print()
                print(f"  {'model':<34}{'config':<22}{'intact':>9}{'truncated':>11}"
                      f"{'diff':>8}{'n trunc':>9}")
                group_cols = [c for c in ("model", "feature_config")
                              if c in merged.columns]
                for key, part in merged.groupby(group_cols, dropna=False):
                    key = key if isinstance(key, tuple) else (key,)
                    correct = part[pred_col].to_numpy() == part[label_col].to_numpy()
                    trunc = part["_truncated"].to_numpy(dtype=bool)
                    if trunc.sum() == 0 or (~trunc).sum() == 0:
                        continue
                    a_intact = float(correct[~trunc].mean())
                    a_trunc = float(correct[trunc].mean())
                    rows.append({
                        "dataset": dataset,
                        **dict(zip(group_cols, key)),
                        "accuracy_intact": a_intact,
                        "accuracy_truncated": a_trunc,
                        "difference": a_intact - a_trunc,
                        "n_intact": int((~trunc).sum()),
                        "n_truncated": int(trunc.sum()),
                    })
                    name = str(key[0])[:32]
                    cfg = str(key[1])[:20] if len(key) > 1 else ""
                    print(f"  {name:<34}{cfg:<22}{a_intact:>9.3f}{a_trunc:>11.3f}"
                          f"{a_intact - a_trunc:>+8.3f}{int(trunc.sum()):>9,}")
            else:
                print("  could not score the models; OOF columns:", list(oof.columns))

        out_dir = ROOT / "Results" / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = pd.DataFrame(rows) if rows else pd.DataFrame()
        summary.to_csv(out_dir / "truncation.csv", index=False)
        pd.DataFrame({
            "metric": ["median_tokens", "p90_tokens", "p99_tokens", "max_tokens",
                       "share_versions_over_limit", "share_pairs_truncated",
                       "n_pairs"],
            "value": [float(np.median(allcounts)),
                      float(np.quantile(allcounts, 0.9)),
                      float(np.quantile(allcounts, 0.99)),
                      float(allcounts.max()),
                      float((allcounts > MAX_TOKENS).mean()),
                      float(either.mean()), int(len(source))],
        }).to_csv(out_dir / "truncation_summary.csv", index=False)
        print(f"  written to {out_dir}")


if __name__ == "__main__":
    main()
