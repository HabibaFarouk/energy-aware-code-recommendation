"""Energy against runtime: assumption 3, and how far the labels can be trusted.

Section 3.6 assumes that a recommendation's saving scales linearly with the
number of times the chosen version is executed, and Figure 4.3 is drawn from
that assumption. Testing it by executing the programs is not possible here: the
dataset ships source code and measured energy but not the problem inputs, and
the programs read from standard input.

The dataset does report runtime beside energy for every version, which allows
the assumption to be tested indirectly and on the whole corpus rather than on a
sample. If each execution costs a fixed amount plus an amount proportional to
its runtime, then n executions cost n times one execution and the assumption
holds exactly. What would break it is a large fixed cost that gets amortised
when the same work is done inside one invocation instead of n.

So this fits energy against runtime over every measured execution and reports
the slope (the implied average power), the intercept (the fixed per-execution
cost), how much of the variance runtime explains, and the spread of implied
power. A near-proportional fit with a small intercept supports the assumption;
a large intercept bounds how far it can be pushed.

Run from the repository root:

    python scripts/check_energy_time_linearity.py

It then asks a second question that falls out of the same two columns. Energy
and runtime were recorded from the same executions, and power turns out to be
nearly constant, so the faster version of a pair should also be the
lower-energy one. Where the two disagree, at least one of them is noise. Broken
down by the size of the energy difference, that disagreement rate is a direct
measure of how far the dataset's labels can be trusted at each scale, obtained
without any assumption about the models.

Writes Results/energy_time_linearity.csv and Results/label_agreement_by_gap.csv.
Reads only; measures nothing.
"""

import json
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

SOURCES = {
    "validated": "Data/Raw/public_validated_energy_results.jsonl",
    "significant": "Data/Raw/public_significant_energy_diff.jsonl",
}


GAP_BINS = [(0.0, 1.0), (1.0, 5.0), (5.0, 20.0), (20.0, 50.0),
            (50.0, 200.0), (200.0, 1000.0), (1000.0, float("inf"))]
GAP_LABELS = ["<1 J", "1-5 J", "5-20 J", "20-50 J", "50-200 J",
              "200-1000 J", ">1 kJ"]


def agreement_by_gap(path):
    """How often the faster version is also the lower-energy one, by gap size."""
    counts = [0] * len(GAP_BINS)
    agrees = [0] * len(GAP_BINS)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            e0, e1 = record.get("result_energy_v0"), record.get("result_energy_v1")
            t0, t1 = record.get("result_time_v0"), record.get("result_time_v1")
            if None in (e0, e1, t0, t1):
                continue
            e0, e1, t0, t1 = float(e0), float(e1), float(t0), float(t1)
            # a tie in either quantity has no winner to compare
            if e0 == e1 or t0 == t1:
                continue
            gap = abs(e1 - e0)
            for i, (low, high) in enumerate(GAP_BINS):
                if low <= gap < high:
                    counts[i] += 1
                    if (e1 < e0) == (t1 < t0):
                        agrees[i] += 1
                    break
    return counts, agrees


def collect(path):
    energy, runtime = [], []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            for side in ("v0", "v1"):
                e = record.get(f"result_energy_{side}")
                t = record.get(f"result_time_{side}")
                if e is None or t is None:
                    continue
                e, t = float(e), float(t)
                if t > 0 and e > 0:
                    energy.append(e)
                    runtime.append(t)
    return np.asarray(energy), np.asarray(runtime)


def main():
    rows = []
    agreement_rows = []
    for name, rel in SOURCES.items():
        path = ROOT / rel
        if not path.is_file():
            print(f"skipping {name}: {rel} not found")
            continue
        energy, runtime = collect(path)
        if len(energy) == 0:
            print(f"skipping {name}: no usable rows")
            continue

        slope, intercept = np.polyfit(runtime, energy, 1)
        predicted = intercept + slope * runtime
        r2 = 1.0 - ((energy - predicted) ** 2).sum() / (
            (energy - energy.mean()) ** 2).sum()
        # power implied by each execution on its own
        power = energy / runtime
        q1, med, q3 = np.quantile(power, [0.25, 0.5, 0.75])

        print(f"\n=== {name} ===")
        print(f"  {len(energy):,} measured executions")
        print(f"  energy = {intercept:.1f} J + {slope:.3f} J/s x runtime")
        print(f"  R^2 = {r2:.4f}")
        print(f"  intercept is {intercept / energy.mean() * 100:.2f}% of the mean energy "
              f"({energy.mean():.1f} J)")
        print(f"  implied power: median {med:.2f} W, quartiles {q1:.2f}-{q3:.2f} W")

        rows.append({
            "dataset": name,
            "executions": int(len(energy)),
            "intercept_j": float(intercept),
            "slope_j_per_s": float(slope),
            "r_squared": float(r2),
            "mean_energy_j": float(energy.mean()),
            "mean_runtime_s": float(runtime.mean()),
            "intercept_share_of_mean_energy": float(intercept / energy.mean()),
            "implied_power_median_w": float(med),
            "implied_power_q1_w": float(q1),
            "implied_power_q3_w": float(q3),
        })

        counts, agrees = agreement_by_gap(path)
        total, total_agree = sum(counts), sum(agrees)
        print(f"  the faster version is also the lower-energy version in "
              f"{total_agree / total * 100:.1f}\u2009% of {total:,} pairs")
        for label, c, a in zip(GAP_LABELS, counts, agrees):
            if c:
                agreement_rows.append({
                    "dataset": name, "energy_gap": label, "pairs": c,
                    "time_agrees_with_energy": a / c,
                })
                print(f"    {label:<12}{c:>8,} pairs   {a / c * 100:>5.1f}\u2009% agree")

    if not rows:
        sys.exit("Nothing computed.")
    if agreement_rows:
        pd.DataFrame(agreement_rows).to_csv(
            ROOT / "Results" / "label_agreement_by_gap.csv", index=False)
    out = ROOT / "Results" / "energy_time_linearity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
