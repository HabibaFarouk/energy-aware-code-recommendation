"""Rebuild the merged testbed result folder so it carries all ten CodeBERT
repetitions on the validated dataset.

Why
---
Notebook 06 reads one merged run folder. The current one
(20261202T195000+0100_merged_testbed) was built on 2 December and holds only
the first three validated CodeBERT repetitions, which is why Table 4.2 of the
thesis still reports a mean training energy of about 403.6 kJ. Seven further
repetitions have been measured since. This script produces a new merged folder
that contains all ten, leaving the old one untouched so the earlier numbers
stay reproducible.

What it does
------------
  * copies the existing merged folder (tabular measurements, the significant
    CodeBERT runs, and the three validated runs already in it) to a new
    timestamped folder
  * appends the seven newer validated CodeBERT runs' training and inference
    measurements
  * renumbers repetitions sequentially, exactly as the first merge did, and
    records source_run_id on every row
  * records every included and excluded run, with the reason, in
    merge_provenance.json
  * alters no measured value

Excluded runs, and why
----------------------
  20261111T133037+0100_967ab8a6  no energy columns at all; ran for 3.3 h on a
                                 machine without readable RAPL counters
  20261129T120506+0000_eaf86bd0  RAPL counter overflow: 96 kJ gross against a
                                 215 kJ idle baseline, i.e. a negative net
                                 energy (already excluded by the first merge)
  20261210T1048*                 four folders written when the launch failed
                                 before measuring; they contain no results

Usage
-----
    python3 scripts/merge_validated_runs.py --dry-run     # show, change nothing
    python3 scripts/merge_validated_runs.py               # write the new folder

Then point Notebook 06 at the folder this prints and re-run it.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "Results").is_dir()), None
)
if ROOT is None:
    raise FileNotFoundError("Could not find the project's Results/ folder.")
MEASUREMENTS = ROOT / "Results" / "resource_measurements"

BASE_MERGE = "20261202T195000+0100_merged_testbed"

# The seven validated CodeBERT runs measured after the base merge was built,
# oldest first so repetitions 4..10 follow the base merge's 1..3.
NEW_VALIDATED_RUNS = [
    "20261210T134003+0100_2d03025a",
    "20261210T134008+0100_053a02ba",
    "20261211T110244+0100_5488b686",
    "20261211T110253+0100_e47cec2c",
    "20261212T103044+0100_a6d61650",
    "20261212T103053+0100_66a5f8c8",
    "20261212T173618+0100_3d049046",
]

EXCLUDED = {
    "20261111T133037+0100_967ab8a6":
        "No energy columns: ran on a machine with no readable RAPL counters.",
    "20261129T120506+0000_eaf86bd0":
        "RAPL counter overflow: 96 kJ gross against a 215 kJ idle baseline, "
        "giving a negative net energy.",
    "20261128T101028+0000_52e38cca":
        "Superseded: Debian bookworm / Python 3.11, inconsistent with the other runs.",
    "20261210T104833+0100_32c541fa": "Launch failed before measuring; folder is empty.",
    "20261210T104843+0100_bfd423a0": "Launch failed before measuring; folder is empty.",
    "20261210T104859+0100_1d5b6c67": "Launch failed before measuring; folder is empty.",
    "20261210T104900+0100_b31eaf4b": "Launch failed before measuring; folder is empty.",
    "pre-2026-11-26 runs":
        "Measured on the author's laptop with CodeCarbon software estimates, "
        "not RAPL hardware counters.",
}

REL_TRAIN = Path("codebert") / "validated" / "training_measurements.csv"
REL_INFER = Path("codebert") / "validated" / "inference_measurements.csv"


def _renumber(frame, start_at):
    """Give every (task, idle) pair in one source run a fresh repetition number.

    A training CSV holds one training row and its paired idle row, both with
    repetition 1. An inference CSV holds ten of each, numbered 1..10. Mapping
    the run's own numbers onto a block that starts at `start_at` keeps each
    idle row attached to the task row it was measured against.
    """
    originals = sorted(frame["repetition"].dropna().unique())
    mapping = {old: start_at + offset for offset, old in enumerate(originals)}
    frame = frame.copy()
    frame["original_repetition"] = frame["repetition"]
    frame["repetition"] = frame["repetition"].map(mapping).fillna(frame["repetition"])
    return frame, start_at + len(originals)


def _append(base_csv, run_ids, label):
    if not base_csv.is_file():
        sys.exit(f"The base merge folder has no {base_csv.name} at:\n  {base_csv}\n"
                 "Check that BASE_MERGE names a complete merged run.")
    base = pd.read_csv(base_csv)
    if "source_run_id" not in base.columns:
        base["source_run_id"] = BASE_MERGE
    next_rep = int(pd.to_numeric(base["repetition"], errors="coerce").max()) + 1
    parts = [base]
    for run_id in run_ids:
        path = MEASUREMENTS / run_id / base_csv.relative_to(base_csv.parents[2])
        if not path.is_file():
            print(f"  !! {label}: {run_id} has no {path.name}; skipped.")
            continue
        frame = pd.read_csv(path)
        frame["source_run_id"] = run_id
        frame, next_rep = _renumber(frame, next_rep)
        parts.append(frame)
        print(f"  + {label}: {run_id} ({len(frame)} rows)")
    merged = pd.concat(parts, ignore_index=True, sort=False)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be merged and write nothing.")
    args = parser.parse_args()

    base_dir = MEASUREMENTS / BASE_MERGE
    if not base_dir.is_dir():
        sys.exit(f"Base merge folder not found: {base_dir}")

    missing = [r for r in NEW_VALIDATED_RUNS if not (MEASUREMENTS / r).is_dir()]
    if missing:
        sys.exit("These runs are not in Results/resource_measurements:\n  "
                 + "\n  ".join(missing))

    new_id = (datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
              + "_merged_testbed")
    new_dir = MEASUREMENTS / new_id
    print(f"Base merge : {BASE_MERGE}")
    print(f"New merge  : {new_id}")
    print(f"Adding     : {len(NEW_VALIDATED_RUNS)} validated CodeBERT runs\n")

    train = _append(base_dir / REL_TRAIN, NEW_VALIDATED_RUNS, "training")
    infer = _append(base_dir / REL_INFER, NEW_VALIDATED_RUNS, "inference")

    training_rows = train[train["task"] == "training"]
    net = pd.to_numeric(training_rows["net_actual_energy_joules"], errors="coerce").dropna()
    gross = pd.to_numeric(training_rows["actual_energy_joules"], errors="coerce").dropna()
    print(f"\nValidated CodeBERT training repetitions: {len(net)}")
    print(f"  gross mean {gross.mean():,.0f} J  (sd {gross.std():,.0f}, "
          f"{100 * gross.std() / gross.mean():.1f} %)")
    print(f"  net   mean {net.mean():,.0f} J  (sd {net.std():,.0f}, "
          f"{100 * net.std() / net.mean():.1f} %)")
    print(f"  net   range {net.min():,.0f} .. {net.max():,.0f} J")
    print("\n  This mean is the value Notebook 06 will use as E_train for CodeBERT.")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    shutil.copytree(base_dir, new_dir)
    (new_dir / REL_TRAIN).write_text(train.to_csv(index=False), encoding="utf-8")
    (new_dir / REL_INFER).write_text(infer.to_csv(index=False), encoding="utf-8")

    status_path = new_dir / "codebert" / "validated" / "measurement_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status["run_id"] = new_id
        status["source_runs"] = list(status.get("source_runs", [])) + NEW_VALIDATED_RUNS
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    provenance_path = new_dir / "merge_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["merged_run_id"] = new_id
    provenance["created"] = datetime.now().astimezone().isoformat()
    provenance["supersedes"] = BASE_MERGE
    provenance["included"]["codebert_validated"].update({
        run_id: "1 training repetition + 10 inference repetitions, RAPL, "
                "trixie/Python 3.13.5"
        for run_id in NEW_VALIDATED_RUNS
    })
    provenance["excluded"] = {**provenance.get("excluded", {}), **EXCLUDED}
    provenance["transformations"].append(
        "Second merge (this folder): the seven validated CodeBERT runs measured "
        "between 10 and 12 December were appended to the three already present, "
        "giving ten repetitions. Repetitions were renumbered sequentially and the "
        "original numbers kept in an original_repetition column. No measurement "
        "values were altered."
    )
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"\nWritten: {new_dir}")
    print("Point Notebook 06 at this folder and re-run it, then regenerate the "
          "figures with scripts/make_thesis_figures.py.")


if __name__ == "__main__":
    main()
