"""Move the measurement runs that the thesis does not use into
Results/archive_excluded/, with a README recording why each one is there.

Nothing is deleted. The runs that feed the merged results stay where they are,
because merge_provenance.json names them.

    python3 scripts/archive_excluded_runs.py --dry-run    # show, change nothing
    python3 scripts/archive_excluded_runs.py              # move them
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = next((p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "Results").is_dir()), None)
if ROOT is None:
    sys.exit("Could not find the project's Results/ folder.")
SRC = ROOT / "Results" / "resource_measurements"
DST = ROOT / "Results" / "archive_excluded"

LAPTOP = ("Measured on the author's laptop with CodeCarbon software estimates, "
          "before the LRZ testbed was available. No RAPL hardware counters, so "
          "not comparable with any reported figure.")
EMPTY = "Launch failed before measurement started; the folder holds no results."

TO_ARCHIVE = {
    "20261108T205644+0100_27d2e902": LAPTOP,
    "20261108T210216+0100_c00ec3cc": LAPTOP,
    "20261108T210712+0100_33d8ae23": LAPTOP,
    "20261108T211102+0100_89159a8d": LAPTOP,
    "20261109T202344+0100_a49f0583": LAPTOP,
    "20261109T215938+0100_c184ff76": LAPTOP,
    "20261110T002846+0100_28068a01": LAPTOP,
    "20261110T223352+0100_377ef1c1": LAPTOP,
    "20261111T021833+0100_5609b3dc": LAPTOP,
    "20261111T115237+0100_c20ad9db": LAPTOP,
    "20261111T115543+0100_4df9efd2": LAPTOP,
    "20261111T133037+0100_967ab8a6": LAPTOP,
    "20261111T203925+0100_145d168a": LAPTOP,
    "20261111T205156+0100_049b500c": LAPTOP,
    "20261111T210051+0100_58592bd0": LAPTOP,
    "20261128T101028+0000_52e38cca":
        "Ran on Debian bookworm with Python 3.11 instead of trixie with Python "
        "3.13.5, so its environment does not match any other run.",
    "20261129T120506+0000_eaf86bd0":
        "The RAPL package counter wrapped around twice during a six-hour "
        "training run and recorded 96 kJ where comparable runs record about "
        "620 kJ, which is below the machine's own idle draw and gives a "
        "negative net energy. This failure is why the counter is now polled "
        "every 30 s.",
    "20261210T104833+0100_32c541fa": EMPTY,
    "20261210T104843+0100_bfd423a0": EMPTY,
    "20261210T104859+0100_1d5b6c67": EMPTY,
    "20261210T104900+0100_b31eaf4b": EMPTY,
}

README = """# Excluded measurement runs

These runs are kept for completeness and are not used anywhere in the thesis.
Each is listed below with the reason it was excluded. No measured value in any
of them has been altered.

The runs that *are* used stay in `Results/resource_measurements/`, because
`merge_provenance.json` in the merged folder names them.

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    present = [name for name in TO_ARCHIVE if (SRC / name).is_dir()]
    missing = [name for name in TO_ARCHIVE if name not in present]
    already = [name for name in TO_ARCHIVE if (DST / name).is_dir()]

    print(f"To archive : {len(present)} folders")
    print(f"Not found  : {len(missing)} (already moved, or never existed)")
    if already:
        print(f"Already in archive_excluded: {len(already)}")
    print()
    for name in sorted(present):
        print(f"  {name}")
    print()
    staying = sorted(p.name for p in SRC.iterdir()
                     if p.is_dir() and p.name not in TO_ARCHIVE)
    print(f"Staying in resource_measurements: {len(staying)} folders")
    for name in staying:
        print(f"  {name}")

    if args.dry_run:
        print("\n--dry-run: nothing moved.")
        return
    if not present:
        print("\nNothing to move.")
        return

    DST.mkdir(parents=True, exist_ok=True)
    for name in present:
        shutil.move(str(SRC / name), str(DST / name))
    body = README + f"Archived on {datetime.now().astimezone().date().isoformat()}.\n\n"
    for name in sorted(TO_ARCHIVE):
        body += f"## {name}\n\n{TO_ARCHIVE[name]}\n\n"
    (DST / "README.md").write_text(body, encoding="utf-8")
    print(f"\nMoved {len(present)} folders into {DST}")
    print("Wrote", DST / "README.md")


if __name__ == "__main__":
    main()
