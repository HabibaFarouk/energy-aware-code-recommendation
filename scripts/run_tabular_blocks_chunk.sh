#!/usr/bin/env bash
# POS launch script: re-measure tabular training and inference in blocks of at
# least 30 s, so that the energy figures carry a spread and sit above the
# resolution of the RAPL polling interval. This is reviewer point M4.
#
# It also produces, as a by-product, roughly 120 idle samples on whichever node
# it runs on. Running it on dogecoincash therefore answers the separate
# question about that node's idle baseline (runs 5 and 7) far better than a
# single 300 s re-sample would.
#
# Usage: pos commands launch nodeA --infile scripts/run_tabular_blocks_chunk.sh
#
# Expects the project already cloned to /root/energy-aware-code-recommendation
# and the push token set, as for the other measurement scripts.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/energy-aware-code-recommendation}"
cd "$PROJECT_DIR"

# The node's checkout is made once, by the bootstrap after a reboot, and is not
# refreshed by later launches. A node that has been up for a while therefore
# runs whatever the code was when it booted, which silently repeats fixed bugs.
# Fetch and reset to the newest commit before measuring. Untracked files survive
# a hard reset, so results already written on this node are not lost.
echo "=== Updating the checkout ==="
git fetch origin
git reset --hard origin/main
git log -1 --format='now at %h %ad %s' --date=short
echo

echo "=== Node info ==="
hostname
uname -a
python3 --version
echo

echo "=== CPU model ==="
if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -Ei "model name|^cpu\(s\)|socket|thread|core|mhz" || true
else
    grep -Ei "model name|cpu cores|siblings" /proc/cpuinfo | sort -u || true
fi
echo

echo "=== Checking for RAPL energy counters ==="
if ls /sys/class/powercap/intel-rapl:*/energy_uj >/dev/null 2>&1; then
    echo "RAPL counters found:"
    for counter in /sys/class/powercap/intel-rapl:*/; do
        echo "  $(basename "$counter"): name=$(cat "$counter/name" 2>/dev/null) \
max_energy_range_uj=$(cat "$counter/max_energy_range_uj" 2>/dev/null)"
    done
else
    echo "No RAPL counters visible. The measurement would fall back to a software"
    echo "estimate, which is not usable for the thesis -- stop and pick another node."
fi
echo

echo "=== Setting up Python environment ==="
# A freshly imaged node may not carry python3-venv, in which case creating the
# environment fails with "ensurepip is not available". Install it first when the
# module is missing; on an image that already has it this is a no-op.
if ! python3 -c "import ensurepip" >/dev/null 2>&1; then
    echo "python3-venv is missing on this image; installing it."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq "python3.$(python3 -c 'import sys; print(sys.version_info.minor)')-venv" \
        || apt-get install -y -qq python3-venv
fi
# A failed attempt can leave a .venv that has an interpreter but no activate
# script, so test for the file actually used below and rebuild from scratch
# rather than trusting the directory's existence.
if [ ! -f .venv/bin/activate ]; then
    rm -rf .venv
    python3 -m venv .venv
fi
if [ ! -f .venv/bin/activate ]; then
    echo "The virtual environment was not created; stopping before measuring." >&2
    exit 1
fi
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r scripts/requirements.txt
echo "Environment ready."
echo

# Push whatever has been measured so far. Called after each dataset, so that an
# interrupted run still leaves its finished datasets in the repository. Testbed
# nodes are wiped nightly, so results left only on the node are results lost.
push_results () {
    echo "=== Pushing results to GitHub ($1) ==="
    git add Results/resource_measurements/
    git commit -m "Add blocked tabular measurements ($1) from $(hostname) at $(date -Iseconds)" \
        || echo "Nothing new to commit."
    pushed=no
    for attempt in 1 2 3 4 5; do
        if git push; then
            pushed=yes
            break
        fi
        echo "Push rejected; rebasing, attempt ${attempt}..."
        git pull --rebase --autostash --no-edit || true
        sleep $((attempt * 10))
    done
    if [ "$pushed" = yes ]; then
        echo "Pushed."
    else
        echo "PUSH FAILED -- the results are only on this node and the node is wiped nightly."
    fi
}

echo "=== Blocked tabular measurement ==="
# The fitted fold models are gitignored, so the script rebuilds them from
# Data/Processed first. That happens outside any measured block.
#
# Only configuration B is measured. It is what Chapter 4 reports, and measuring
# all three configurations on both datasets takes about six hours, which does
# not fit between a launch and the nightly node wipe. The validated dataset goes
# first and is pushed on its own, so an interrupted run still delivers the
# numbers Table 4.3 needs most.
# The subset goes first: validated/config_B was measured on 17 December and is
# already in the repository, so if this run is cut short the missing half is the
# one that lands. Re-measuring validated afterwards is a bonus, and a second
# independent reading of figures taken in another session.
MEASURE_DATASETS="${MEASURE_DATASETS:-significant/config_B validated/config_B}"
for measure_dataset in $MEASURE_DATASETS; do
    echo
    echo "### ${measure_dataset} ###"
    python3 scripts/measure_tabular_blocks.py --dataset "${measure_dataset}"
    push_results "${measure_dataset}"
done

echo "=== Blocked tabular measurement complete ==="
