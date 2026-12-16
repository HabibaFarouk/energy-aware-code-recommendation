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
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r scripts/requirements.txt
echo "Environment ready."
echo

echo "=== Blocked tabular measurement ==="
# The fitted fold models are gitignored, so the script rebuilds them from
# Data/Processed first. That happens outside any measured block.
# The validated dataset is measured first: if this is interrupted, the numbers
# Table 4.3 needs are already on disk.
python3 scripts/measure_tabular_blocks.py
echo

echo "=== Pushing results to GitHub ==="
git add Results/resource_measurements/
git commit -m "Add blocked tabular measurements from $(hostname) at $(date -Iseconds)" \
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
    echo "Results pushed to GitHub."
else
    echo "WARNING: could not push after 5 attempts. Results are still on this node"
    echo "under Results/resource_measurements/ -- retrieve them before the nightly"
    echo "sweep around 03:20."
fi
echo

echo "=== Blocked tabular measurement complete ==="
