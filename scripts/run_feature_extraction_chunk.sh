#!/usr/bin/env bash
# POS launch script: energy measurement of static AST/token feature extraction.
#
# This closes the gap the critical review calls out first: CodeBERT's measured
# training energy includes turning source code into model input (encoding),
# while the tabular models' did not include turning source code into the 15
# static features. Without this measurement the two families are costed on
# different boundaries and the comparison is not fair.
#
# Unlike the CodeBERT runs this is SHORT -- minutes, not hours -- so one
# reservation covers everything and there is no need to split it across nodes.
#
# Usage: pos commands launch nodeA --infile scripts/run_feature_extraction_chunk.sh
#
# Assumes the project has already been cloned onto the node and the push token
# set, exactly as for run_codebert_validated_chunk.sh:
#   pos commands launch nodeA -- git clone <repo-url> /root/energy-aware-code-recommendation

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/energy-aware-code-recommendation}"
cd "$PROJECT_DIR"

echo "=== Node info ==="
hostname
uname -a
python3 --version
echo

# The thesis currently describes the testbed only as "4 physical cores, 8
# threads, about 125 GB RAM", which the review flags as too thin to reproduce.
# Capture the real hardware description once, here, so it can go in the
# methodology chapter and the appendix.
echo "=== CPU model (for the methodology chapter) ==="
if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -Ei "model name|^cpu\(s\)|socket|thread|core|mhz|flags: *$" || true
else
    grep -Ei "model name|cpu cores|siblings" /proc/cpuinfo | sort -u || true
fi
echo

echo "=== Checking for RAPL energy counters ==="
if ls /sys/class/powercap/intel-rapl:*/energy_uj >/dev/null 2>&1; then
    echo "RAPL counters found:"
    ls /sys/class/powercap/intel-rapl:*/energy_uj
    for counter in /sys/class/powercap/intel-rapl:*/; do
        echo "  $(basename "$counter"): name=$(cat "$counter/name" 2>/dev/null) \
max_energy_range_uj=$(cat "$counter/max_energy_range_uj" 2>/dev/null)"
    done
else
    echo "No RAPL counters visible. The measurement will fall back to a software"
    echo "estimate, which is NOT usable for the thesis -- stop and pick another node."
fi
echo

echo "=== Setting up Python environment ==="
# The full requirements are installed even though feature extraction needs only
# pandas/pyarrow/psutil, so this measurement runs in the same environment as the
# model measurements it will be compared against.
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r scripts/requirements.txt
echo "Environment ready."
echo

echo "=== Static feature extraction: both datasets, 10 repetitions each ==="
python3 scripts/measure_feature_extraction.py --reps 10 --inference-reps 10
echo

echo "=== Pushing results to GitHub ==="
# Same reasoning as the CodeBERT script: the node is wiped overnight, so the run
# pushes its own results rather than waiting for someone to copy them off. The
# credentials live only in this node's local .git/config, never in this file.
git add Results/resource_measurements/
git commit -m "Add feature-extraction energy measurements from $(hostname) at $(date -Iseconds)" \
    || echo "Nothing new to commit."
pushed=no
for attempt in 1 2 3 4 5; do
    if git push; then
        pushed=yes
        break
    fi
    echo "Push rejected (another node likely pushed first); rebasing, attempt ${attempt}..."
    git pull --rebase --autostash --no-edit || true
    sleep $((attempt * 10))
done
if [ "$pushed" = yes ]; then
    echo "Results pushed to GitHub."
else
    echo "WARNING: could not push after 5 attempts. The results are still on this"
    echo "node under Results/resource_measurements/ -- retrieve them before the"
    echo "node is reclaimed (the nightly sweep runs around 03:20)."
fi
echo

echo "=== Feature-extraction measurement complete ==="
echo "Run 'git pull' on your laptop to collect it."
