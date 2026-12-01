#!/usr/bin/env bash
# POS launch script, STAGES 5-6 of 6: 5 CodeBERT training repetitions on the
# "significant" dataset (~3-3.5h including setup, fits one 6h testbed
# reservation).
#
# Run this SAME script 2 separate times (2 separate testbed reservations) to
# get all 10 repetitions supervisor feedback asked for. Each run writes to its
# own fresh, timestamped results folder -- nothing gets overwritten, so just
# copy each run's folder back to your laptop before freeing that allocation.
#
# Usage: pos commands launch nodeA --infile scripts/run_codebert_significant_chunk.sh
#
# Assumes the whole project (including Data/Processed, already built locally
# by Notebooks 01-03) has been git-cloned onto the node already, e.g.:
#   pos commands launch nodeA -- git clone <your-repo-url> /root/energy-aware-code-recommendation

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/energy-aware-code-recommendation}"
cd "$PROJECT_DIR"

echo "=== Node info ==="
hostname
uname -a
python3 --version
echo

echo "=== Checking for RAPL energy counters ==="
if ls /sys/class/powercap/intel-rapl:*/energy_uj >/dev/null 2>&1; then
    echo "RAPL counters found:"
    ls /sys/class/powercap/intel-rapl:*/energy_uj
else
    echo "No RAPL counters visible. Energy measurement will fall back to"
    echo "Scaphandre (if running) or CodeCarbon's software estimate."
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

echo "=== CodeBERT: significant dataset, 5 training repetitions (half of 10 needed) ==="
python3 scripts/measure_codebert.py --dataset significant --reps 5
echo

echo "=== Pushing results to GitHub ==="
# The node can be reclaimed and wiped at any time (and always is overnight), so
# the run pushes its own results the moment it finishes rather than waiting for
# someone to be awake and copy them off by hand. The credentials live only in
# this node's local .git/config (set once via `git remote set-url`), never in
# this file -- the repository is public.
git add Results/resource_measurements/
git commit -m "Add CodeBERT significant measurements from $(hostname) at $(date -Iseconds)" \
    || echo "Nothing new to commit."
# When two nodes run in parallel they both cloned before either had pushed, so
# whichever finishes second is rejected as non-fast-forward. Each run writes to
# its own timestamped directory, so there is never a real content conflict --
# rebasing onto whatever landed first and retrying is always safe.
pushed=no
for attempt in 1 2 3 4 5; do
    if git push; then
        pushed=yes
        break
    fi
    echo "Push rejected (another node likely pushed first); rebasing, attempt ${attempt}..."
    # --autostash is required: the training run overwrites tracked files under
    # Data/Processed/models/, so the working tree is always dirty by this point
    # and a plain rebase refuses to start ("cannot pull with rebase: You have
    # unstaged changes"). Without it, whichever node loses the push race cannot
    # recover on its own.
    git pull --rebase --autostash --no-edit || true
    sleep $((attempt * 10))
done
if [ "$pushed" = yes ]; then
    echo "Results pushed to GitHub."
else
    echo "WARNING: could not push results after 5 attempts. They are still on"
    echo "this node under Results/resource_measurements/ -- retrieve them before"
    echo "the node is reclaimed."
fi
echo

echo "=== This chunk complete ==="
echo "Results are under Results/resource_measurements/<run_id>/ inside $PROJECT_DIR,"
echo "and have been pushed to GitHub -- run 'git pull' on your laptop to collect them."
echo "Then run this same script again (fresh node + fresh clone) for the remaining repetitions."
