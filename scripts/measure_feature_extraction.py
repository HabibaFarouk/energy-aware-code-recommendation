"""Testbed energy-measurement script: static AST/token feature extraction.

Why this script exists
----------------------
Until now the energy accounting was not symmetric between the model families.
The CodeBERT training measurement includes encoding every program with the
transformer, because encoding *is* how CodeBERT turns source code into model
input. The tabular measurement, by contrast, starts from features that
Notebook 03 had already extracted on a laptop, so the cost of turning source
code into those 15 static features was never measured at all.

That makes the comparison unfair in CodeBERT's disfavour, and it leaves a hole
in the break-even analysis: a deployed tool has to extract features for every
pair it is asked about, so feature extraction is part of the per-recommendation
cost, not a free preprocessing step.

This script measures that missing piece, using the same protocol as the other
measurements (RAPL via measurement_utils.EnergyCounter, a paired idle baseline
that is subtracted to give net energy):

  training-side   extract features for every pair in the dataset, which is the
                  one-off preprocessing a model needs before it can be trained
  inference-side  extract features for a sample of pairs, which is the
                  per-recommendation cost at prediction time

The extraction function below is copied verbatim from Notebook 03, cell 1. Do
not "improve" it here: it must stay byte-for-byte the code that produced the
features the models were actually trained on, or the measurement no longer
describes this thesis's pipeline.

Prerequisites on the testbed node
---------------------------------
    - The full project, with Data/Processed already built by Notebooks 01-03.
    - pandas and pyarrow (both are in scripts/requirements.txt).
    - No torch or transformers needed: this measures pure-Python extraction.

Usage
-----
    python3 scripts/measure_feature_extraction.py
        both datasets, 10 training repetitions each

    python3 scripts/measure_feature_extraction.py --dataset validated --reps 10
        one dataset only

    python3 scripts/measure_feature_extraction.py --min-block-seconds 45
        make each inference block longer (see --help)

The whole run is short -- minutes, not hours -- so unlike the CodeBERT script
there is no need to split it across reservations.
"""
import argparse
import ast
import builtins
import io
import platform
import sys
import time
import tokenize
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import psutil

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = next(
    (
        path
        for path in (SCRIPT_DIR, *SCRIPT_DIR.parents)
        if (path / "Data" / "Processed").is_dir()
    ),
    None,
)
if ROOT is None:
    raise FileNotFoundError(
        "Could not find Data/Processed from this script's location. Copy the full "
        "project (including the Data/Processed folder built locally by "
        "Notebooks 01-03) onto this node first, keeping the same folder layout."
    )
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from measurement_utils import (  # noqa: E402
    EnergyCounter,
    _energy_backend_environment,
    _paired_idle,
    _sample_workload,
    _write_csv_new,
    _write_json_new,
    _library_versions,
)

SAMPLING_INTERVAL_SECONDS = 0.1
INFERENCE_SAMPLE_PAIRS = 100
INFERENCE_REPETITIONS = 10
TRAINING_REPETITIONS = 10
# A single pass over 100 pairs takes well under a second, which is far too
# short to measure against a RAPL counter. Each measured inference block
# therefore repeats the same sample until the block has run for at least this
# many seconds, and the per-pair energy is divided by (pairs x passes). The
# same trick is used by the existing inference measurements (inference_passes
# in measurement_utils), so the numbers stay comparable.
MIN_INFERENCE_BLOCK_SECONDS = 30.0

# Which parquet file holds each dataset's model-ready pairs, in order of
# preference. The first one that exists and carries both code columns is used.
DATASET_SOURCES = {
    "validated": (
        "prepared_training_dataset.parquet",
        "validated_energy_results.parquet",
    ),
    "significant": (
        "prepared_significant_dataset.parquet",
        "significant_energy_diff.parquet",
    ),
}
CODE_COLUMNS = ("code_v0_no_empty_lines", "code_v1_no_empty_lines")

FEATURE_NAMES = [
    "loc", "token_count", "ast_node_count", "cyclomatic_complexity", "loop_count",
    "nested_loop_depth", "conditional_count", "function_count", "max_nesting_depth",
    "function_call_count", "comprehension_count", "sort_call_count",
    "recursion_detected", "import_count", "builtin_call_count",
]


# --- verbatim from Notebooks/03_feature_engineering.ipynb, cell 1 ------------
def extract_static_features(code_str):
    code = code_str if isinstance(code_str, str) else ""
    result = {name: 0 for name in FEATURE_NAMES}
    result["parsed_successfully"] = False
    result["loc"] = sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in code.splitlines())
    try:
        ignored = {tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING, tokenize.NL, tokenize.COMMENT}
        result["token_count"] = sum(token.type not in ignored for token in tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return result
    result["parsed_successfully"] = True
    nodes = list(ast.walk(tree))
    result["ast_node_count"] = len(nodes)
    result["loop_count"] = sum(isinstance(node, (ast.For, ast.While, ast.AsyncFor)) for node in nodes)
    result["conditional_count"] = sum(isinstance(node, (ast.If, ast.IfExp)) for node in nodes)
    function_names = {node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    calls_by_name = []
    result["function_count"] = len(function_names)
    result["function_call_count"] = sum(isinstance(node, ast.Call) for node in nodes)
    result["comprehension_count"] = sum(isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)) for node in nodes)
    result["sort_call_count"] = sum(
        isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "sorted")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "sort")
        )
        for node in nodes
    )
    imported = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls_by_name.append(node.func.id)
    result["import_count"] = len(imported)
    result["builtin_call_count"] = sum(name in dir(builtins) for name in calls_by_name)
    result["recursion_detected"] = int(bool(function_names.intersection(calls_by_name)))
    result["cyclomatic_complexity"] = 1 + sum(
        isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler))
        for node in nodes
    ) + sum(max(0, len(node.values) - 1) for node in nodes if isinstance(node, ast.BoolOp))

    loop_depth = 0
    nesting_depth = 0
    stack = [(tree, 0, 0)]
    nesting_types = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    loop_types = (ast.For, ast.AsyncFor, ast.While)
    while stack:
        node, parent_loops, parent_nesting = stack.pop()
        current_loops = parent_loops + int(isinstance(node, loop_types))
        current_nesting = parent_nesting + int(isinstance(node, nesting_types))
        loop_depth = max(loop_depth, current_loops)
        nesting_depth = max(nesting_depth, current_nesting)
        stack.extend((child, current_loops, current_nesting) for child in ast.iter_child_nodes(node))
    result["nested_loop_depth"] = loop_depth
    result["max_nesting_depth"] = nesting_depth
    return result
# --- end verbatim copy -------------------------------------------------------


def _cpu_model():
    """The exact processor model, which environment.json has never recorded.

    The thesis currently describes the nodes only as "4 physical cores, 8
    threads, ~125 GB RAM", which is not enough for anyone to reproduce the
    energy numbers. /proc/cpuinfo has the real model name on Linux.
    """
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _load_pairs(dataset_name):
    processed = ROOT / "Data" / "Processed"
    tried = []
    for filename in DATASET_SOURCES[dataset_name]:
        path = processed / filename
        tried.append(str(path))
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        missing = [column for column in CODE_COLUMNS if column not in frame.columns]
        if missing:
            print(f"  {filename}: missing {missing}, trying the next source.")
            continue
        print(f"  Source: {filename} ({len(frame):,} pairs)")
        return frame.reset_index(drop=True), filename
    raise FileNotFoundError(
        f"No usable source for '{dataset_name}'. Tried:\n  "
        + "\n  ".join(tried)
        + "\nEach must exist and contain both of: "
        + ", ".join(CODE_COLUMNS)
    )


def _extract_all(codes_v0, codes_v1):
    """One full extraction pass, in the same order Notebook 03 uses."""
    rows_v0 = [extract_static_features(code) for code in codes_v0]
    rows_v1 = [extract_static_features(code) for code in codes_v1]
    return len(rows_v0) + len(rows_v1)


def _calibrate_passes(codes_v0, codes_v1, min_block_seconds):
    """How many passes over the sample make a block long enough to measure."""
    started = time.perf_counter()
    _extract_all(codes_v0, codes_v1)
    one_pass = time.perf_counter() - started
    if one_pass <= 0:
        return 1, 0.0
    passes = max(1, int(min_block_seconds / one_pass) + 1)
    return passes, one_pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure the energy of static AST/token feature extraction, "
        "so that the tabular models can be costed end-to-end on the same terms "
        "as CodeBERT."
    )
    parser.add_argument("--dataset", choices=sorted(DATASET_SOURCES), default=None,
                        help="Run only this dataset. Default: both.")
    parser.add_argument("--reps", type=int, default=TRAINING_REPETITIONS,
                        help=f"Full-dataset extraction repetitions (default {TRAINING_REPETITIONS}).")
    parser.add_argument("--inference-reps", type=int, default=INFERENCE_REPETITIONS,
                        help=f"Sampled extraction repetitions (default {INFERENCE_REPETITIONS}).")
    parser.add_argument("--inference-pairs", type=int, default=INFERENCE_SAMPLE_PAIRS,
                        help=f"Pairs in the inference sample (default {INFERENCE_SAMPLE_PAIRS}). "
                             "Sampled with random_state=42, matching the existing "
                             "inference measurements.")
    parser.add_argument("--min-block-seconds", type=float, default=MIN_INFERENCE_BLOCK_SECONDS,
                        help="Minimum duration of one measured inference block "
                             f"(default {MIN_INFERENCE_BLOCK_SECONDS:g}s). Extraction of a "
                             "100-pair sample is far too fast to measure once, so the "
                             "sample is re-extracted until the block reaches this length "
                             "and the energy is divided by (pairs x passes).")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = [args.dataset] if args.dataset else sorted(DATASET_SOURCES)

    run_id = (
        datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
        + "_"
        + __import__("uuid").uuid4().hex[:8]
    )
    run_root = ROOT / "Results" / "resource_measurements" / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    logical_cores = psutil.cpu_count(logical=True) or 1
    energy_counter = EnergyCounter()

    environment = {
        "run_id": run_id,
        "measurement_datetime": datetime.now().astimezone().isoformat(),
        "measurement_kind": "static_feature_extraction",
        "operating_system": platform.platform(),
        "system": platform.system(),
        "processor": platform.processor(),
        "cpu_model_name": _cpu_model(),
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_threads": logical_cores,
        "cpu_frequency_mhz": getattr(psutil.cpu_freq(), "current", None),
        "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 3),
        "python_version": sys.version,
        "library_versions": _library_versions(),
        "measurement_device": "CPU",
        "gpu_monitoring_included": False,
        **_energy_backend_environment(energy_counter),
    }
    _write_json_new(run_root / "environment.json", environment)

    print("=" * 70)
    print("Static feature-extraction energy measurement")
    print("Run directory:", run_root)
    print("Energy source:", energy_counter.backend or "unavailable (no RAPL/Scaphandre found)")
    print("CPU:", environment["cpu_model_name"])
    if energy_counter.backend is None:
        print("WARNING: no hardware energy source detected. On the LRZ testbed, check "
              "that /sys/class/powercap/intel-rapl:*/energy_uj is readable.")
    print("=" * 70)

    try:
        for dataset_name in datasets:
            print(f"\n--- {dataset_name} ---")
            frame, source_file = _load_pairs(dataset_name)
            codes_v0 = frame[CODE_COLUMNS[0]].tolist()
            codes_v1 = frame[CODE_COLUMNS[1]].tolist()

            idle_state = {
                "energy_counter": energy_counter,
                "logical_cores": logical_cores,
                "sampling_interval_seconds": SAMPLING_INTERVAL_SECONDS,
                "dataset_name": dataset_name,
            }
            output = run_root / "features" / dataset_name
            output.mkdir(parents=True, exist_ok=True)

            # ---------- training-side: the whole dataset ----------
            print(f"  Full-dataset extraction x{args.reps} "
                  f"({len(frame):,} pairs = {2 * len(frame):,} programs each)")
            training_rows = []
            for repetition in range(1, args.reps + 1):
                measurement, programs = _sample_workload(
                    lambda: _extract_all(codes_v0, codes_v1),
                    energy_counter, logical_cores, SAMPLING_INTERVAL_SECONDS,
                )
                measurement.update({
                    "dataset": dataset_name,
                    "model": "static_feature_extraction",
                    "feature_config": "static_features",
                    "task": "feature_extraction_training",
                    "repetition": repetition,
                    "source_file": source_file,
                    "n_pairs": int(len(frame)),
                    "n_programs": int(programs),
                    "n_features_per_program": len(FEATURE_NAMES),
                    "measurement_device": "cpu",
                })
                idle = _paired_idle(
                    measurement["elapsed_seconds"], idle_state,
                    "static_feature_extraction", "static_features",
                    "feature_extraction_training", repetition,
                )
                net = None
                if measurement["actual_energy_joules"] is not None and idle["actual_energy_joules"] is not None:
                    net = measurement["actual_energy_joules"] - idle["actual_energy_joules"]
                measurement["idle_baseline_energy_joules"] = idle["actual_energy_joules"]
                measurement["net_actual_energy_joules"] = net
                measurement["net_energy_joules_per_pair"] = (
                    net / len(frame) if net is not None else None
                )
                training_rows.append(measurement)
                training_rows.append(idle)
                print(f"    rep {repetition}: {measurement['elapsed_seconds']:.1f}s, "
                      f"net {net if net is None else round(net, 1)} J")
            _write_csv_new(output / "training_measurements.csv", pd.DataFrame(training_rows))

            # ---------- inference-side: a sample of pairs ----------
            sample = frame.sample(
                n=min(args.inference_pairs, len(frame)), random_state=42
            )
            sample_v0 = sample[CODE_COLUMNS[0]].tolist()
            sample_v1 = sample[CODE_COLUMNS[1]].tolist()
            passes, one_pass_seconds = _calibrate_passes(
                sample_v0, sample_v1, args.min_block_seconds
            )
            print(f"  Sampled extraction x{args.inference_reps} "
                  f"({len(sample)} pairs, {passes} passes per block, "
                  f"one pass ~{one_pass_seconds:.3f}s)")
            sample.index.to_frame(name="source_row_index").to_csv(
                output / "inference_sample_rows.csv", index=False
            )

            inference_rows = []
            for repetition in range(1, args.inference_reps + 1):
                def block():
                    for _ in range(passes):
                        _extract_all(sample_v0, sample_v1)
                    return passes
                measurement, _ = _sample_workload(
                    block, energy_counter, logical_cores, SAMPLING_INTERVAL_SECONDS
                )
                predictions = len(sample) * passes
                measurement.update({
                    "dataset": dataset_name,
                    "model": "static_feature_extraction",
                    "feature_config": "static_features",
                    "task": "feature_extraction_inference",
                    "repetition": repetition,
                    "n_inference_pairs": int(len(sample)),
                    "n_passes": int(passes),
                    "n_pair_extractions": int(predictions),
                    "inference_sample_random_state": 42,
                    "measurement_device": "cpu",
                })
                idle = _paired_idle(
                    measurement["elapsed_seconds"], idle_state,
                    "static_feature_extraction", "static_features",
                    "feature_extraction_inference", repetition,
                )
                net = None
                if measurement["actual_energy_joules"] is not None and idle["actual_energy_joules"] is not None:
                    net = measurement["actual_energy_joules"] - idle["actual_energy_joules"]
                measurement["idle_baseline_energy_joules"] = idle["actual_energy_joules"]
                measurement["net_actual_energy_joules"] = net
                measurement["net_energy_joules_per_pair"] = (
                    net / predictions if net is not None else None
                )
                inference_rows.append(measurement)
                inference_rows.append(idle)
                print(f"    rep {repetition}: {measurement['elapsed_seconds']:.1f}s, "
                      f"net/pair {None if net is None else round(net / predictions, 6)} J")
            _write_csv_new(output / "inference_measurements.csv", pd.DataFrame(inference_rows))
    finally:
        energy_counter.close()

    print("\nDone. Results written under:", run_root)
    print("Pull them to your laptop and extend Notebook 06 so the tabular models "
          "can be reported both model-only and end-to-end.")


if __name__ == "__main__":
    main()
