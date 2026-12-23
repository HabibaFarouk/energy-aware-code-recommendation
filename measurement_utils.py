import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATASET_FILES = {
    "validated": "prepared_training_dataset.parquet",
    "significant": "prepared_significant_training_dataset.parquet",
}
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")
SCAPHANDRE_METRICS_URL = "http://localhost:8080/metrics"


def _write_json_new(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def _write_csv_new(path, frame):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _windows_gpu_names():
    if sys.platform != "win32":
        return []
    command = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object -ExpandProperty Name | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    output = completed.stdout.strip()
    if not output:
        return []
    names = json.loads(output)
    return names if isinstance(names, list) else [names]


def _library_versions():
    versions = {}
    for distribution in (
        "psutil",
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "torch",
        "transformers",
        "codecarbon",
        "pyarrow",
    ):
        try:
            versions[distribution] = package_metadata.version(distribution)
        except package_metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


class EnergyCounter:
    """Reads CPU energy, correcting for RAPL counter wraparound.

    The Linux powercap energy_uj counters are free-running and wrap back to
    zero at max_energy_range_uj (~262 kJ per package on typical Intel parts).
    Two snapshots taken far apart cannot reveal how many times the counter
    wrapped in between, so reading only at the start and end of a long workload
    silently discards one full counter range per wrap.

    That is not hypothetical: a 6.06 h CodeBERT training run on the "validated"
    dataset wrapped the package counter twice and was recorded as 96 kJ instead
    of ~620 kJ, i.e. 4.40 W for a workload whose true draw was ~28.4 W -- below
    the machine's 9.86 W idle, which is how the error was caught (it produced a
    negative net energy once the idle baseline was subtracted).

    The counters are therefore polled in a background thread and every wrap is
    accumulated as it happens. snapshot() returns a cumulative, wrap-corrected
    reading, so delta_joules() is a plain subtraction. Where no wrap occurs this
    yields exactly the same result as the previous start/end differencing, so
    measurements taken before this change remain directly comparable.
    """

    # The package counter wraps roughly every 2.5 h at ~28 W, and proportionally
    # faster under heavier load. Polling every 30 s leaves a margin of well over
    # two orders of magnitude while costing two small sysfs reads per interval.
    RAPL_POLL_INTERVAL_SECONDS = 30.0

    def __init__(self, scaphandre_url=SCAPHANDRE_METRICS_URL):
        self.scaphandre_url = scaphandre_url
        self.rapl_counters = self._find_rapl_counters()
        self.scaphandre_available = False
        try:
            self._read_scaphandre_joules()
            self.scaphandre_available = True
        except (OSError, ValueError, TimeoutError, URLError):
            pass

        if self.rapl_counters:
            self.backend = "RAPL"
            self.scope = "CPU package counters exposed by Linux powercap."
        elif self.scaphandre_available:
            self.backend = "Scaphandre"
            self.scope = "Host energy counter reported by Scaphandre; not CPU-package-only energy."
        else:
            self.backend = None
            self.scope = None

        self._lock = threading.Lock()
        self._accumulated_uj = None
        self._last_raw_uj = None
        self._poll_stop = None
        self._poll_thread = None
        if self.backend == "RAPL":
            self._last_raw_uj = self._read_raw_uj()
            self._accumulated_uj = [0] * len(self.rapl_counters)
            self._poll_stop = threading.Event()
            self._poll_thread = threading.Thread(
                target=self._poll_loop, name="rapl-wrap-poller", daemon=True
            )
            self._poll_thread.start()

    @property
    def max_energy_range_joules(self):
        """Wrap threshold of each counter, in joules (for run metadata)."""
        return [maximum / 1_000_000 for _, maximum in self.rapl_counters]

    @property
    def counter_paths(self):
        return [str(path) for path, _ in self.rapl_counters]

    def _read_raw_uj(self):
        return [
            int(path.read_text(encoding="utf-8")) for path, _ in self.rapl_counters
        ]

    def _accumulate_locked(self):
        """Fold any elapsed energy (including a wrap) into the running total."""
        raw = self._read_raw_uj()
        for index, ((_, maximum), previous, current) in enumerate(
            zip(self.rapl_counters, self._last_raw_uj, raw)
        ):
            self._accumulated_uj[index] += (current - previous) % maximum
        self._last_raw_uj = raw
        return list(self._accumulated_uj)

    def _poll_loop(self):
        while not self._poll_stop.wait(self.RAPL_POLL_INTERVAL_SECONDS):
            try:
                with self._lock:
                    self._accumulate_locked()
            except OSError:
                # A transient sysfs read failure must not kill the poller; the
                # next tick picks the counter up again, and any wrap in between
                # is still caught as long as reads resume within one wrap period.
                pass

    def close(self):
        if self._poll_stop is not None:
            self._poll_stop.set()

    @staticmethod
    def _find_rapl_counters():
        if not sys.platform.startswith("linux"):
            return []
        counters = []
        for energy_file in Path("/sys/class/powercap").glob("intel-rapl:*/energy_uj"):
            if not re.fullmatch(r"intel-rapl:\d+", energy_file.parent.name):
                continue
            range_file = energy_file.parent / "max_energy_range_uj"
            if range_file.is_file():
                energy_file.read_text(encoding="utf-8")
                counters.append(
                    (energy_file, int(range_file.read_text(encoding="utf-8")))
                )
        return counters

    def _read_scaphandre_joules(self):
        with urlopen(self.scaphandre_url, timeout=1) as response:
            metrics = response.read().decode("utf-8")
        for line in metrics.splitlines():
            if line.startswith("scaph_host_energy_microjoules_total"):
                return float(line.rsplit(None, 1)[-1]) / 1_000_000
        raise ValueError(
            "Scaphandre endpoint has no scaph_host_energy_microjoules_total counter."
        )

    def snapshot(self):
        """Cumulative wrap-corrected energy (microjoules per counter)."""
        if self.backend == "RAPL":
            with self._lock:
                return self._accumulate_locked()
        if self.backend == "Scaphandre":
            return self._read_scaphandre_joules()
        return None

    def delta_joules(self, start, end):
        if start is None or end is None:
            return None
        if self.backend == "Scaphandre":
            return end - start
        # snapshot() already returns a monotonic running total, so no modular
        # arithmetic here: every wrap was folded in when it occurred.
        return (
            sum(end_value - start_value for start_value, end_value in zip(start, end))
            / 1_000_000
        )


def _energy_backend_environment(energy_counter):
    """Energy-backend details worth recording alongside each run.

    The counter wrap threshold is captured so that any future anomaly can be
    checked against it directly, instead of having to infer the value from the
    hardware model after the fact.
    """
    return {
        "energy_backend": energy_counter.backend,
        "energy_scope": energy_counter.scope,
        "rapl_counter_paths": energy_counter.counter_paths,
        "rapl_max_energy_range_joules": energy_counter.max_energy_range_joules,
        "rapl_poll_interval_seconds": (
            EnergyCounter.RAPL_POLL_INTERVAL_SECONDS
            if energy_counter.backend == "RAPL"
            else None
        ),
        "rapl_wraparound_handling": (
            "Counters polled continuously in a background thread; each wrap at "
            "max_energy_range_uj is accumulated as it occurs, so multi-wrap "
            "workloads are measured correctly."
        ),
    }


class ProcessResourceSampler:
    def __init__(self, logical_cores, interval_seconds=0.1):
        self.process = psutil.Process()
        self.logical_cores = logical_cores
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.rss_samples = []
        self.thread = None
        self.baseline_rss_bytes = None
        self.cpu_time_start_seconds = None
        self.cpu_time_end_seconds = None
        self.started_at = None
        self.completed_at = None

    def _sample(self):
        while not self.stop_event.wait(self.interval_seconds):
            self.rss_samples.append(self.process.memory_info().rss)

    def __enter__(self):
        self.baseline_rss_bytes = self.process.memory_info().rss
        self.rss_samples.append(self.baseline_rss_bytes)
        cpu_times = self.process.cpu_times()
        self.cpu_time_start_seconds = cpu_times.user + cpu_times.system
        self.started_at = time.perf_counter()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.completed_at = time.perf_counter()
        cpu_times = self.process.cpu_times()
        self.cpu_time_end_seconds = cpu_times.user + cpu_times.system
        self.stop_event.set()
        self.thread.join()
        self.rss_samples.append(self.process.memory_info().rss)
        return False

    def results(self):
        peak_rss = max(self.rss_samples)
        elapsed = self.completed_at - self.started_at
        cpu_time = self.cpu_time_end_seconds - self.cpu_time_start_seconds
        cpu_pct = float(cpu_time / elapsed / self.logical_cores * 100) if elapsed else np.nan
        return {
            "average_process_cpu_utilization_pct_of_total": cpu_pct,
            "baseline_process_memory_mb": self.baseline_rss_bytes / 1024**2,
            "peak_process_memory_mb": peak_rss / 1024**2,
            "memory_increase_during_task_mb": max(
                0, peak_rss - self.baseline_rss_bytes
            )
            / 1024**2,
            "cpu_sample_count": 2,
            "memory_sample_count": len(self.rss_samples),
        }


def _sample_workload(workload, energy_counter, logical_cores, interval_seconds):
    energy_start = energy_counter.snapshot()
    started = time.perf_counter()
    with ProcessResourceSampler(logical_cores, interval_seconds) as sampler:
        workload_result = workload()
    elapsed = time.perf_counter() - started
    energy_end = energy_counter.snapshot()
    return {
        "elapsed_seconds": elapsed,
        **sampler.results(),
        "actual_energy_joules": energy_counter.delta_joules(
            energy_start, energy_end
        ),
        "energy_source": energy_counter.backend,
        "energy_scope": energy_counter.scope,
        "actual_energy_measurement": energy_counter.backend is not None,
    }, workload_result


def _idle_baseline_max_seconds():
    """Longest wall-clock time to spend measuring a single idle baseline.

    Idle CPU package power is essentially constant, so a short idle sample is an
    unbiased estimate of idle watts; the measured joules are then scaled up to
    the paired workload's full duration (see _paired_idle). This keeps the same
    net-energy metric while avoiding an idle sleep as long as the workload
    itself, which for the CodeBERT runs doubled total wall-clock time.

    Override with the IDLE_BASELINE_MAX_SECONDS environment variable; set it to
    0 (or "none") to restore the original behaviour of idling for exactly as
    long as the measured workload ran.
    """
    raw = os.environ.get("IDLE_BASELINE_MAX_SECONDS", "300").strip().lower()
    if raw in {"", "0", "none", "full"}:
        return None
    return float(raw)


def _paired_idle(duration, dataset, model, config, task, repetition, fold=None):
    cap = _idle_baseline_max_seconds()
    sampled_duration = duration if cap is None else min(duration, cap)
    energy_start = None
    if dataset["energy_counter"].backend is not None:
        energy_start = dataset["energy_counter"].snapshot()
    started = time.perf_counter()
    with ProcessResourceSampler(
        dataset["logical_cores"], dataset["sampling_interval_seconds"]
    ) as sampler:
        time.sleep(sampled_duration)
    elapsed = time.perf_counter() - started
    energy_end = None
    if dataset["energy_counter"].backend is not None:
        energy_end = dataset["energy_counter"].snapshot()
    measured_joules = dataset["energy_counter"].delta_joules(energy_start, energy_end)
    scale_factor = duration / elapsed if elapsed > 0 else 1.0
    scaled_joules = (
        measured_joules * scale_factor if measured_joules is not None else None
    )
    row = {
        "dataset": dataset["dataset_name"],
        "model": model,
        "feature_config": config,
        "task": "idle_baseline",
        "paired_task": task,
        "repetition": repetition,
        # The duration this idle baseline represents (the paired workload's
        # runtime), which is what actual_energy_joules has been scaled to.
        "elapsed_seconds": duration,
        **sampler.results(),
        "actual_energy_joules": scaled_joules,
        # Transparency: what was actually measured, and how it was scaled.
        "idle_sampled_seconds": elapsed,
        "idle_scale_factor": scale_factor,
        "idle_measured_energy_joules": measured_joules,
        "energy_source": dataset["energy_counter"].backend,
        "energy_scope": dataset["energy_counter"].scope,
        "actual_energy_measurement": dataset["energy_counter"].backend is not None,
    }
    if fold is not None:
        row["fold"] = fold
    return row


def make_model_factories(model_hyperparameters):
    scaler_settings = model_hyperparameters["logistic_regression"]
    if scaler_settings.get("scaler") != "StandardScaler":
        raise ValueError(
            "Notebook 05 currently supports the StandardScaler Logistic Regression pipeline only."
        )
    return {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=scaler_settings["max_iter"],
                random_state=scaler_settings["random_state"],
            ),
        ),
        "random_forest": lambda: RandomForestClassifier(
            **model_hyperparameters["random_forest"]
        ),
        "xgboost": lambda: xgboost.XGBClassifier(
            **model_hyperparameters["xgboost"]
        ),
    }


def export_saved_group_fold_models(project_root, feature_config_overrides=None):
    """Refit the saved per-fold models from the recorded out-of-fold assignments.

    By default each dataset's fold models are rebuilt for the feature
    configuration named in its ``training_metadata.json``. ``feature_config_overrides``
    maps a dataset name to a different configuration, for the case where the
    configuration being measured is not the one recorded as selected: the
    validated dataset records ``config_B`` while the high-difference subset
    records ``combined``, so measuring configuration B on both needs the
    override for the subset. The feature columns then come from the
    per-configuration metadata written beside those models; the hyperparameters
    and the grouping column are identical across configurations and are kept
    from the dataset-level file.
    """
    root = Path(project_root).resolve()
    processed_dir = root / "Data" / "Processed"
    results_root = root / "Results"
    exported_rows = []
    for dataset_name, file_name in DATASET_FILES.items():
        frame = pd.read_parquet(processed_dir / file_name)
        model_dir = processed_dir / "models" / dataset_name
        metadata_path = model_dir / "training_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        wanted = (feature_config_overrides or {}).get(dataset_name)
        if wanted and wanted != metadata["feature_config"]:
            per_config_path = model_dir / wanted / "training_metadata.json"
            if not per_config_path.is_file():
                raise FileNotFoundError(
                    f"{dataset_name}: no metadata for feature configuration "
                    f"{wanted!r} at {per_config_path}."
                )
            per_config = json.loads(per_config_path.read_text(encoding="utf-8"))
            if per_config.get("feature_config") != wanted:
                raise ValueError(
                    f"{per_config_path} does not describe feature configuration {wanted!r}."
                )
            metadata = {
                **metadata,
                "feature_config": per_config["feature_config"],
                "feature_columns": per_config["feature_columns"],
            }
        feature_config = metadata["feature_config"]
        feature_columns = metadata["feature_columns"]
        hyperparameters = metadata.get("model_hyperparameters")
        if not hyperparameters:
            raise ValueError(
                f"Model hyperparameters are missing from {metadata_path}; "
                "run the updated Notebook 04 training cell once to persist them."
            )
        group_column = metadata["group_column"]
        oof_path = results_root / dataset_name / "model_oof_predictions.parquet"
        oof = pd.read_parquet(oof_path)
        oof = oof.loc[
            oof["feature_config"].eq(feature_config)
            & oof["model"].eq("logistic_regression"),
            ["problem_id", "submission_id_v0", "submission_id_v1", "fold"],
        ].copy()
        keys = ["problem_id", "submission_id_v0", "submission_id_v1"]
        if oof.empty or oof.duplicated(keys).any():
            raise ValueError(f"{dataset_name} OOF rows do not define unique selected fold assignments.")
        expected_pairs = set(
            map(tuple, frame[keys].itertuples(index=False, name=None))
        )
        observed_pairs = set(
            map(tuple, oof[keys].itertuples(index=False, name=None))
        )
        if expected_pairs != observed_pairs:
            raise ValueError(
                f"{dataset_name} selected OOF rows do not cover the prepared dataset exactly."
            )
        folds_per_group = oof.groupby("problem_id")["fold"].nunique()
        if not folds_per_group.eq(1).all():
            raise ValueError(f"{dataset_name} problem groups occur in multiple CV folds.")
        fold_model_dir = model_dir / feature_config / "fold_models"
        fold_model_dir.mkdir(parents=True, exist_ok=True)
        factories = make_model_factories(hyperparameters)

        for fold in sorted(oof["fold"].unique()):
            validation_groups = set(
                oof.loc[oof["fold"].eq(fold), "problem_id"].astype(str)
            )
            group_values = frame[group_column].astype(str)
            validation_mask = group_values.isin(validation_groups)
            train_frame = frame.loc[~validation_mask]
            validation_frame = frame.loc[validation_mask]
            train_groups = set(train_frame[group_column].astype(str))
            if not validation_groups or train_groups & validation_groups:
                raise ValueError(f"{dataset_name} fold {fold} is not group-disjoint.")
            if set(validation_frame[group_column].astype(str)) != validation_groups:
                raise ValueError(
                    f"{dataset_name} fold {fold} groups do not match its saved OOF assignments."
                )
            X_train = train_frame[feature_columns].astype(float)
            y_train = train_frame["energy_winner"].astype(int)
            if X_train.isna().any().any() or not np.isfinite(X_train.to_numpy()).all():
                raise ValueError(f"{dataset_name} fold {fold} training features are invalid.")
            if y_train.nunique() != 2:
                raise ValueError(f"{dataset_name} fold {fold} training set lacks a target class.")

            for model_name in MODEL_NAMES:
                model_path = fold_model_dir / f"{model_name}_fold_{fold}.joblib"
                provenance_path = fold_model_dir / f"{model_name}_fold_{fold}.json"
                if model_path.exists() or provenance_path.exists():
                    if not model_path.is_file() or not provenance_path.is_file():
                        raise FileExistsError(
                            f"Partial fold-model artifacts already exist for {model_path}; "
                            "refusing to overwrite."
                        )
                    existing = json.loads(provenance_path.read_text(encoding="utf-8"))
                    if (
                        existing.get("feature_config") != feature_config
                        or existing.get("fold") != int(fold)
                        or set(existing.get("train_groups", [])) != train_groups
                        or set(existing.get("validation_groups", [])) != validation_groups
                    ):
                        raise FileExistsError(
                            f"Existing fold-model provenance does not match {model_path}; "
                            "refusing to overwrite."
                        )
                    exported_rows.append(
                        {
                            "dataset": dataset_name,
                            "model": model_name,
                            "fold": int(fold),
                            "status": "already_exported",
                            "training_groups": len(train_groups),
                            "validation_groups": len(validation_groups),
                        }
                    )
                    continue

                fitted = factories[model_name]()
                fitted.fit(X_train, y_train)
                joblib.dump(fitted, model_path)
                provenance = {
                    "dataset": dataset_name,
                    "feature_config": feature_config,
                    "model": model_name,
                    "fold": int(fold),
                    "feature_columns": list(feature_columns),
                    "group_column": group_column,
                    "train_groups": sorted(train_groups),
                    "validation_groups": sorted(validation_groups),
                    "exported_from_saved_oof_fold_assignments": True,
                }
                _write_json_new(provenance_path, provenance)
                del fitted
                exported_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "fold": int(fold),
                        "status": "exported",
                        "training_groups": len(train_groups),
                        "validation_groups": len(validation_groups),
                    }
                )
    return pd.DataFrame(exported_rows)


def initialize_resource_experiment(
    project_root,
    training_repetitions=1,
    inference_repetitions=10,
    inference_passes=1,
    inference_sample_pairs=100,
    sampling_interval_seconds=0.1,
):
    for name, value in (
        ("training_repetitions", training_repetitions),
        ("inference_repetitions", inference_repetitions),
        ("inference_passes", inference_passes),
        ("inference_sample_pairs", inference_sample_pairs),
    ):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    root = Path(project_root).resolve()
    processed_dir = root / "Data" / "Processed"
    results_root = root / "Results"
    run_id = (
        datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    run_root = results_root / "resource_measurements" / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    logical_cores = psutil.cpu_count(logical=True) or 1
    physical_cores = psutil.cpu_count(logical=False)
    virtual_memory = psutil.virtual_memory()
    windows_gpus = _windows_gpu_names()
    torch_gpus = (
        [
            {"index": index, "name": torch.cuda.get_device_name(index)}
            for index in range(torch.cuda.device_count())
        ]
        if torch.cuda.is_available()
        else []
    )
    frequency = psutil.cpu_freq()
    environment = {
        "run_id": run_id,
        "measurement_datetime": datetime.now(timezone.utc).astimezone().isoformat(),
        "operating_system": platform.platform(),
        "system": platform.system(),
        "processor": platform.processor() or platform.machine(),
        "physical_cpu_cores": physical_cores,
        "logical_cpu_threads": logical_cores,
        "cpu_frequency_mhz": frequency.current if frequency else None,
        "total_ram_gb": round(virtual_memory.total / 1024**3, 3),
        "available_ram_at_start_gb": round(virtual_memory.available / 1024**3, 3),
        "windows_gpu_names": windows_gpus,
        "pytorch_cuda_available": torch.cuda.is_available(),
        "pytorch_cuda_devices": torch_gpus,
        "python_version": sys.version,
        "library_versions": _library_versions(),
        "process_memory_measurement": (
            "Python process RSS, sampled periodically with psutil; sampling can miss brief peaks."
        ),
        "process_cpu_measurement": (
            "Python process user/system CPU-time delta divided by task wall time and logical CPU threads; "
            "not system CPU utilization."
        ),
        "sampling_interval_seconds": sampling_interval_seconds,
    }
    energy_counter = EnergyCounter()
    environment.update(_energy_backend_environment(energy_counter))
    _write_json_new(run_root / "environment.json", environment)
    model_factories = None
    shared_model_hyperparameters = None
    run_metadata = {
        "run_id": run_id,
        "environment_file": "environment.json",
        "training_repetitions": training_repetitions,
        "inference_repetitions": inference_repetitions,
        "inference_passes_per_repetition": inference_passes,
        "inference_sample_pairs_requested": inference_sample_pairs,
        "inference_definition": (
            "Up to 100 deterministic grouped-CV held-out pairs are predicted once per "
            "repetition with their already-fitted fold models; model loading is excluded. "
            "Per-pair measurements are linearly extrapolated to the prepared dataset size."
        ),
        "training_definition": (
            "For each model and feature configuration, fresh estimators are fitted on all "
            "five GroupKFold training folds and once on the full prepared dataset. "
            "Prediction-time feature extraction is excluded because engineered features "
            "are prepared by Notebook 03; model artifact writes are excluded."
        ),
        "preprocessing": (
            "Feature columns come from each Notebook 04 configuration's metadata; "
            "estimator settings come from the dataset training metadata. "
            "Logistic Regression StandardScaler is included."
        ),
        "datasets": {},
    }

    datasets = {}
    configuration_names = ("config_A", "config_B", "combined")
    for dataset_name, file_name in DATASET_FILES.items():
        dataset_path = processed_dir / file_name
        model_dir = processed_dir / "models" / dataset_name
        metadata_path = model_dir / "training_metadata.json"
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Prepared dataset is missing: {dataset_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Run Notebook 04 first; missing {metadata_path}")
        dataset_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_hyperparameters = dataset_metadata.get("model_hyperparameters")
        if not model_hyperparameters:
            raise ValueError(
                f"Selected model hyperparameters are missing from {metadata_path}; "
                "rerun the updated Notebook 04 to save reproducible settings."
            )
        if shared_model_hyperparameters is None:
            shared_model_hyperparameters = model_hyperparameters
            model_factories = make_model_factories(model_hyperparameters)
        elif model_hyperparameters != shared_model_hyperparameters:
            raise ValueError(
                "Validated and significant datasets have different model settings; "
                "run them as separate measurement configurations."
            )
        frame = pd.read_parquet(dataset_path)
        oof_path = results_root / dataset_name / "model_oof_predictions.parquet"
        if not oof_path.is_file():
            raise FileNotFoundError(f"Notebook 04 OOF predictions are missing: {oof_path}")
        all_oof = pd.read_parquet(oof_path)
        keys = ["problem_id", "submission_id_v0", "submission_id_v1"]
        for config_name in configuration_names:
            config_dir = model_dir / config_name
            config_metadata_path = config_dir / "training_metadata.json"
            if not config_metadata_path.is_file():
                raise FileNotFoundError(
                    f"Run the updated Notebook 04 training cell to create "
                    f"{config_metadata_path}."
                )
            config_metadata = json.loads(
                config_metadata_path.read_text(encoding="utf-8")
            )
            feature_columns = config_metadata["feature_columns"]
            missing = sorted(set(feature_columns) - set(frame.columns))
            if missing:
                raise ValueError(
                    f"{dataset_name}/{config_name} data lacks features: {missing}"
                )
            X = frame[feature_columns].astype(float)
            y = frame["energy_winner"].astype(int)
            groups = frame["group_id"]
            if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
                raise ValueError(
                    f"{dataset_name}/{config_name} features have missing/non-finite values."
                )
            for model_name in MODEL_NAMES:
                model_path = config_dir / f"{model_name}.joblib"
                if not model_path.is_file():
                    raise FileNotFoundError(
                        f"Notebook 04 {dataset_name}/{config_name} model is missing: "
                        f"{model_path}"
                    )

            oof = all_oof.loc[
                all_oof["feature_config"].eq(config_name)
                & all_oof["model"].eq("logistic_regression"),
                keys + ["fold"],
            ].copy()
            if oof.empty or oof.duplicated(keys).any():
                raise ValueError(
                    f"{dataset_name}/{config_name} OOF rows do not define unique pairs."
                )
            expected_pairs = set(
                map(tuple, frame[keys].itertuples(index=False, name=None))
            )
            observed_pairs = set(
                map(tuple, oof[keys].itertuples(index=False, name=None))
            )
            if expected_pairs != observed_pairs:
                raise ValueError(
                    f"{dataset_name}/{config_name} OOF rows do not cover the prepared "
                    "dataset exactly."
                )
            if not oof.groupby("problem_id")["fold"].nunique().eq(1).all():
                raise ValueError(
                    f"{dataset_name}/{config_name} problem groups occur in multiple folds."
                )

            inference_sample = oof.sample(
                n=min(inference_sample_pairs, len(oof)), random_state=42
            ).reset_index(drop=True)
            fold_model_dir = config_dir / "fold_models"
            if not fold_model_dir.is_dir():
                raise FileNotFoundError(
                    f"Held-out inference requires fold models for every configuration: "
                    f"{fold_model_dir}. Re-run the updated Notebook 04 training cells."
                )
            fold_data = {}
            for fold in sorted(inference_sample["fold"].unique()):
                fold_rows = inference_sample.loc[
                    inference_sample["fold"].eq(fold), keys
                ]
                inference_frame = fold_rows.merge(
                    frame[keys + feature_columns],
                    on=keys,
                    how="left",
                    validate="one_to_one",
                    indicator=True,
                )
                if not inference_frame["_merge"].eq("both").all():
                    raise ValueError(
                        f"Could not match {dataset_name}/{config_name} sample fold "
                        f"{fold} to features."
                    )
                inference_frame = inference_frame.drop(columns="_merge")
                for model_name in MODEL_NAMES:
                    model_path = fold_model_dir / f"{model_name}_fold_{fold}.joblib"
                    provenance_path = fold_model_dir / f"{model_name}_fold_{fold}.json"
                    if not model_path.is_file() or not provenance_path.is_file():
                        raise FileNotFoundError(
                            f"Missing fold model or provenance for "
                            f"{dataset_name}/{config_name}/{model_name}, fold {fold}."
                        )
                    provenance = json.loads(
                        provenance_path.read_text(encoding="utf-8")
                    )
                    sample_groups = set(inference_frame["problem_id"].astype(str))
                    if (
                        sample_groups & set(provenance["train_groups"])
                        or not sample_groups.issubset(
                            set(provenance["validation_groups"])
                        )
                    ):
                        raise ValueError(
                            f"{dataset_name}/{config_name} sample fold {fold} is "
                            "inconsistent with its saved group-disjoint model."
                        )
                fold_data[int(fold)] = inference_frame

            dataset_key = f"{dataset_name}/{config_name}"
            datasets[dataset_key] = {
                "dataset_name": dataset_name,
                "frame": frame,
                "X": X,
                "y": y,
                "groups": groups,
                "feature_columns": feature_columns,
                "feature_config": config_name,
                "model_dir": config_dir,
                "fold_model_dir": fold_model_dir,
                "fold_data": fold_data,
                "n_dataset_pairs": int(len(frame)),
                "n_inference_pairs": int(len(inference_sample)),
                "energy_counter": energy_counter,
                "logical_cores": logical_cores,
                "sampling_interval_seconds": sampling_interval_seconds,
                "inference_passes": inference_passes,
            }
            dataset_root = run_root / dataset_name / config_name
            (dataset_root / "training").mkdir(parents=True, exist_ok=True)
            (dataset_root / "inference").mkdir(parents=True, exist_ok=True)
            run_metadata["datasets"][dataset_key] = {
                "prepared_dataset": str(dataset_path.relative_to(root)),
                "pairs": int(len(frame)),
                "problem_groups": int(groups.nunique()),
                "feature_config": config_name,
                "feature_columns": feature_columns,
                "model_hyperparameters": model_hyperparameters,
                "inference_groups_per_fold": {
                    str(fold): int(part["problem_id"].nunique())
                    for fold, part in fold_data.items()
                },
                "inference_sample_pairs": int(len(inference_sample)),
            }
            _write_json_new(
                dataset_root / "experiment_metadata.json",
                run_metadata["datasets"][dataset_key],
            )

    meter_rows = []
    for dataset in datasets.values():
        for model_name in MODEL_NAMES:
            for workload, repetitions in (
                ("training", training_repetitions),
                ("inference", inference_repetitions),
            ):
                for repetition in range(1, repetitions + 1):
                    for task in (workload, "idle"):
                        meter_rows.append(
                            {
                                "initial_energy_reading": None,
                                "final_energy_reading": None,
                                "meter_unit": None,
                                "measurement_duration_seconds": None,
                                "experiment_name": (
                                    f"Traditional {dataset['dataset_name']} "
                                    f"{dataset['feature_config']} {workload}"
                                ),
                                "dataset": dataset["dataset_name"],
                                "feature_config": dataset["feature_config"],
                                "model_name": model_name,
                                "task": task,
                                "repetition": repetition,
                                "notes": (
                                    f"Pair this {task} reading with {workload} "
                                    f"repetition {repetition}."
                                ),
                            }
                        )
    manual_meter_template = create_manual_meter_template(run_root, meter_rows)

    state = {
        "root": root,
        "run_id": run_id,
        "run_root": run_root,
        "manual_meter_template": manual_meter_template,
        "environment": environment,
        "run_metadata": run_metadata,
        "datasets": datasets,
        "energy_counter": energy_counter,
        "model_factories": model_factories,
        "training_repetitions": training_repetitions,
        "inference_repetitions": inference_repetitions,
        "inference_passes": inference_passes,
        "inference_sample_pairs": inference_sample_pairs,
        "logical_cores": logical_cores,
        "sampling_interval_seconds": sampling_interval_seconds,
    }
    return state


def initialize_codebert_resource_experiment(
    project_root,
    sampling_interval_seconds=0.1,
    training_repetitions_by_dataset=None,
):
    """training_repetitions_by_dataset: optional dict like
    {"validated": 3, "significant": 10} used only to size the manual
    power-meter template and run_metadata; actual training repetitions
    are controlled by the training_repetitions argument passed to
    train_and_measure_codebert_dataset for each dataset.
    """
    repetitions_by_dataset = training_repetitions_by_dataset or {}
    root = Path(project_root).resolve()
    processed_dir = root / "Data" / "Processed"
    results_root = root / "Results"
    run_id = (
        datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    run_root = results_root / "resource_measurements" / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    logical_cores = psutil.cpu_count(logical=True) or 1
    physical_cores = psutil.cpu_count(logical=False)
    virtual_memory = psutil.virtual_memory()
    frequency = psutil.cpu_freq()
    environment = {
        "run_id": run_id,
        "measurement_datetime": datetime.now(timezone.utc).astimezone().isoformat(),
        "operating_system": platform.platform(),
        "system": platform.system(),
        "processor": platform.processor() or platform.machine(),
        "physical_cpu_cores": physical_cores,
        "logical_cpu_threads": logical_cores,
        "cpu_frequency_mhz": frequency.current if frequency else None,
        "total_ram_gb": round(virtual_memory.total / 1024**3, 3),
        "available_ram_at_start_gb": round(virtual_memory.available / 1024**3, 3),
        "python_version": sys.version,
        "library_versions": _library_versions(),
        "measurement_device": "CPU",
        "gpu_monitoring_included": False,
        "sampling_interval_seconds": sampling_interval_seconds,
    }
    energy_counter = EnergyCounter()
    environment.update(_energy_backend_environment(energy_counter))
    _write_json_new(run_root / "environment.json", environment)
    datasets = {}
    for dataset_name, file_name in DATASET_FILES.items():
        dataset_path = processed_dir / file_name
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Prepared dataset is missing: {dataset_path}")
        datasets[dataset_name] = {
            "dataset_name": dataset_name,
            "dataset_path": dataset_path,
            "model_dir": processed_dir / "models" / dataset_name,
            "logical_cores": logical_cores,
            "sampling_interval_seconds": sampling_interval_seconds,
            "energy_counter": energy_counter,
        }

    run_metadata = {
        "run_id": run_id,
        "environment_file": "environment.json",
        "model": "frozen CodeBERT embeddings with Logistic Regression head",
        "measurement_device": "CPU",
        "inference_sample_pairs_requested": 100,
        "inference_repetitions_requested": 10,
        "training_repetitions_requested_by_dataset": dict(repetitions_by_dataset),
        "training_definition": (
            "Grouped five-fold evaluation and final head training, including tokenizer/encoder "
            "loading, frozen-encoder embedding extraction, and result artifact writes, repeated "
            "training_repetitions times per dataset (validated=3, significant=10 per supervisor "
            "feedback)."
        ),
        "inference_definition": (
            "Sampled out-of-fold pairs are encoded and predicted by their already-fitted "
            "group-held-out fold heads for 10 repetitions; model loading is excluded. "
            "Energy per pair is extrapolated linearly to the prepared dataset pair count."
        ),
        "datasets": {},
    }
    meter_rows = []
    for dataset_name in datasets:
        training_reps = repetitions_by_dataset.get(dataset_name, 1)
        for workload, repetitions in (("training", training_reps), ("inference", 10)):
            for repetition in range(1, repetitions + 1):
                for task in (workload, "idle"):
                    meter_rows.append(
                        {
                            "initial_energy_reading": None,
                            "final_energy_reading": None,
                            "meter_unit": None,
                            "measurement_duration_seconds": None,
                            "experiment_name": f"CodeBERT {dataset_name} {workload}",
                            "dataset": dataset_name,
                            "model_name": "codebert_frozen_embeddings_logistic_regression",
                            "task": task,
                            "repetition": repetition,
                            "notes": (
                                f"Pair this {task} reading with {workload} repetition {repetition}."
                            ),
                        }
                    )
    manual_meter_template = create_manual_meter_template(run_root, meter_rows)
    return {
        "root": root,
        "run_id": run_id,
        "run_root": run_root,
        "manual_meter_template": manual_meter_template,
        "environment": environment,
        "energy_counter": energy_counter,
        "logical_cores": logical_cores,
        "sampling_interval_seconds": sampling_interval_seconds,
        "datasets": datasets,
        "run_metadata": run_metadata,
    }


def _codebert_dataset(state, dataset_name):
    try:
        return state["datasets"][dataset_name]
    except KeyError as exc:
        raise ValueError(f"Unknown CodeBERT dataset: {dataset_name!r}") from exc


def _sample_workload_with_codecarbon(
    workload,
    energy_counter,
    logical_cores,
    interval_seconds,
    project_name="energy_aware_recommendation",
):
    try:
        from codecarbon import EmissionsTracker
    except ImportError:
        tracker = None
    else:
        tracker = EmissionsTracker(
            project_name=project_name,
            output_methods=[],
            log_level="error",
        )
        tracker.start()

    try:
        measurement, result = _sample_workload(
            workload,
            energy_counter,
            logical_cores,
            interval_seconds,
        )
    finally:
        if tracker is not None:
            tracker.stop()

    if tracker is None:
        measurement["codecarbon_estimated_energy_joules"] = None
        measurement["codecarbon_estimate_status"] = "unavailable: CodeCarbon is not installed"
    else:
        emissions_data = tracker.final_emissions_data
        if emissions_data is None:
            raise RuntimeError("CodeCarbon did not return final emissions data.")
        measurement["codecarbon_estimated_energy_joules"] = (
            float(emissions_data.energy_consumed) * 3_600_000
        )
        measurement["codecarbon_estimate_status"] = "estimated"
    return measurement, result


def _sample_codebert_workload(workload, state):
    return _sample_workload_with_codecarbon(
        workload,
        state["energy_counter"],
        state["logical_cores"],
        state["sampling_interval_seconds"],
        project_name="energy_aware_recommendation_codebert",
    )


def _save_codebert_run_metadata_if_complete(state):
    dataset_names = tuple(state["datasets"])
    expected_files = (
        "training_measurements.csv",
        "inference_measurements.csv",
    )
    if not all(
        (state["run_root"] / "codebert" / name / filename).is_file()
        for name in dataset_names
        for filename in expected_files
    ):
        return

    for dataset_name in dataset_names:
        dataset = state["datasets"][dataset_name]
        output = state["run_root"] / "codebert" / dataset_name
        _write_json_new(
            output / "measurement_status.json",
            {
                "dataset": dataset_name,
                "run_id": state["run_id"],
                "encoder_frozen": True,
                "measurement_device": "CPU",
                "training_encoder_loading_included": True,
                "inference_encoder_loading_included": False,
                "gpu_monitoring_included": False,
                "energy_source": state["energy_counter"].backend,
                "actual_energy_available": state["energy_counter"].backend is not None,
                "training_measurements": "training_measurements.csv",
                "inference_measurements": "inference_measurements.csv",
                "external_power_meter_template": str(
                    state["manual_meter_template"].relative_to(state["root"])
                ),
                "prepared_dataset": str(dataset["dataset_path"].relative_to(state["root"])),
            },
        )
        state["run_metadata"]["datasets"][dataset_name] = {
            "prepared_dataset": str(dataset["dataset_path"].relative_to(state["root"])),
            "training_measurements": str(
                (output / "training_measurements.csv").relative_to(state["root"])
            ),
            "inference_measurements": str(
                (output / "inference_measurements.csv").relative_to(state["root"])
            ),
            "measurement_status_file": str(
                (output / "measurement_status.json").relative_to(state["root"])
            ),
        }
    _write_json_new(state["run_root"] / "run_metadata.json", state["run_metadata"])


def train_and_measure_codebert_dataset(
    state,
    dataset_name,
    max_length=512,
    batch_size=8,
    training_repetitions=1,
):
    """Train the CodeBERT head and measure training resources.

    training_repetitions repeats the complete grouped-training workload
    (tokenizer/encoder loading, embedding extraction, five-fold grouped
    fitting, and final full-data fit) that many times, mirroring how the
    tabular models in run_training_measurements are repeated. Each
    repetition overwrites the saved model/metadata artifacts with an
    identical deterministic result (same seed, same data); only the
    resource measurement differs per repetition. Per professor's
    feedback: use training_repetitions=3 for the validated dataset and
    training_repetitions=10 for the significant dataset.
    """
    from experiment_utils import train_codebert_dataset

    if not isinstance(training_repetitions, int) or training_repetitions < 1:
        raise ValueError("training_repetitions must be a positive integer.")

    dataset = _codebert_dataset(state, dataset_name)

    def train():
        return train_codebert_dataset(
            dataset_name=dataset_name,
            dataset_path=dataset["dataset_path"],
            results_dir=state["root"] / "Results" / dataset_name,
            model_dir=dataset["model_dir"],
            max_length=max_length,
            batch_size=batch_size,
            force_cpu=True,
        )

    measurements = []
    performance = None
    for repetition in range(1, training_repetitions + 1):
        measurement, performance = _sample_codebert_workload(
            train,
            state,
        )
        training_metadata = json.loads(
            (dataset["model_dir"] / "codebert_metadata.json").read_text(encoding="utf-8")
        )
        measurement.update(
            {
                "dataset": dataset_name,
                "model": "codebert_frozen_embeddings_logistic_regression",
                "feature_config": "codebert_embeddings",
                "task": "training",
                "repetition": repetition,
                "measurement_device": "cpu",
                "encoder_loading_included": True,
                "training_includes_embedding_extraction": True,
                "gpu_monitoring_included": False,
                "n_training_pairs": training_metadata["n_pairs"],
                "n_problem_groups": training_metadata["n_problem_groups"],
                "idle_baseline_energy_joules": None,
                "net_actual_energy_joules": None,
            }
        )
        measurements.append(measurement)
        if state["energy_counter"].backend is not None:
            idle = _paired_idle(
                measurement["elapsed_seconds"],
                dataset,
                measurement["model"],
                "codebert_embeddings",
                "training",
                repetition,
            )
            measurement["idle_baseline_energy_joules"] = idle["actual_energy_joules"]
            measurement["net_actual_energy_joules"] = (
                measurement["actual_energy_joules"] - idle["actual_energy_joules"]
                if measurement["actual_energy_joules"] is not None
                and idle["actual_energy_joules"] is not None
                else None
            )
            measurements.append(idle)

    result = pd.DataFrame(measurements)
    output = state["run_root"] / "codebert" / dataset_name
    _write_csv_new(output / "training_measurements.csv", result)
    _save_codebert_run_metadata_if_complete(state)
    return performance, result


def measure_codebert_inference(
    state,
    dataset_name,
    inference_pairs=100,
    inference_repetitions=10,
    batch_size=8,
):
    from experiment_utils import codebert_measurement_tasks

    if not isinstance(inference_repetitions, int) or inference_repetitions < 1:
        raise ValueError("inference_repetitions must be a positive integer.")
    dataset = _codebert_dataset(state, dataset_name)
    tasks = codebert_measurement_tasks(
        dataset["dataset_path"],
        dataset["model_dir"],
        state["root"] / "Results" / dataset_name,
        batch_size=batch_size,
        inference_pairs=inference_pairs,
        force_cpu=True,
    )
    measured_rows = []
    idle_rows = []
    for repetition in range(1, inference_repetitions + 1):
        measurement, _ = _sample_codebert_workload(
            tasks["inference"],
            state,
        )
        measurement.update(
            {
                "dataset": dataset_name,
                "model": "codebert_frozen_embeddings_logistic_regression",
                "feature_config": "codebert_embeddings",
                "task": "inference",
                "repetition": repetition,
                "n_inference_pairs": tasks["inference_pairs"],
                "n_inference_predictions": tasks["inference_pairs"],
                "extrapolation_target_pairs": tasks["dataset_pairs"],
                "inference_sample_seed": tasks["inference_sample_seed"],
                "measurement_device": str(tasks["device"]),
                "encoder_loading_included": False,
                "gpu_monitoring_included": False,
            }
        )
        energy = measurement["actual_energy_joules"]
        measurement["gross_actual_energy_joules_per_pair"] = (
            energy / tasks["inference_pairs"] if energy is not None else None
        )
        idle = None
        if state["energy_counter"].backend is not None:
            idle = _paired_idle(
                measurement["elapsed_seconds"],
                dataset,
                measurement["model"],
                "codebert_embeddings",
                "inference",
                repetition,
            )
            net_energy = (
                energy - idle["actual_energy_joules"]
                if energy is not None and idle["actual_energy_joules"] is not None
                else None
            )
            measurement["idle_baseline_energy_joules"] = idle["actual_energy_joules"]
            measurement["net_actual_energy_joules"] = net_energy
            idle["n_inference_pairs"] = tasks["inference_pairs"]
            idle_rows.append(idle)
        else:
            net_energy = None
            measurement["idle_baseline_energy_joules"] = None
            measurement["net_actual_energy_joules"] = None
        measurement["net_actual_energy_joules_per_pair"] = (
            net_energy / tasks["inference_pairs"] if net_energy is not None else None
        )
        codecarbon_energy = measurement["codecarbon_estimated_energy_joules"]
        measurement["codecarbon_estimated_energy_joules_per_pair"] = (
            codecarbon_energy / tasks["inference_pairs"]
            if codecarbon_energy is not None
            else None
        )
        measurement["extrapolated_gross_actual_energy_joules"] = (
            energy / tasks["inference_pairs"] * tasks["dataset_pairs"]
            if energy is not None
            else None
        )
        measurement["extrapolated_net_actual_energy_joules"] = (
            net_energy / tasks["inference_pairs"] * tasks["dataset_pairs"]
            if net_energy is not None
            else None
        )
        measurement["extrapolated_codecarbon_estimated_energy_joules"] = (
            codecarbon_energy / tasks["inference_pairs"] * tasks["dataset_pairs"]
            if codecarbon_energy is not None
            else None
        )
        measured_rows.append(measurement)

    measurements = pd.DataFrame([*measured_rows, *idle_rows])
    output = state["run_root"] / "codebert" / dataset_name
    _write_csv_new(output / "inference_measurements.csv", measurements)
    _save_codebert_run_metadata_if_complete(state)
    return measurements


def run_training_measurements(state):
    rows = []
    idle_rows = []
    for dataset in state["datasets"].values():
        for model_name in MODEL_NAMES:
            for repetition in range(1, state["training_repetitions"] + 1):
                def train_grouped_cv_and_final_model(
                    model_name=model_name,
                    X=dataset["X"],
                    y=dataset["y"],
                    groups=dataset["groups"],
                ):
                    splitter = GroupKFold(n_splits=5)
                    for train_indices, validation_indices in splitter.split(
                        X, y, groups
                    ):
                        model = state["model_factories"][model_name]()
                        model.fit(X.iloc[train_indices], y.iloc[train_indices])
                        validation_X = X.iloc[validation_indices]
                        model.predict(validation_X)
                        if hasattr(model, "predict_proba"):
                            model.predict_proba(validation_X)
                    final_model = state["model_factories"][model_name]()
                    final_model.fit(X, y)

                measurement, _ = _sample_workload_with_codecarbon(
                    train_grouped_cv_and_final_model,
                    state["energy_counter"],
                    state["logical_cores"],
                    state["sampling_interval_seconds"],
                )
                measurement.update(
                    {
                        "dataset": dataset["dataset_name"],
                        "model": model_name,
                        "feature_config": dataset["feature_config"],
                        "task": "training",
                        "repetition": repetition,
                        "n_training_samples": len(dataset["X"]),
                        "n_training_groups": int(dataset["groups"].nunique()),
                        "n_features": dataset["X"].shape[1],
                        "group_kfold_splits": 5,
                        "full_dataset_fit_included": True,
                    }
                )
                idle = _paired_idle(
                    measurement["elapsed_seconds"],
                    dataset,
                    model_name,
                    dataset["feature_config"],
                    "training",
                    repetition,
                )
                measurement["idle_baseline_energy_joules"] = idle[
                    "actual_energy_joules"
                ]
                measurement["net_actual_energy_joules"] = (
                    measurement["actual_energy_joules"]
                    - idle["actual_energy_joules"]
                    if measurement["actual_energy_joules"] is not None
                    and idle["actual_energy_joules"] is not None
                    else None
                )
                rows.append(measurement)
                idle_rows.append(idle)

    measurements = pd.DataFrame(rows)
    idle_measurements = pd.DataFrame(idle_rows)
    for dataset in state["datasets"].values():
        dataset_name = dataset["dataset_name"]
        feature_config = dataset["feature_config"]
        output = (
            state["run_root"]
            / dataset_name
            / feature_config
            / "training"
        )
        selected_measurements = measurements.loc[
            measurements["dataset"].eq(dataset_name)
            & measurements["feature_config"].eq(feature_config)
        ]
        selected_idle = idle_measurements.loc[
            idle_measurements["dataset"].eq(dataset_name)
            & idle_measurements["feature_config"].eq(feature_config)
        ]
        _write_csv_new(
            output / "training_repetitions.csv",
            selected_measurements,
        )
        _write_csv_new(
            output / "idle_baseline_repetitions.csv",
            selected_idle,
        )
    state["training_measurements"] = measurements
    state["training_idle_measurements"] = idle_measurements
    return measurements, idle_measurements


def run_inference_measurements(state):
    rows = []
    sample_fold_rows = []
    idle_rows = []
    for dataset in state["datasets"].values():
        fold_inputs = {}
        fold_models = {}
        for fold, inference_frame in dataset["fold_data"].items():
            fold_inputs[fold] = inference_frame[
                dataset["feature_columns"]
            ].astype(float)
        for model_name in MODEL_NAMES:
            for fold in dataset["fold_data"]:
                model_path = (
                    dataset["fold_model_dir"]
                    / f"{model_name}_fold_{fold}.joblib"
                )
                fold_models[fold] = joblib.load(model_path)
            for repetition in range(1, state["inference_repetitions"] + 1):
                def predict_sampled_oof():
                    for _ in range(state["inference_passes"]):
                        for fold, X_test in fold_inputs.items():
                            model = fold_models[fold]
                            if hasattr(model, "predict_proba"):
                                model.predict_proba(X_test)
                            else:
                                model.predict(X_test)

                measurement, _ = _sample_workload_with_codecarbon(
                    predict_sampled_oof,
                    state["energy_counter"],
                    state["logical_cores"],
                    state["sampling_interval_seconds"],
                )
                prediction_count = (
                    dataset["n_inference_pairs"] * state["inference_passes"]
                )
                measurement.update(
                    {
                        "dataset": dataset["dataset_name"],
                        "model": model_name,
                        "feature_config": dataset["feature_config"],
                        "task": "inference",
                        "repetition": repetition,
                        "n_unique_samples": dataset["n_inference_pairs"],
                        "n_predictions": prediction_count,
                        "inference_passes": state["inference_passes"],
                        "dataset_pairs_for_extrapolation": dataset["n_dataset_pairs"],
                        "inference_extrapolation_factor": (
                            dataset["n_dataset_pairs"] / dataset["n_inference_pairs"]
                        ),
                        "average_inference_time_per_sample_seconds": (
                            measurement["elapsed_seconds"] / prediction_count
                        ),
                        "predictions_per_second": (
                            prediction_count / measurement["elapsed_seconds"]
                            if measurement["elapsed_seconds"]
                            else np.nan
                        ),
                    }
                )
                idle = _paired_idle(
                    measurement["elapsed_seconds"],
                    dataset,
                    model_name,
                    dataset["feature_config"],
                    "inference",
                    repetition,
                )
                measurement["idle_baseline_energy_joules"] = idle[
                    "actual_energy_joules"
                ]
                measurement["net_actual_energy_joules"] = (
                    measurement["actual_energy_joules"]
                    - idle["actual_energy_joules"]
                    if measurement["actual_energy_joules"] is not None
                    and idle["actual_energy_joules"] is not None
                    else None
                )
                measured_energy = measurement["actual_energy_joules"]
                net_energy = measurement["net_actual_energy_joules"]
                estimated_energy = measurement["codecarbon_estimated_energy_joules"]
                measurement["gross_actual_energy_joules_per_pair"] = (
                    measured_energy / prediction_count
                    if measured_energy is not None
                    else None
                )
                measurement["net_actual_energy_joules_per_pair"] = (
                    net_energy / prediction_count if net_energy is not None else None
                )
                measurement["extrapolated_gross_actual_energy_joules"] = (
                    measurement["gross_actual_energy_joules_per_pair"]
                    * dataset["n_dataset_pairs"]
                    if measured_energy is not None
                    else None
                )
                measurement["extrapolated_net_actual_energy_joules"] = (
                    measurement["net_actual_energy_joules_per_pair"]
                    * dataset["n_dataset_pairs"]
                    if net_energy is not None
                    else None
                )
                measurement["codecarbon_estimated_energy_joules_per_pair"] = (
                    estimated_energy / prediction_count
                    if estimated_energy is not None
                    else None
                )
                measurement["extrapolated_codecarbon_estimated_energy_joules"] = (
                    measurement["codecarbon_estimated_energy_joules_per_pair"]
                    * dataset["n_dataset_pairs"]
                    if estimated_energy is not None
                    else None
                )
                rows.append(measurement)
                idle_rows.append(idle)
                for fold, inference_frame in dataset["fold_data"].items():
                    sample_fold_rows.append(
                        {
                            "dataset": dataset["dataset_name"],
                            "feature_config": dataset["feature_config"],
                            "fold": fold,
                            "n_unique_samples": len(inference_frame),
                        }
                    )
            fold_models.clear()

    measurements = pd.DataFrame(rows)
    fold_measurements = pd.DataFrame(sample_fold_rows).drop_duplicates()
    idle_measurements = pd.DataFrame(idle_rows)
    for dataset in state["datasets"].values():
        dataset_name = dataset["dataset_name"]
        feature_config = dataset["feature_config"]
        output = (
            state["run_root"]
            / dataset_name
            / feature_config
            / "inference"
        )
        selected_measurements = measurements.loc[
            measurements["dataset"].eq(dataset_name)
            & measurements["feature_config"].eq(feature_config)
        ]
        selected_folds = fold_measurements.loc[
            fold_measurements["dataset"].eq(dataset_name)
            & fold_measurements["feature_config"].eq(feature_config)
        ]
        selected_idle = idle_measurements.loc[
            idle_measurements["dataset"].eq(dataset_name)
            & idle_measurements["feature_config"].eq(feature_config)
        ]
        _write_csv_new(
            output / "inference_repetitions.csv",
            selected_measurements,
        )
        _write_csv_new(
            output / "inference_sample_by_fold.csv",
            selected_folds,
        )
        _write_csv_new(
            output / "idle_baseline_repetitions.csv",
            selected_idle,
        )
    state["inference_measurements"] = measurements
    state["inference_fold_measurements"] = fold_measurements
    state["inference_idle_measurements"] = idle_measurements
    return measurements, fold_measurements, idle_measurements


def create_manual_meter_template(run_root, template_rows=None):
    path = Path(run_root) / "external_power_meter_manual_entry.csv"
    if path.exists():
        if template_rows is not None:
            raise FileExistsError(f"Refusing to overwrite manual-meter template: {path}")
        return path
    columns = [
        "initial_energy_reading",
        "final_energy_reading",
        "meter_unit",
        "measurement_duration_seconds",
        "experiment_name",
        "model_name",
        "task",
        "repetition",
        "notes",
    ]
    if template_rows and any("dataset" in row for row in template_rows):
        columns.insert(columns.index("model_name"), "dataset")
    if template_rows and any("feature_config" in row for row in template_rows):
        columns.insert(columns.index("model_name"), "feature_config")
    _write_csv_new(path, pd.DataFrame(template_rows, columns=columns))
    return path


def process_manual_meter_entries(template_path, results_path):
    template_path = Path(template_path)
    results_path = Path(results_path)
    entries = pd.read_csv(template_path)
    if entries.empty:
        return pd.DataFrame()
    if results_path.exists():
        raise FileExistsError(f"Refusing to overwrite manual-meter results: {results_path}")
    required = [
        "initial_energy_reading",
        "final_energy_reading",
        "meter_unit",
        "measurement_duration_seconds",
        "experiment_name",
        "model_name",
        "task",
        "repetition",
    ]
    missing = sorted(set(required) - set(entries.columns))
    if missing:
        raise ValueError(f"Manual meter template is missing columns: {missing}")
    if entries[required].isna().any().any():
        raise ValueError("Complete every required manual meter field before processing.")
    factors = {
        "j": 1.0,
        "joule": 1.0,
        "joules": 1.0,
        "wh": 3600.0,
        "kwh": 3_600_000.0,
        "mwh": 3.6,
    }
    rows = []
    for _, entry in entries.iterrows():
        unit = str(entry["meter_unit"]).strip().lower()
        if unit not in factors:
            raise ValueError(
                f"Unsupported meter unit {entry['meter_unit']!r}; use J, Wh, kWh, or mWh."
            )
        initial = float(entry["initial_energy_reading"])
        final = float(entry["final_energy_reading"])
        duration = float(entry["measurement_duration_seconds"])
        if not np.isfinite([initial, final, duration]).all():
            raise ValueError("Meter readings and duration must be finite numbers.")
        if final < initial or duration <= 0:
            raise ValueError("Final reading must not be below initial; duration must be positive.")
        task = str(entry["task"]).strip().lower()
        if task not in {"training", "inference", "idle"}:
            raise ValueError("Manual meter task must be training, inference, or idle.")
        repetition = int(entry["repetition"])
        if repetition < 1:
            raise ValueError("Repetition number must be at least one.")
        rows.append(
            {
                **entry.to_dict(),
                "task": task,
                "repetition": repetition,
                "energy_difference_in_meter_units": final - initial,
                "actual_energy_joules": (final - initial) * factors[unit],
                "energy_source": "External power meter (manual entry)",
                "energy_scope": (
                    "Whole-system wall energy; not CPU/package energy."
                ),
                "measurement_type": "manual external-meter reading",
            }
        )
    result = pd.DataFrame(rows)
    _write_csv_new(results_path, result)
    return result


def summarize_resources(frame, task):
    if frame.empty:
        return pd.DataFrame()
    selected = frame.loc[frame["task"].eq(task)]
    if selected.empty:
        return pd.DataFrame()
    aggregations = {
        "repetitions": ("repetition", "nunique"),
        "mean_runtime_seconds": ("elapsed_seconds", "mean"),
        "std_runtime_seconds": ("elapsed_seconds", "std"),
        "mean_process_cpu_utilization_pct_of_total": (
            "average_process_cpu_utilization_pct_of_total",
            "mean",
        ),
        "mean_peak_process_memory_mb": ("peak_process_memory_mb", "mean"),
        "std_peak_process_memory_mb": ("peak_process_memory_mb", "std"),
        "mean_memory_increase_mb": ("memory_increase_during_task_mb", "mean"),
        "mean_actual_energy_joules": ("actual_energy_joules", "mean"),
        "std_actual_energy_joules": ("actual_energy_joules", "std"),
        "mean_net_actual_energy_joules": ("net_actual_energy_joules", "mean"),
        "std_net_actual_energy_joules": ("net_actual_energy_joules", "std"),
        "mean_codecarbon_estimated_energy_joules": (
            "codecarbon_estimated_energy_joules",
            "mean",
        ),
    }
    if task == "inference":
        aggregations.update(
            {
                "mean_inference_sample_pairs": ("n_unique_samples", "mean"),
                "mean_dataset_extrapolation_factor": (
                    "inference_extrapolation_factor",
                    "mean",
                ),
                "mean_seconds_per_prediction": (
                    "average_inference_time_per_sample_seconds",
                    "mean",
                ),
                "mean_predictions_per_second": ("predictions_per_second", "mean"),
                "mean_gross_actual_energy_joules_per_pair": (
                    "gross_actual_energy_joules_per_pair",
                    "mean",
                ),
                "mean_net_actual_energy_joules_per_pair": (
                    "net_actual_energy_joules_per_pair",
                    "mean",
                ),
                "mean_extrapolated_gross_actual_energy_joules": (
                    "extrapolated_gross_actual_energy_joules",
                    "mean",
                ),
                "mean_extrapolated_net_actual_energy_joules": (
                    "extrapolated_net_actual_energy_joules",
                    "mean",
                ),
                "mean_codecarbon_estimated_energy_joules_per_pair": (
                    "codecarbon_estimated_energy_joules_per_pair",
                    "mean",
                ),
                "mean_extrapolated_codecarbon_estimated_energy_joules": (
                    "extrapolated_codecarbon_estimated_energy_joules",
                    "mean",
                ),
            }
        )
    return selected.groupby(
        ["dataset", "model", "feature_config"], as_index=False
    ).agg(**aggregations)


def save_resource_summaries(state):
    training = summarize_resources(state["training_measurements"], "training")
    inference = summarize_resources(state["inference_measurements"], "inference")
    for dataset in state["datasets"].values():
        dataset_name = dataset["dataset_name"]
        feature_config = dataset["feature_config"]
        root = state["run_root"] / dataset_name / feature_config
        training_rows = training.loc[
            training["dataset"].eq(dataset_name)
            & training["feature_config"].eq(feature_config)
        ]
        inference_rows = inference.loc[
            inference["dataset"].eq(dataset_name)
            & inference["feature_config"].eq(feature_config)
        ]
        _write_csv_new(
            root / "training" / "training_summary.csv",
            training_rows,
        )
        _write_csv_new(
            root / "inference" / "inference_summary.csv",
            inference_rows,
        )
        status = {
            "run_id": state["run_id"],
            "dataset": dataset_name,
            "feature_config": feature_config,
            "runtime_and_process_resource_measurements_available": True,
            "actual_energy_available": state["energy_counter"].backend is not None,
            "actual_energy_source": state["energy_counter"].backend,
            "actual_energy_scope": state["energy_counter"].scope,
            "training_repetitions_requested": state["training_repetitions"],
            "inference_repetitions_requested": state["inference_repetitions"],
            "inference_passes_per_repetition": state["inference_passes"],
            "measurement_datetime": state["environment"]["measurement_datetime"],
            "results_directory": str(root.relative_to(state["root"])),
        }
        _write_json_new(root / "measurement_status.json", status)
    _write_json_new(state["run_root"] / "run_metadata.json", state["run_metadata"])
    return training, inference


def run_codecarbon_estimates(state, repetitions=1):
    try:
        from codecarbon import EmissionsTracker
    except ImportError as exc:
        raise ImportError(
            "Install CodeCarbon to enable estimates: pip install codecarbon"
        ) from exc

    rows = []
    for dataset in state["datasets"].values():
        for model_name in MODEL_NAMES:
            estimator_by_fold = {
                fold: joblib.load(
                    dataset["fold_model_dir"]
                    / f"{model_name}_fold_{fold}.joblib"
                )
                for fold in dataset["fold_data"]
            }

            def infer_with_saved_folds(estimators=estimator_by_fold, run=dataset):
                for fold, part in run["fold_data"].items():
                    features = part[run["feature_columns"]].astype(float)
                    for _ in range(state["inference_passes"]):
                        model = estimators[fold]
                        if hasattr(model, "predict_proba"):
                            model.predict_proba(features)
                        else:
                            model.predict(features)

            def train_grouped_cv_and_final_model(
                model_name=model_name,
                X=dataset["X"],
                y=dataset["y"],
                groups=dataset["groups"],
            ):
                for train_indices, validation_indices in GroupKFold(
                    n_splits=5
                ).split(X, y, groups):
                    model = state["model_factories"][model_name]()
                    model.fit(X.iloc[train_indices], y.iloc[train_indices])
                    validation_X = X.iloc[validation_indices]
                    model.predict(validation_X)
                    if hasattr(model, "predict_proba"):
                        model.predict_proba(validation_X)
                final_model = state["model_factories"][model_name]()
                final_model.fit(X, y)

            workloads = {
                "training": train_grouped_cv_and_final_model,
                "inference": infer_with_saved_folds,
            }
            for task_name, workload in workloads.items():
                for repetition in range(1, repetitions + 1):
                    tracker = EmissionsTracker(
                        project_name="energy_aware_recommendation",
                        output_methods=[],
                        log_level="error",
                    )
                    started = time.perf_counter()
                    tracker.start()
                    try:
                        workload()
                    finally:
                        tracker.stop()
                    elapsed = time.perf_counter() - started
                    energy_kwh = tracker.final_emissions_data.energy_consumed
                    rows.append(
                        {
                            "dataset": dataset["dataset_name"],
                            "model": model_name,
                            "feature_config": dataset["feature_config"],
                            "task": task_name,
                            "repetition": repetition,
                            "elapsed_seconds": elapsed,
                            "estimated_energy_joules": float(energy_kwh) * 3_600_000,
                            "measurement_source": "CodeCarbon estimate",
                            "is_estimate": True,
                            "tracker_configuration": json.dumps(
                                {
                                    "project_name": "energy_aware_recommendation",
                                    "output_methods": [],
                                    "model_loading_included": False,
                                }
                            ),
                        }
                    )
            del estimator_by_fold
    estimates = pd.DataFrame(rows)
    for dataset in state["datasets"].values():
        dataset_name = dataset["dataset_name"]
        feature_config = dataset["feature_config"]
        for task_name in ("training", "inference"):
            _write_csv_new(
                state["run_root"]
                / dataset_name
                / feature_config
                / task_name
                / "codecarbon_estimates.csv",
                estimates.loc[
                    estimates["dataset"].eq(dataset_name)
                    & estimates["feature_config"].eq(feature_config)
                    & estimates["task"].eq(task_name)
                ],
            )
    return estimates


def run_codebert_resource_measurements(
    state,
    training_repetitions=1,
    inference_repetitions=10,
    inference_pairs=100,
    training_repetitions_by_dataset=None,
):
    """Convenience wrapper running training + inference measurement for every dataset.

    training_repetitions_by_dataset optionally overrides training_repetitions per
    dataset name, e.g. {"validated": 3, "significant": 10}, per professor's feedback.
    """
    repetitions_by_dataset = training_repetitions_by_dataset or {}
    rows = []
    for dataset_name in state["datasets"]:
        dataset_repetitions = repetitions_by_dataset.get(dataset_name, training_repetitions)
        _, training = train_and_measure_codebert_dataset(
            state,
            dataset_name,
            training_repetitions=dataset_repetitions,
        )
        inference = measure_codebert_inference(
            state,
            dataset_name,
            inference_pairs=inference_pairs,
            inference_repetitions=inference_repetitions,
        )
        measurements = pd.concat([training, inference], ignore_index=True, sort=False)
        output = state["run_root"] / "codebert" / dataset_name
        _write_csv_new(
            output / "codebert_resource_measurements.csv",
            measurements,
        )
        rows.append(measurements)
    return pd.concat(rows, ignore_index=True, sort=False)
