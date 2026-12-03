"""Shared data, split validation, scaling and checkpoint utilities for probabilistic training."""

from __future__ import annotations

import argparse

import hashlib

import json

import math

import os

from pathlib import Path

import random

import sys

import tempfile

import time

from typing import Any

import numpy as np

import pandas as pd

import torch

from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent

HOUR_NS = 3_600_000_000_000

FEATURE_NAMES = [
    "precipitation_log1p_standardized",
    "streamflow_log1p_runoff_standardized",
    "streamflow_available_fraction",
    "streamflow_native_observation_fraction",
    "streamflow_age_fraction",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
        json.dump(_json_safe(payload), stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def _atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: str | Path, base: Path) -> Path:
    return (base / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    data = config.get("data", {})
    training = config.get("training", {})

    def shared_setting(nested_key: str, flat_key: str, default: Any, cast: Any) -> Any:
        nested = cast(data.get(nested_key, config.get(flat_key, default)))
        flat = cast(config.get(flat_key, nested))
        if nested != flat:
            raise ValueError(
                f"Conflicting window settings: data.{nested_key}={nested} and {flat_key}={flat}. "
                "Preparation and training must use the same windows."
            )
        return nested

    settings = {
        "lookback": shared_setting("lookback_hours", "lookback_hours", 720, int),
        "recent": shared_setting("recent_hourly_hours", "recent_hours", 72, int),
        "lead": shared_setting("lead_hours", "forecast_hours", 48, int),
        "time_step_hours": shared_setting("time_step_hours", "time_step_hours", 1, int),
        "max_age": shared_setting("max_q_age_hours", "max_q_age_hours", 12, float),
        "batch_size": int(training.get("batch_size", 256)),
        "max_epochs": int(training.get("max_epochs", 30)),
        "patience": int(training.get("patience", 5)),
        "learning_rate": float(training.get("learning_rate", 0.001)),
        "weight_decay": float(training.get("weight_decay", 0.0)),
        "gradient_clip": float(training.get("gradient_clip", 1.0)),
        "seed": int(training.get("seed", 42)),
        "num_workers": int(training.get("num_workers", 0)),
        "min_delta": float(training.get("min_delta", 0.00001)),
    }
    if settings["recent"] < 1 or settings["lead"] < 1 or settings["max_age"] <= 0:
        raise ValueError("Recent history, forecast horizon, and maximum Q age must be positive.")
    older = settings["lookback"] - settings["recent"]
    if older < 24 or older % 24:
        raise ValueError("Older history (lookback minus recent hours) must contain whole 24-hour blocks.")
    step = settings["time_step_hours"]
    if step < 1 or 24 % step:
        raise ValueError("time_step_hours must be a positive integer divisor of 24.")
    if any(settings[key] % step for key in ("lookback", "recent", "lead")):
        raise ValueError("History and forecast hours must be multiples of time_step_hours.")
    settings.update({
        "lookback_steps": settings["lookback"] // step,
        "recent_steps": settings["recent"] // step,
        "lead_steps": settings["lead"] // step,
        "daily_steps": 24 // step,
    })
    if settings["batch_size"] < 1 or settings["max_epochs"] < 1 or settings["patience"] < 1:
        raise ValueError("Batch size, maximum epochs, and patience must be positive.")
    return settings


def _load_data(path: Path, time_step_hours: int = 1) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    required = {
        "time_ns", "precip_mm", "q_native", "q_input", "q_age_hours", "q_observed",
        "static_raw", "basin_area_km2",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Prepared data is missing keys: {sorted(missing)}")
    data["time_ns"] = data["time_ns"].astype("datetime64[ns]").astype(np.int64)
    n_hours = len(data["time_ns"])
    shape = data["precip_mm"].shape
    if len(shape) != 2 or shape[0] != n_hours or shape[1] != 3:
        raise ValueError("Expected regular time-series data with shape [time, 3 upstream stations].")
    for key in ("q_native", "q_input", "q_age_hours", "q_observed"):
        if data[key].shape != shape:
            raise ValueError(f"Shape mismatch for {key}: {data[key].shape} versus {shape}")
    if not np.all(np.diff(data["time_ns"]) == time_step_hours * HOUR_NS):
        raise ValueError(f"Prepared time axis must be continuous {time_step_hours}-hour Vietnam local time.")
    if "time_step_hours" in data and int(data["time_step_hours"].item()) != time_step_hours:
        raise ValueError("Configured and prepared-data time_step_hours do not match.")
    if not np.isfinite(data["precip_mm"]).all() or np.any(data["precip_mm"] < 0):
        raise ValueError("Basin precipitation must be finite and nonnegative throughout the archive.")
    if data["static_raw"].shape[0] != 3 or len(data["basin_area_km2"]) != 3:
        raise ValueError("Static attributes and basin areas must match the three stations.")
    if np.any(~np.isfinite(data["basin_area_km2"])) or np.any(data["basin_area_km2"] <= 0):
        raise ValueError("Basin areas must be finite positive square kilometres.")
    if np.any(np.isfinite(data["q_native"]) & (data["q_native"] < 0)):
        raise ValueError("Native streamflow cannot be negative.")
    return data


def _event_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("events"), list):
        return payload["events"]
    raise ValueError("test_events.json must contain a list of event records.")


def _event_bounds(record: dict[str, Any]) -> tuple[np.int64, np.int64]:
    start = record.get("start_local", record.get("event_start_local"))
    end = record.get("end_local", record.get("event_end_local_exclusive"))
    if start is None or end is None:
        raise ValueError(f"Event lacks local start/end times: {record}")
    return np.datetime64(str(start), "ns").astype(np.int64), np.datetime64(str(end), "ns").astype(np.int64)


def _validation_bounds(config: dict[str, Any]) -> tuple[np.int64, np.int64]:
    """Use preparation's flat dates and reject conflicting nested aliases."""
    validation = config.get("validation", {})
    year = int(validation.get("year", 2024))
    nested_start = validation.get("start_local", f"{year}-01-01 00:00:00")
    nested_end = validation.get("end_local", f"{year + 1}-01-01 00:00:00")
    start = config.get("validation_start", nested_start)
    end = config.get("validation_end", nested_end)
    bounds = (np.datetime64(str(start), "ns").astype(np.int64),
              np.datetime64(str(end), "ns").astype(np.int64))
    flat_present = "validation_start" in config or "validation_end" in config
    nested_present = any(key in validation for key in ("year", "start_local", "end_local"))
    if flat_present and nested_present:
        nested_bounds = (np.datetime64(str(nested_start), "ns").astype(np.int64),
                         np.datetime64(str(nested_end), "ns").astype(np.int64))
        if bounds != nested_bounds:
            raise ValueError(
                "Conflicting flat validation_start/validation_end and nested validation bounds. "
                "Set both to the same interval, or remove the nested validation aliases."
            )
    if bounds[0] >= bounds[1] or bounds[0] % HOUR_NS or bounds[1] % HOUR_NS:
        raise ValueError("Validation bounds must be an increasing interval of whole local hours.")
    return bounds


def _allowed_hours(
    data: dict[str, np.ndarray],
    events: list[dict[str, Any]],
    config: dict[str, Any],
    phase: str,
) -> np.ndarray:
    allowed = np.ones(len(data["time_ns"]), dtype=bool)
    step = int(config.get("time_step_hours", config.get("data", {}).get("time_step_hours", 1)))
    # Precipitation totals end at the sample timestamp. Exclude the first bin
    # after a held-out interval too when that bin contains held-out rainfall.
    interval_start = data["time_ns"] - step * HOUR_NS
    for event in events:
        start, end = _event_bounds(event)
        allowed &= ~((data["time_ns"] >= start) & (interval_start < end))
    if phase == "selection":
        lower, upper = _validation_bounds(config)
        allowed &= ~((data["time_ns"] >= lower) & (interval_start < upper))
    return allowed


def _rolling_sum(values: np.ndarray, steps: int = 24) -> np.ndarray:
    """Trailing sum, with the first steps-1 rows marked as missing."""
    cumulative = np.concatenate(
        (np.zeros((1,) + values.shape[1:], dtype=np.float64), np.cumsum(values, axis=0, dtype=np.float64))
    )
    result = np.full(values.shape, np.nan, dtype=np.float64)
    result[steps - 1:] = cumulative[steps:] - cumulative[:-steps]
    return result


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        raise ValueError("There are no eligible training values for normalization.")
    mean, std = float(finite.mean()), float(finite.std())
    return mean, max(std, 0.000001)


def fit_normalization(
    data: dict[str, np.ndarray], allowed: np.ndarray, phase: str, time_step_hours: int = 1
) -> dict[str, Any]:
    """Fit dynamic transforms only outside withheld test and validation hours."""
    area = data["basin_area_km2"].reshape(1, -1)
    native_runoff = np.maximum(data["q_native"], 0) * 3.6 / area
    native = np.isfinite(native_runoff) & data["q_observed"].astype(bool) & allowed[:, None]
    q_mean, q_std = _mean_std(np.log1p(native_runoff)[native])
    p_mean, p_std = _mean_std(np.log1p(data["precip_mm"])[allowed])
    daily_steps = 24 // time_step_hours
    daily_p = _rolling_sum(data["precip_mm"], daily_steps)
    daily_allowed = _rolling_sum(allowed.astype(np.float64)[:, None], daily_steps)[:, 0] == daily_steps
    dp_mean, dp_std = _mean_std(np.log1p(np.maximum(daily_p[daily_allowed], 0)))
    raw_static = data["static_raw"].astype(np.float64)
    with np.errstate(invalid="ignore"):
        static_median = np.nanmedian(raw_static, axis=0)
    static_median = np.nan_to_num(static_median, nan=0.0)
    static = np.where(np.isfinite(raw_static), raw_static, static_median)
    static_mean = static.mean(axis=0)
    static_std = static.std(axis=0)
    static_std = np.where(static_std > 0.000001, static_std, 1.0)
    indices = np.flatnonzero(allowed)
    return {
        "phase": phase,
        "time_step_hours": time_step_hours,
        "daily_block_steps": daily_steps,
        "q_mean": q_mean, "q_std": q_std,
        "hourly_p_mean": p_mean, "hourly_p_std": p_std,
        "daily_p_mean": dp_mean, "daily_p_std": dp_std,
        "static_median": static_median.tolist(),
        "static_mean": static_mean.tolist(), "static_std": static_std.tolist(),
        "dynamic_fit_steps": int(allowed.sum()),
        "dynamic_fit_hours": int(allowed.sum()) * time_step_hours,
        "native_q_fit_values": int(native.sum()),
        "first_allowed_local": str(np.datetime64(int(data["time_ns"][indices[0]]), "ns")),
        "last_allowed_local": str(np.datetime64(int(data["time_ns"][indices[-1]]), "ns")),
        "streamflow_transform": "log1p(3.6 * Q_m3_s / area_km2), then global standardization",
        "hourly_precipitation_transform": f"log1p({time_step_hours}-hour precipitation total mm), then global standardization",
        "daily_precipitation_transform": "log1p(trailing 24 h total mm), then global standardization",
        "static_fit_population": "The three training basins; all share model weights.",
        "features": FEATURE_NAMES,
    }


class FeatureStore:
    """Precomputed trailing features, independent of forecast targets."""

    def __init__(
        self, data: dict[str, np.ndarray], normalization: dict[str, Any], max_age: float = 12
    ) -> None:
        self.data = data
        self.normalization = normalization
        self.time_step_hours = int(normalization.get("time_step_hours", 1))
        daily_steps = 24 // self.time_step_hours
        q = data["q_input"].astype(np.float64)
        available = np.isfinite(q)
        runoff = np.maximum(q, 0) * 3.6 / data["basin_area_km2"][None, :]
        q_log = np.log1p(runoff)
        normalized_q = (q_log - normalization["q_mean"]) / normalization["q_std"]
        normalized_q = np.where(available, normalized_q, 0.0)
        observed = data["q_observed"].astype(np.float64)
        age = np.nan_to_num(data["q_age_hours"], nan=max_age, posinf=max_age)
        age = np.clip(age, 0, max_age) / max_age
        p = data["precip_mm"].astype(np.float64)
        self.hourly = np.stack(
            ((np.log1p(p) - normalization["hourly_p_mean"]) / normalization["hourly_p_std"],
             normalized_q, available, observed, age), axis=-1
        ).astype(np.float32)
        count = _rolling_sum(available.astype(np.float64), daily_steps)
        mean_q = _rolling_sum(np.where(available, runoff, 0.0), daily_steps) / np.maximum(count, 1)
        daily_q = (np.log1p(np.maximum(mean_q, 0)) - normalization["q_mean"]) / normalization["q_std"]
        daily_q = np.where(count > 0, daily_q, 0.0)
        daily_p = np.maximum(_rolling_sum(p, daily_steps), 0)
        self.daily = np.stack(
            ((np.log1p(daily_p) - normalization["daily_p_mean"]) / normalization["daily_p_std"],
             daily_q, count / daily_steps, _rolling_sum(observed, daily_steps) / daily_steps,
             _rolling_sum(age, daily_steps) / daily_steps), axis=-1
        ).astype(np.float32)
        raw_static = data["static_raw"].astype(np.float64)
        static = np.where(np.isfinite(raw_static), raw_static, normalization["static_median"])
        self.static = ((static - normalization["static_mean"]) / normalization["static_std"]).astype(np.float32)
        native_runoff = np.maximum(data["q_native"], 0) * 3.6 / data["basin_area_km2"][None, :]
        self.targets = ((np.log1p(native_runoff) - normalization["q_mean"]) / normalization["q_std"]).astype(np.float32)
        self.native = np.isfinite(data["q_native"]) & data["q_observed"].astype(bool)


class RegionalForecastDataset(Dataset):
    """History ends at origin; targets begin at origin+1 with native-only masks."""

    def __init__(self, features: FeatureStore, rows: np.ndarray, settings: dict[str, Any]):
        self.features = features
        self.rows = np.asarray(rows, dtype=np.int64).reshape(-1, 2)
        self.settings = settings
        step = settings.get("time_step_hours", 1)
        if features.time_step_hours != step:
            raise ValueError("Feature normalization and dataset have different time steps.")
        self.lookback_steps = settings.get("lookback_steps", settings["lookback"] // step)
        self.recent_steps = settings.get("recent_steps", settings["recent"] // step)
        self.lead_steps = settings.get("lead_steps", settings["lead"] // step)
        self.daily_steps = 24 // step
        if self.rows.size:
            if np.any(self.rows[:, 0] < 0) or np.any(self.rows[:, 0] >= 3):
                raise ValueError("Invalid station index in split rows.")
            if np.any(self.rows[:, 1] < self.lookback_steps - 1):
                raise ValueError("A split origin has insufficient 30-day input history.")
            if np.any(self.rows[:, 1] + self.lead_steps >= len(features.data["time_ns"])):
                raise ValueError("A split origin extends beyond the prepared target archive.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        station, origin = self.rows[index]
        recent = self.recent_steps
        lookback = self.lookback_steps
        lead = self.lead_steps
        # Trailing daily blocks are disjoint and end immediately before hourly history.
        daily_end = np.arange(origin - lookback + self.daily_steps, origin - recent + 1, self.daily_steps)
        daily = self.features.daily[daily_end, station]
        hourly = self.features.hourly[origin - recent + 1:origin + 1, station]
        y = self.features.targets[origin + 1:origin + lead + 1, station]
        mask = self.features.native[origin + 1:origin + lead + 1, station]
        if not np.isfinite(daily).all() or not np.isfinite(hourly).all():
            raise ValueError(f"Nonfinite historical features at station={station}, origin={origin}")
        if not np.isfinite(self.features.data["q_input"][origin, station]):
            raise ValueError("Forecast origin must have recent causally available streamflow.")
        return {
            "daily": torch.from_numpy(daily.copy()),
            "hourly": torch.from_numpy(hourly.copy()),
            "static": torch.from_numpy(self.features.static[station].copy()),
            "last_q": torch.tensor(hourly[-1, 1]),
            "y": torch.from_numpy(np.nan_to_num(y).copy()),
            "mask": torch.from_numpy(mask.copy()),
            "station": int(station), "origin": int(origin),
        }


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _rng_state() -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available() and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([entry.cpu() for entry in state["cuda"]])
    if "mps" in state and torch.backends.mps.is_available() and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(state["mps"].cpu())


def _device(requested: str | None) -> torch.device:
    name = requested or "auto"
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access an NVIDIA GPU.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(name)


def _loader(
    dataset: RegionalForecastDataset, settings: dict[str, Any], shuffle: bool, epoch: int = 0
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(settings["seed"] + epoch)
    return DataLoader(
        dataset, batch_size=settings["batch_size"], shuffle=shuffle,
        num_workers=settings["num_workers"], generator=generator,
        pin_memory=False, drop_last=False,
    )


def _balanced_small(rows: np.ndarray, per_station: int = 8) -> np.ndarray:
    groups = []
    for station in range(3):
        group = rows[rows[:, 0] == station]
        if len(group):
            selected = np.linspace(0, len(group) - 1, min(per_station, len(group))).astype(int)
            groups.append(group[selected])
    return np.concatenate(groups, axis=0) if groups else rows[:0]


def _validate_split_withholding(
    data: dict[str, np.ndarray], splits: dict[str, np.ndarray],
    events: list[dict[str, Any]], config: dict[str, Any], settings: dict[str, Any],
) -> dict[str, Any]:
    """Guard complete input/target dependencies, including carry-forward support.

    A forecast at origin t depends on [t-lookback+dt-ceil(max_Q_age/dt)*dt,
    t+lead], with both endpoints included. Half-open held-out intervals must
    never intersect that dependency for either training or final refitting.
    """
    for name in ("train", "validation", "refit"):
        if name not in splits or not len(splits[name]):
            raise ValueError(f"Prepared split {name!r} is missing or empty.")
    lower_validation, upper_validation = _validation_bounds(config)
    step = settings.get("time_step_hours", 1)
    lookback_steps = settings.get("lookback_steps", settings["lookback"] // step)
    lead_steps = settings.get("lead_steps", settings["lead"] // step)
    support = int(math.ceil(settings.get("max_age", 12) / step)) * step
    history_offset = (settings["lookback"] - step + support) * HOUR_NS
    forecast_offset = settings["lead"] * HOUR_NS
    for name, rows in splits.items():
        if rows.ndim != 2 or rows.shape[1] != 2:
            raise ValueError(f"Split {name} must contain [station_index, origin_index] rows.")
        if not len(rows):
            continue
        stations, origins = rows[:, 0], rows[:, 1]
        if np.any((stations < 0) | (stations >= 3)):
            raise ValueError(f"Split {name} contains an invalid station index.")
        if np.any(origins < lookback_steps - 1) or np.any(origins + lead_steps >= len(data["time_ns"])):
            raise ValueError(f"Split {name} does not have complete historical/forecast coverage.")
        if name not in ("train", "validation", "refit"):
            continue
        origin_time = data["time_ns"][origins]
        dependency_start = origin_time - history_offset
        dependency_end = origin_time + forecast_offset
        for event in events:
            start, end = _event_bounds(event)
            if np.any((dependency_start < end) & (dependency_end >= start)):
                raise ValueError(
                    f"{name} input/target dependency, including causal Q support, "
                    f"overlaps held-out event {event['event_id']}."
                )
        if name == "train" and np.any(
            (dependency_start < upper_validation) & (dependency_end >= lower_validation)
        ):
            raise ValueError("Training input/target dependencies overlap the validation interval.")
        if name == "validation" and np.any(
            (dependency_start < lower_validation) | (dependency_end >= upper_validation)
        ):
            raise ValueError("Validation input/target dependencies must lie entirely inside its interval.")
    test_keys = [key for key in splits if key.startswith("test_")]
    prefixes = {str(event.get("prefix", str(event["event_id"]).split("_")[0])) for event in events}
    for prefix in prefixes:
        if not any(key == f"test_{prefix}" or key.startswith(f"test_{prefix}_") for key in test_keys):
            raise ValueError(f"No test split found for held-out event {prefix}.")
    return {name: int(len(rows)) for name, rows in splits.items()}


def _station_ids(config: dict[str, Any], data: dict[str, np.ndarray]) -> list[str]:
    records = config.get("stations", data.get("station_ids", ["YenThuong", "SonDiem", "HoaDuyet"]))
    result = []
    for value in records:
        result.append(str(value.get("station_id", value.get("id"))) if isinstance(value, dict) else str(value))
    if len(result) != 3:
        raise ValueError("Exactly three station identifiers are required.")
    if "station_ids" in data and result != [str(value) for value in data["station_ids"]]:
        raise ValueError("Station ordering in config does not match data.npz station_ids.")
    return result
