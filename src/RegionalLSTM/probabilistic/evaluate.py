"""Evaluate finite predictive ensembles against held-out native streamflow.

The training-run evaluation uses twenty samples from one predictive distribution.
The separate prediction CLI exports the paper’s 100-member forecasts. Scores count
each forecast identity once, with missing native labels excluded. Ensemble
members are transformed to physical discharge before summaries or scoring.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from ..train import (
        RegionalForecastDataset,
        _atomic_json,
        _event_bounds,
        _loader,
        _station_ids,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train import (
        RegionalForecastDataset,
        _atomic_json,
        _event_bounds,
        _loader,
        _station_ids,
    )


MEMBERS = 20
MEMBER_COLUMNS = [f"member_{member:02d}_m3_s" for member in range(1, MEMBERS + 1)]
DISTRIBUTION_COLUMNS = [
    "distribution_mean_m3_s",
    "distribution_median_m3_s",
    "distribution_p05_m3_s",
    "distribution_p95_m3_s",
]
STATION_NAMES = {
    "CA-YenThuong": "Yen Thuong",
    "CA-SonDiem": "Son Diem",
    "CA-HoaDuyet": "Hoa Duyet",
}


def inverse_log_runoff(
    standardized: np.ndarray, normalization: dict[str, Any], area_km2: np.ndarray
) -> np.ndarray:
    """Invert standardized natural-log runoff with no clipping or log1p offset.

    A one-dimensional area vector corresponds to the first (batch) axis.
    Runoff is in mm/h and discharge is in m3/s, regardless of grid frequency.
    """
    values = np.asarray(standardized, dtype=np.float64)
    areas = np.asarray(area_km2, dtype=np.float64)
    scale = float(normalization["q_std"])
    location = float(normalization["q_mean"])
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(location):
        raise ValueError(
            "Log-runoff normalization must have finite mean and positive std."
        )
    if (
        not np.isfinite(values).all()
        or not np.isfinite(areas).all()
        or np.any(areas <= 0)
    ):
        raise ValueError("Predictive draws and positive basin areas must be finite.")
    if areas.ndim == 1 and values.ndim > 1:
        if len(areas) != values.shape[0]:
            raise ValueError("Basin areas must match the prediction batch axis.")
        areas = areas.reshape((len(areas),) + (1,) * (values.ndim - 1))
    with np.errstate(over="ignore", invalid="ignore"):
        discharge = np.exp(values * scale + location) * areas / 3.6
    if not np.isfinite(discharge).all() or np.any(discharge <= 0):
        raise FloatingPointError(
            "Nonpositive or nonfinite physical ensemble discharge; samples were not clipped."
        )
    return discharge


def lognormal_marginals(
    parameters: dict[str, torch.Tensor],
    normalization: dict[str, Any],
    area_km2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate exact physical marginal moments and central 90% interval.

    The standardized Gaussian covariance is F*F.T + diag(diagonal**2).
    Its marginal variance is invariant to the particular twenty random draws.
    """
    location, diagonal, factor = (
        parameters[key].detach().cpu().numpy().astype(np.float64)
        for key in ("loc", "diagonal", "factor")
    )
    if (
        location.ndim != 2
        or diagonal.shape != location.shape
        or factor.ndim != 3
        or factor.shape[:2] != location.shape
    ):
        raise ValueError(
            "Marginal parameters must have matching batch and lead dimensions."
        )
    variance = diagonal**2 + np.sum(factor**2, axis=-1)
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("Gaussian marginal variances must be finite and positive.")
    marginal_std = np.sqrt(variance)
    quantile = 1.6448536269514722
    return {
        "distribution_mean_m3_s": inverse_log_runoff(
            location + 0.5 * float(normalization["q_std"]) * variance,
            normalization,
            area_km2,
        ),
        "distribution_median_m3_s": inverse_log_runoff(
            location, normalization, area_km2
        ),
        "distribution_p05_m3_s": inverse_log_runoff(
            location - quantile * marginal_std,
            normalization,
            area_km2,
        ),
        "distribution_p95_m3_s": inverse_log_runoff(
            location + quantile * marginal_std,
            normalization,
            area_km2,
        ),
    }


def ensemble_crps(
    members: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return empirical and fair CRPS for an ensemble along the final axis.

    Empirical CRPS scores the finite empirical distribution. Fair CRPS uses
    M*(M-1) for the pairwise term, removing its finite-sample bias when members
    are exchangeable independent draws. Neither estimator treats twenty draws
    as twenty observed outcomes.
    """
    forecasts = np.asarray(members, dtype=np.float64)
    truth = np.asarray(observed, dtype=np.float64)
    if forecasts.ndim != 2 or forecasts.shape[0] != truth.size or truth.ndim != 1:
        raise ValueError(
            "CRPS expects members [sample, member] and observations [sample]."
        )
    count = forecasts.shape[1]
    if count < 2:
        raise ValueError("At least two ensemble members are needed for fair CRPS.")
    if not np.isfinite(forecasts).all() or not np.isfinite(truth).all():
        raise ValueError("CRPS requires finite matched observations and all members.")
    ordered = np.sort(forecasts, axis=1)
    weights = 2 * np.arange(1, count + 1, dtype=np.float64) - count - 1
    half_pair_sum = np.sum(ordered * weights, axis=1)
    absolute = np.mean(np.abs(forecasts - truth[:, None]), axis=1)
    return (
        absolute - half_pair_sum / (count * count),
        absolute - half_pair_sum / (count * (count - 1)),
    )


def randomized_ranks(
    members: np.ndarray, observed: np.ndarray, seed: int
) -> np.ndarray:
    """Place the observation among M members, randomizing exact ties reproducibly."""
    forecasts = np.asarray(members, dtype=np.float64)
    truth = np.asarray(observed, dtype=np.float64)
    if forecasts.ndim != 2 or truth.shape != (len(forecasts),):
        raise ValueError("Rank inputs must have shape [sample, member] and [sample].")
    lower = np.sum(forecasts < truth[:, None], axis=1)
    equal = np.sum(forecasts == truth[:, None], axis=1)
    rng = np.random.default_rng(seed)
    return lower + rng.integers(0, equal + 1)


def _point_scores(
    predicted: np.ndarray, observed: np.ndarray, suffix: str
) -> dict[str, float]:
    residual = predicted - observed
    variance = np.sum((observed - observed.mean()) ** 2)
    result = {
        f"rmse_{suffix}_m3_s": float(np.sqrt(np.mean(residual**2))),
        f"mae_{suffix}_m3_s": float(np.mean(np.abs(residual))),
        f"bias_{suffix}_m3_s": float(residual.mean()),
        f"nse_{suffix}": float(1 - np.sum(residual**2) / variance)
        if variance > 0
        else np.nan,
    }
    if (
        len(observed) > 1
        and observed.std() > 0
        and predicted.std() > 0
        and observed.mean() != 0
    ):
        correlation = np.corrcoef(observed, predicted)[0, 1]
        alpha, beta = (
            predicted.std() / observed.std(),
            predicted.mean() / observed.mean(),
        )
        result[f"kge_2009_{suffix}"] = float(
            1 - np.sqrt((correlation - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        )
    else:
        result[f"kge_2009_{suffix}"] = np.nan
    return result


def ensemble_scores(
    members: np.ndarray, observed: np.ndarray, persistence: np.ndarray
) -> dict[str, Any]:
    """Score one common population of finite native forecast identities."""
    forecasts = np.asarray(members, dtype=np.float64)
    truth = np.asarray(observed, dtype=np.float64)
    baseline = np.asarray(persistence, dtype=np.float64)
    if (
        forecasts.ndim != 2
        or truth.shape != (len(forecasts),)
        or baseline.shape != truth.shape
    ):
        raise ValueError(
            "Scores need matching ensemble, observed and persistence rows."
        )
    if not len(truth):
        return {"n": 0}
    if (
        not np.isfinite(forecasts).all()
        or not np.isfinite(truth).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError(
            "All members, observations and persistence must share finite rows."
        )
    empirical, fair = ensemble_crps(forecasts, truth)
    lower, upper = np.quantile(forecasts, [0.05, 0.95], axis=1)
    persistence_crps = float(np.mean(np.abs(baseline - truth)))
    empirical_mean, fair_mean = float(empirical.mean()), float(fair.mean())
    return {
        "n": int(len(truth)),
        "ensemble_members": int(forecasts.shape[1]),
        "crps_empirical_m3_s": empirical_mean,
        "crps_fair_m3_s": fair_mean,
        "persistence_crps_m3_s": persistence_crps,
        "crpss_vs_persistence": 1 - empirical_mean / persistence_crps
        if persistence_crps > 0
        else np.nan,
        "fair_crpss_vs_persistence": 1 - fair_mean / persistence_crps
        if persistence_crps > 0
        else np.nan,
        "coverage_90": float(np.mean((truth >= lower) & (truth <= upper))),
        "width_90_m3_s": float(np.mean(upper - lower)),
        **_point_scores(forecasts.mean(axis=1), truth, "mean"),
        **_point_scores(np.median(forecasts, axis=1), truth, "median"),
        **_point_scores(baseline, truth, "persistence"),
    }


def native_test_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Select native labels at valid times inside their event, never padding."""
    required = {
        "native_observation",
        "in_test_event",
        "observed_m3_s",
        "persistence_m3_s",
        *MEMBER_COLUMNS,
        *DISTRIBUTION_COLUMNS,
    }
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Forecast file lacks required fields: {sorted(required - set(frame.columns))}"
        )
    selected = frame.loc[
        frame.native_observation.eq(True)
        & frame.in_test_event.eq(True)
        & np.isfinite(frame.observed_m3_s)
    ].copy()
    if np.any(selected.observed_m3_s <= 0):
        raise ValueError(
            "Natural-log runoff evaluation requires positive native streamflow."
        )
    if (
        not np.isfinite(selected[MEMBER_COLUMNS].to_numpy(float)).all()
        or not np.isfinite(selected.persistence_m3_s).all()
    ):
        raise ValueError(
            "A selected native forecast has missing members or persistence."
        )
    bounds = selected[DISTRIBUTION_COLUMNS].to_numpy(float)
    if (
        not np.isfinite(bounds).all()
        or np.any(bounds <= 0)
        or np.any(selected.distribution_p05_m3_s > selected.distribution_p95_m3_s)
    ):
        raise ValueError(
            "Saved analytic lognormal marginals must be finite, positive and ordered."
        )
    if selected.duplicated(
        ["event", "station", "issue_datetime_local", "lead_hours"]
    ).any():
        raise ValueError("Duplicate native ensemble forecast identities.")
    return selected


def _forecast_event(
    model: Any,
    dataset: RegionalForecastDataset,
    settings: dict[str, Any],
    device: torch.device,
    station_ids: list[str],
    event: dict[str, Any],
    normalization: dict[str, Any],
    generator: torch.Generator,
) -> pd.DataFrame:
    data = dataset.features.data
    lower, upper = _event_bounds(event)
    leads = int(settings["lead_steps"])
    step = int(settings["time_step_hours"])
    frames = []
    model.eval()
    with torch.no_grad():
        for batch in _loader(dataset, settings, False):
            parameters = model(
                *(
                    batch[key].to(device)
                    for key in ("daily", "hourly", "static", "last_q")
                )
            )
            if not isinstance(parameters, dict) or not {
                "loc",
                "diagonal",
                "factor",
            }.issubset(parameters):
                raise ValueError(
                    "Probabilistic model must return loc, diagonal and factor tensors."
                )
            cpu_parameters = {
                key: parameters[key].detach().to(device="cpu", dtype=torch.float64)
                for key in ("loc", "diagonal", "factor")
            }
            expected = (len(batch["station"]), leads)
            if (
                cpu_parameters["loc"].shape != expected
                or cpu_parameters["diagonal"].shape != expected
                or cpu_parameters["factor"].shape[:2] != expected
            ):
                raise ValueError(
                    "Predictive distribution dimensions do not match batch and leads."
                )
            if (
                cpu_parameters["factor"].ndim != 3
                or any(
                    not bool(torch.isfinite(value).all())
                    for value in cpu_parameters.values()
                )
                or not bool((cpu_parameters["diagonal"] > 0).all())
            ):
                raise ValueError(
                    "Predictive covariance parameters must be finite with positive diagonal std."
                )
            samples = model.sample(cpu_parameters, members=MEMBERS, generator=generator)
            if samples.shape != (expected[0], MEMBERS, leads):
                raise ValueError(
                    "Sampling must return [batch, 20 members, forecast lead]."
                )
            stations = batch["station"].numpy()
            origins = batch["origin"].numpy()
            physical = inverse_log_runoff(
                samples.detach().cpu().numpy(),
                normalization,
                data["basin_area_km2"][stations],
            )
            distribution = lognormal_marginals(
                cpu_parameters, normalization, data["basin_area_km2"][stations]
            )
            members = physical.transpose(0, 2, 1).reshape(-1, MEMBERS)
            indices = origins[:, None] + np.arange(1, leads + 1)[None, :]
            valid_ns = data["time_ns"][indices]
            native = data["q_observed"][indices, stations[:, None]].astype(bool)
            observed = data["q_native"][indices, stations[:, None]].astype(float)
            observed = np.where(native, observed, np.nan)
            persistence = data["q_input"][origins, stations]
            frame = pd.DataFrame(
                {
                    "station": np.repeat(np.asarray(station_ids)[stations], leads),
                    "event": str(event["event_id"]),
                    "issue_datetime_local": np.repeat(
                        data["time_ns"][origins], leads
                    ).astype("datetime64[ns]"),
                    "valid_datetime_local": valid_ns.reshape(-1).astype(
                        "datetime64[ns]"
                    ),
                    "lead_hours": np.tile(np.arange(1, leads + 1) * step, len(origins)),
                    "observed_m3_s": observed.reshape(-1),
                    "persistence_m3_s": np.repeat(persistence, leads),
                    "native_observation": native.reshape(-1),
                    "in_test_event": ((valid_ns >= lower) & (valid_ns < upper)).reshape(
                        -1
                    ),
                }
            )
            frame[MEMBER_COLUMNS] = members
            for column, values in distribution.items():
                frame[column] = values.reshape(-1)
            frame["ensemble_mean_m3_s"] = members.mean(axis=1)
            frame["ensemble_median_m3_s"] = np.median(members, axis=1)
            frame["p05_m3_s"], frame["p95_m3_s"] = np.quantile(
                members, [0.05, 0.95], axis=1
            )
            frame["prediction_m3_s"] = frame.ensemble_mean_m3_s
            frames.append(frame)
    if not frames:
        raise ValueError(f"No eligible test origins for {event['event_id']}.")
    return pd.concat(frames, ignore_index=True)


def _metric_tables(
    pairs: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    station_rows, event_rows, ranks = [], [], []
    for keys in (["station", "lead_hours"], ["event", "station", "lead_hours"]):
        rows = station_rows if len(keys) == 2 else event_rows
        for identity, group in pairs.groupby(keys, sort=True):
            values = group[MEMBER_COLUMNS].to_numpy(float)
            truth = group.observed_m3_s.to_numpy(float)
            scores = ensemble_scores(
                values, truth, group.persistence_m3_s.to_numpy(float)
            )
            scores["coverage_90_sample"] = scores.pop("coverage_90")
            scores["width_90_sample_m3_s"] = scores.pop("width_90_m3_s")
            lower = group.distribution_p05_m3_s.to_numpy(float)
            upper = group.distribution_p95_m3_s.to_numpy(float)
            scores["coverage_90"] = float(np.mean((truth >= lower) & (truth <= upper)))
            scores["width_90_m3_s"] = float(np.mean(upper - lower))
            rows.append(
                {
                    **dict(zip(keys, identity)),
                    **scores,
                }
            )
            if len(keys) == 2:
                histogram = np.bincount(
                    randomized_ranks(values, truth, seed + len(ranks)),
                    minlength=MEMBERS + 1,
                )
                ranks.extend(
                    {
                        "station": identity[0],
                        "lead_hours": identity[1],
                        "rank": rank,
                        "count": int(count),
                        "n": len(group),
                    }
                    for rank, count in enumerate(histogram)
                )
    return pd.DataFrame(station_rows), pd.DataFrame(event_rows), pd.DataFrame(ranks)


def _issued_origin_times(
    forecasts: pd.DataFrame, event: dict[str, Any], station_ids: list[str]
) -> dict[str, pd.Timestamp]:
    """Choose by calendar distance to day 6, independently of forecast performance."""
    start, _ = _event_bounds(event)
    target = int(start) + 5 * 24 * 3600 * 1_000_000_000
    available = {}
    for station in station_ids:
        values = (
            forecasts.loc[
                forecasts.event.eq(event["event_id"]) & forecasts.station.eq(station),
                "issue_datetime_local",
            ]
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        if not len(values):
            raise ValueError(f"No issued forecast is available for {station}.")
        available[station] = set(int(value) for value in values)
    common = set.intersection(*available.values())
    if common:
        origin = min(common, key=lambda value: (abs(value - target), value))
        return {station: pd.Timestamp(origin, unit="ns") for station in station_ids}
    return {
        station: pd.Timestamp(
            min(values, key=lambda value: (abs(value - target), value)), unit="ns"
        )
        for station, values in available.items()
    }


def _plots(
    forecasts: pd.DataFrame,
    metrics: pd.DataFrame,
    ranks: pd.DataFrame,
    events: list[dict[str, Any]],
    station_ids: list[str],
    output: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = []
    available = set(forecasts.lead_hours.unique())
    leads = [lead for lead in (3, 24, 48) if lead in available] or sorted(available)[:3]
    for event in events:
        figure, axes = plt.subplots(
            len(station_ids),
            len(leads),
            figsize=(4 * len(leads), 2.9 * len(station_ids)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for row, station in enumerate(station_ids):
            for column, lead in enumerate(leads):
                ax = axes[row, column]
                data = forecasts.loc[
                    (forecasts.event == event["event_id"])
                    & (forecasts.station == station)
                    & forecasts.lead_hours.eq(lead)
                    & forecasts.in_test_event
                ].sort_values("valid_datetime_local")
                if data.empty:
                    continue
                ax.fill_between(
                    data.valid_datetime_local,
                    data.distribution_p05_m3_s,
                    data.distribution_p95_m3_s,
                    color="#BD633F",
                    alpha=0.20,
                    label="90% predictive interval",
                )
                ax.plot(
                    data.valid_datetime_local,
                    data.ensemble_mean_m3_s,
                    color="#BD633F",
                    linewidth=1.2,
                    label="Ensemble mean",
                )
                native = data.loc[data.native_observation]
                ax.scatter(
                    native.valid_datetime_local,
                    native.observed_m3_s,
                    color="#3C3935",
                    s=8,
                    zorder=3,
                    label="Native observation",
                )
                ax.set_title(
                    f"{STATION_NAMES.get(station, station)}, {lead} h lead", fontsize=10
                )
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
                ax.grid(alpha=0.18)
                if column == 0:
                    ax.set_ylabel("Streamflow (m³/s)")
        axes[0, -1].legend(fontsize=7)
        prefix = ""
        figure.suptitle(
            f"{prefix}{event['event_id']}: twenty predictive members, Vietnam UTC+7"
        )
        figure.autofmt_xdate(rotation=20)
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        path = figures / f"{event['event_id']}_ensemble_fan_hydrographs.png"
        figure.savefig(path, dpi=180, facecolor="white")
        paths.append(str(path))
        plt.close(figure)
        origins = _issued_origin_times(forecasts, event, station_ids)
        figure, axes = plt.subplots(
            1, len(station_ids), figsize=(4.4 * len(station_ids), 3.8), squeeze=False
        )
        for ax, station in zip(axes[0], station_ids, strict=True):
            issue = origins[station]
            trajectory = forecasts.loc[
                forecasts.event.eq(event["event_id"])
                & forecasts.station.eq(station)
                & forecasts.issue_datetime_local.eq(issue)
            ].sort_values("lead_hours")
            for member, column in enumerate(MEMBER_COLUMNS):
                ax.plot(
                    trajectory.lead_hours,
                    trajectory[column],
                    color="#BD633F",
                    linewidth=0.6,
                    alpha=0.32,
                    label="20 sampled trajectories" if member == 0 else None,
                )
            ax.plot(
                trajectory.lead_hours,
                trajectory.ensemble_mean_m3_s,
                color="#823C25",
                linewidth=1.7,
                label="Ensemble mean",
            )
            native = trajectory.loc[
                trajectory.native_observation & trajectory.in_test_event
            ]
            ax.scatter(
                native.lead_hours,
                native.observed_m3_s,
                color="#3C3935",
                s=16,
                zorder=4,
                label="Native held-out observation",
            )
            ax.set_title(
                f"{STATION_NAMES.get(station, station)}\nIssue: {issue:%d %b %Y %H:%M} UTC+7",
                fontsize=9,
            )
            ax.set(
                xlabel="Forecast lead (hours)",
                ylabel="Streamflow (m³/s)",
                xlim=(
                    int(trajectory.lead_hours.min()),
                    int(trajectory.lead_hours.max()),
                ),
            )
            ax.set_xticks(
                [
                    lead
                    for lead in (3, 12, 24, 36, 48)
                    if lead <= trajectory.lead_hours.max()
                ]
            )
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.18)
        axes[0, -1].legend(fontsize=7)
        figure.suptitle(
            f"{prefix}{event['event_id']}: single-issue 20-member trajectories"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.91))
        path = figures / f"{event['event_id']}_issued_ensemble_trajectories.png"
        figure.savefig(path, dpi=180, facecolor="white")
        paths.append(str(path))
        plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    for station, data in metrics.groupby("station", sort=True):
        label = STATION_NAMES.get(station, station)
        for ax, field, title in zip(
            axes.flat,
            [
                "crps_empirical_m3_s",
                "coverage_90",
                "width_90_m3_s",
                "crpss_vs_persistence",
            ],
            [
                "Empirical CRPS (m³/s)",
                "90% predictive interval coverage",
                "90% predictive interval width (m³/s)",
                "CRPS skill versus persistence",
            ],
        ):
            ax.plot(data.lead_hours, data[field], marker="o", markersize=3, label=label)
            ax.set(xlabel="Lead (hours)", ylabel=title)
            ax.grid(alpha=0.2)
    axes[0, 1].axhline(0.9, color="gray", linestyle=":")
    axes[1, 1].axhline(0, color="gray", linestyle=":")
    axes[0, 0].legend(fontsize=8)
    figure.tight_layout()
    path = figures / "probabilistic_skill_by_lead.png"
    figure.savefig(path, dpi=180, facecolor="white")
    paths.append(str(path))
    plt.close(figure)
    figure, axes = plt.subplots(
        len(station_ids),
        len(leads),
        figsize=(4 * len(leads), 2.5 * len(station_ids)),
        squeeze=False,
    )
    for row, station in enumerate(station_ids):
        for column, lead in enumerate(leads):
            ax = axes[row, column]
            data = ranks.loc[(ranks.station == station) & ranks.lead_hours.eq(lead)]
            if not data.empty:
                ax.bar(
                    data["rank"], data["count"] / data["n"], color="#BD633F", width=0.85
                )
            ax.axhline(1 / (MEMBERS + 1), color="#3C3935", linestyle=":")
            ax.set(
                title=f"{STATION_NAMES.get(station, station)}, {lead} h",
                xlabel="Observation rank among 20 members",
                ylabel="Relative frequency",
                xlim=(-1, MEMBERS + 1),
            )
    figure.tight_layout()
    path = figures / "ensemble_rank_histograms.png"
    figure.savefig(path, dpi=180, facecolor="white")
    paths.append(str(path))
    plt.close(figure)
    return paths


def evaluate_model(
    model: Any,
    data: dict[str, np.ndarray],
    features: Any,
    splits: dict[str, np.ndarray],
    events: list[dict[str, Any]],
    settings: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    output: str | Path,
    normalization: dict[str, Any],
) -> dict[str, Any]:
    """Write reproducible twenty-member test forecasts and native-only scores."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    members = config.get(
        "ensemble_members",
        config.get("probabilistic", {}).get("ensemble_members", MEMBERS),
    )
    if members != MEMBERS:
        raise ValueError("This experiment requires exactly twenty predictive members.")
    seed = int(config.get("evaluation_seed", settings["seed"] + 100000))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    station_ids = _station_ids(config, data)
    frames = []
    for event in events:
        prefix = str(event.get("prefix", str(event["event_id"]).split("_", 1)[0]))
        keys = [
            key
            for key in splits
            if key == f"test_{prefix}" or key.startswith(f"test_{prefix}_")
        ]
        if not keys:
            raise ValueError(
                f"Missing held-out forecast split for {event['event_id']}."
            )
        rows = np.concatenate([splits[key] for key in keys], axis=0)
        if len(np.unique(rows, axis=0)) != len(rows):
            raise ValueError("Duplicate station/origin rows in an event's test split.")
        dataset = RegionalForecastDataset(features, rows, settings)
        frames.append(
            _forecast_event(
                model,
                dataset,
                settings,
                device,
                station_ids,
                event,
                normalization,
                generator,
            )
        )
    if not frames:
        raise ValueError("No held-out events were provided.")
    forecasts = pd.concat(frames, ignore_index=True)
    if forecasts.duplicated(
        ["event", "station", "issue_datetime_local", "lead_hours"]
    ).any():
        raise ValueError("Duplicate ensemble forecast identities.")
    delta = (
        forecasts.valid_datetime_local - forecasts.issue_datetime_local
    ).dt.total_seconds()
    if not np.array_equal(delta.to_numpy(), forecasts.lead_hours.to_numpy() * 3600):
        raise ValueError(
            "Forecast valid times do not match the stated issue times and leads."
        )
    pairs = native_test_pairs(forecasts)
    if pairs.empty:
        raise ValueError("No native observations remain inside held-out test events.")
    metrics, event_metrics, ranks = _metric_tables(pairs, seed + 1)
    forecast_path = output / "test_forecasts.csv.gz"
    forecasts.to_csv(forecast_path, index=False)
    products = [str(forecast_path)]
    try:
        path = output / "test_forecasts.parquet"
        forecasts.to_parquet(path, index=False)
        products.append(str(path))
    except ImportError:
        pass
    for filename, table in [
        ("metrics_by_station_lead.csv", metrics),
        ("metrics_by_event_station_lead.csv", event_metrics),
        ("rank_histogram_counts.csv", ranks),
    ]:
        path = output / filename
        table.to_csv(path, index=False)
        products.append(str(path))
    figure_paths = (
        _plots(forecasts, metrics, ranks, events, station_ids, output)
        if config.get("evaluation", {}).get("make_plots", True)
        else []
    )
    summary = {
        "status": "probabilistic_test_evaluation_complete",
        "ensemble_members": MEMBERS,
        "ensemble_kind": "twenty predictive draws, not twenty observed outcomes",
        "evaluation_seed": seed,
        "rank_seed": seed + 1,
        "sampling_device": "cpu",
        "test_events": [event["event_id"] for event in events],
        "forecast_rows": len(forecasts),
        "native_scoring_pairs": len(pairs),
        "forecast_lead_hours": sorted(
            int(value) for value in forecasts.lead_hours.unique()
        ),
        "time_step_hours": int(settings["time_step_hours"]),
        "timezone": "Asia/Ho_Chi_Minh (UTC+7), local naive timestamps",
        "evaluation_rule": "Native finite Q only; forecast valid time lies inside the held-out event; every selected row has all twenty finite members and matched causal persistence.",
        "target_inverse": "Q_m3_s = exp(w*q_std+q_mean)*area_km2/3.6; no clipping",
        "point_prediction": "Mean and median are computed after transforming all twenty draws to physical discharge.",
        "crps_empirical": "mean|x-y| - sum_ij|x_i-x_j|/(2*M^2); score of the finite empirical distribution",
        "crps_fair": "mean|x-y| - sum_i_ne_j|x_i-x_j|/(2*M*(M-1)); finite-ensemble correction for exchangeable independent draws",
        "persistence_reference": "Twenty identical copies of issue-time causal Q have CRPS equal to absolute error; CRPSS uses exactly the same native pairs.",
        "interval": "Primary coverage_90 and width_90_m3_s use the exact marginal lognormal 5th and 95th percentiles from loc, diagonal and factor. The fan band is this central 90% predictive interval.",
        "sample_interval": "p05_m3_s and p95_m3_s are linearly interpolated sample percentiles from twenty physical draws; coverage_90_sample and width_90_sample_m3_s score this finite-sample interval separately.",
        "interval_reporting_note": "Twenty sample order statistics do not yield an exact nominal 90% interval even for a correct predictive distribution. Analytic marginal intervals avoid this finite-ensemble quantile noise; empirical and fair CRPS still use all twenty draws.",
        "rank_histogram": "Observation ranks 0 through 20; exact ties randomized with the recorded evaluation seed.",
        "issued_trajectory_selection": "Choose the common station issue time nearest event start plus five days, breaking ties earlier; if no common issue exists, choose the nearest available issue for each station. Selection uses timestamps only, not observed or forecast performance.",
        "forecast_assumption": "History-only precipitation and causal Q; no observed future rainfall is supplied.",
        "uncertainty_limits": "Twenty draws provide finite-sample uncertainty summaries; pooled rolling forecasts and leads are dependent. Rank reliability does not establish independent multi-station trajectory calibration.",
        "products": products,
        "figures": figure_paths,
    }
    _atomic_json(output / "evaluation_summary.json", summary)
    return summary
