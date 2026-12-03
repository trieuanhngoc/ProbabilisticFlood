"""Forecast and score arbitrary-size ensembles from a frozen probabilistic model."""

from __future__ import annotations

import argparse

from datetime import datetime, timezone

import hashlib

import json

from pathlib import Path

import numpy as np

import pandas as pd

import torch

from .. import train as base

from . import evaluate

from . import regularized_train as trainer

from . import train as probability

IDENTITY = ["event", "station", "issue_datetime_local", "valid_datetime_local", "lead_hours"]


def member_columns(count=100):
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("At least two integer ensemble members are required.")
    return [f"member_{index:03d}_m3_s" for index in range(1, count + 1)]


def native_pairs(frame, columns):
    required = {
        *IDENTITY,
        "native_observation",
        "in_test_event",
        "observed_m3_s",
        "persistence_m3_s",
        *columns,
        *evaluate.DISTRIBUTION_COLUMNS,
    }
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Missing forecast fields: {sorted(required - set(frame.columns))}"
        )
    pairs = frame.loc[
        frame.native_observation.eq(True)
        & frame.in_test_event.eq(True)
        & np.isfinite(frame.observed_m3_s)
    ].copy()
    if pairs.empty or (pairs.observed_m3_s <= 0).any():
        raise ValueError("Native event scores need positive observed discharge.")
    if not np.isfinite(pairs[columns + ["persistence_m3_s"]].to_numpy(float)).all():
        raise ValueError("A scored forecast has nonfinite members or persistence.")
    if pairs.duplicated(IDENTITY).any():
        raise ValueError("Duplicate native forecast identities.")
    return pairs


def point_scores(predicted, observed, label):
    error = predicted - observed
    denominator = np.square(observed - observed.mean()).sum()
    kge = np.nan
    if (
        len(observed) > 1
        and observed.std() > 0
        and predicted.std() > 0
        and observed.mean() != 0
    ):
        kge = 1 - np.sqrt(
            (np.corrcoef(observed, predicted)[0, 1] - 1) ** 2
            + (predicted.std() / observed.std() - 1) ** 2
            + (predicted.mean() / observed.mean() - 1) ** 2
        )
    return {
        f"rmse_{label}_m3_s": float(np.sqrt(np.square(error).mean())),
        f"mae_{label}_m3_s": float(np.abs(error).mean()),
        f"bias_{label}_m3_s": float(error.mean()),
        f"nse_{label}": float(1 - np.square(error).sum() / denominator)
        if denominator > 0
        else np.nan,
        f"kge_2009_{label}": float(kge),
        f"signed_peak_error_{label}_percent": float(
            100 * (predicted.max() - observed.max()) / observed.max()
        ),
    }


def metric_table(pairs, columns, keys):
    records = []
    m = len(columns)
    for identity, group in pairs.groupby(keys, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        draws = group[columns].to_numpy(float)
        observed = group.observed_m3_s.to_numpy(float)
        persistence = group.persistence_m3_s.to_numpy(float)
        absolute = np.abs(draws - observed[:, None]).mean(axis=1)
        # The sorted expression equals half the ordered pairwise difference sum.
        coefficients = 2 * np.arange(1, m + 1) - m - 1
        half_pairwise = (np.sort(draws, axis=1) * coefficients).sum(axis=1)
        empirical = float((absolute - half_pairwise / m**2).mean())
        fair = float((absolute - half_pairwise / (m * (m - 1))).mean())
        persistence_crps = float(np.abs(persistence - observed).mean())
        lower, upper = np.quantile(draws, [0.05, 0.95], axis=1, method="linear")
        exact_lower = group.distribution_p05_m3_s.to_numpy(float)
        exact_upper = group.distribution_p95_m3_s.to_numpy(float)
        record = {
            **dict(zip(keys, identity)),
            "n": len(group),
            "ensemble_members": m,
            "crps_empirical_m3_s": empirical,
            "crps_fair_m3_s": fair,
            "persistence_crps_m3_s": persistence_crps,
            "crpss_vs_persistence": 1 - empirical / persistence_crps
            if persistence_crps
            else np.nan,
            "fair_crpss_vs_persistence": 1 - fair / persistence_crps
            if persistence_crps
            else np.nan,
            "coverage_90": float(((observed >= lower) & (observed <= upper)).mean()),
            "width_90_m3_s": float((upper - lower).mean()),
            "coverage_90_analytic": float(
                ((observed >= exact_lower) & (observed <= exact_upper)).mean()
            ),
            "width_90_analytic_m3_s": float((exact_upper - exact_lower).mean()),
        }
        for label, prediction in (
            ("mean", draws.mean(axis=1)),
            ("median", np.median(draws, axis=1)),
            ("persistence", persistence),
        ):
            record.update(point_scores(prediction, observed, label))
        records.append(record)
    return pd.DataFrame(records)


def forecast_event(
    model, dataset, settings, device, station_ids, event, normal, generator, members
):
    data = dataset.features.data
    lower = pd.Timestamp(event.get("start_local", event.get("event_start_local"))).value
    upper = pd.Timestamp(
        event.get("end_local", event.get("event_end_local_exclusive"))
    ).value
    leads, step = settings["lead_steps"], settings["time_step_hours"]
    columns = member_columns(members)
    pieces = []
    model.eval()
    with torch.no_grad():
        for batch in base._loader(dataset, settings, False):
            parameters = model(
                *(
                    batch[key].to(device)
                    for key in ("daily", "hourly", "static", "last_q")
                )
            )
            parameters = {
                key: parameters[key].detach().to(device="cpu", dtype=torch.float64)
                for key in ("loc", "diagonal", "factor")
            }
            expected = (len(batch["station"]), leads)
            if (
                parameters["loc"].shape != expected
                or parameters["diagonal"].shape != expected
                or parameters["factor"].shape[:2] != expected
            ):
                raise ValueError(
                    "Distribution dimensions do not match requested leads."
                )
            if (
                any(not torch.isfinite(value).all() for value in parameters.values())
                or not (parameters["diagonal"] > 0).all()
            ):
                raise ValueError(
                    "Distribution parameters are not finite with positive noise std."
                )
            standardized = model.sample(parameters, members, generator)
            if standardized.shape != (expected[0], members, leads):
                raise ValueError("Joint draws must have [batch, member, lead] shape.")
            stations, origins = batch["station"].numpy(), batch["origin"].numpy()
            areas = data["basin_area_km2"][stations]
            physical = evaluate.inverse_log_runoff(standardized.numpy(), normal, areas)
            analytic = evaluate.lognormal_marginals(parameters, normal, areas)
            values = physical.transpose(0, 2, 1).reshape(-1, members)
            indices = origins[:, None] + np.arange(1, leads + 1)[None, :]
            valid = data["time_ns"][indices]
            native = data["q_observed"][indices, stations[:, None]].astype(bool)
            observed = data["q_native"][indices, stations[:, None]].astype(float)
            metadata = pd.DataFrame(
                {
                    "station": np.repeat(np.asarray(station_ids)[stations], leads),
                    "event": str(event["event_id"]),
                    "issue_datetime_local": np.repeat(
                        data["time_ns"][origins], leads
                    ).astype("datetime64[ns]"),
                    "valid_datetime_local": valid.reshape(-1).astype("datetime64[ns]"),
                    "lead_hours": np.tile(np.arange(1, leads + 1) * step, len(origins)),
                    "observed_m3_s": np.where(native, observed, np.nan).reshape(-1),
                    "persistence_m3_s": np.repeat(
                        data["q_input"][origins, stations], leads
                    ),
                    "native_observation": native.reshape(-1),
                    "in_test_event": ((valid >= lower) & (valid < upper)).reshape(-1),
                }
            )
            frame = pd.concat([metadata, pd.DataFrame(values, columns=columns)], axis=1)
            for column, value in analytic.items():
                frame[column] = value.reshape(-1)
            frame["ensemble_mean_m3_s"] = values.mean(axis=1)
            frame["ensemble_median_m3_s"] = np.median(values, axis=1)
            frame["p05_m3_s"], frame["p95_m3_s"] = np.quantile(
                values, [0.05, 0.95], axis=1, method="linear"
            )
            frame["prediction_m3_s"] = frame.ensemble_mean_m3_s
            pieces.append(frame)
    if not pieces:
        raise ValueError(f"No test origins for {event['event_id']}.")
    return pd.concat(pieces, ignore_index=True)
