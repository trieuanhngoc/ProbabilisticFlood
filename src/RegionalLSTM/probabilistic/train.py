"""Probabilistic feature transforms, likelihood epochs and prepared-data validation."""

from __future__ import annotations

import argparse

import hashlib

import json

import math

from pathlib import Path

import sys

import time

from typing import Any

import numpy as np

import pandas as pd

import torch

from .. import train as base

from .model import ProbabilisticRegionalMultiFrequencyLSTM, masked_gaussian_nll

ROOT = Path(__file__).resolve().parent


class ProbabilisticFeatureStore(base.FeatureStore):
    """Keep causal prepared inputs but use standardized ln(runoff) targets.

    Input Q retains its original log1p transform. The output distribution uses
    ln(runoff), not log1p, so its physical samples are positive without clipping.
    The scale constants are still fit using eligible training hours only.
    """

    def __init__(
        self,
        data: dict[str, np.ndarray],
        normalization: dict[str, Any],
        max_age: float = 12,
    ):
        super().__init__(data, normalization, max_age)
        native_q = data["q_native"].astype(np.float64)
        if np.any(self.native & (native_q <= 0)):
            raise ValueError(
                "The joint lognormal likelihood requires positive native Q. Zero Q needs a different likelihood."
            )
        available = np.isfinite(data["q_input"])
        if np.any(available & (data["q_input"] <= 0)):
            raise ValueError(
                "Causally available input Q must be positive for the persistence location."
            )
        runoff = native_q * 3.6 / data["basin_area_km2"][None, :]
        safe_runoff = np.where(self.native, runoff, 1.0)
        self.targets = (
            (np.log(safe_runoff) - normalization["q_mean"]) / normalization["q_std"]
        ).astype(np.float32)
        self.targets = np.where(self.native, self.targets, np.nan)


def _epoch(model, dataset, settings, device, epoch, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.enable_grad() if training else torch.no_grad():
        for batch in base._loader(dataset, settings, training, epoch):
            if training:
                optimizer.zero_grad(set_to_none=True)
            parameters = model(
                *(
                    batch[key].to(device)
                    for key in ("daily", "hourly", "static", "last_q")
                )
            )
            target, mask = batch["y"].to(device), batch["mask"].to(device)
            n = int(mask.sum().item())
            loss = masked_gaussian_nll(parameters, target, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Nonfinite probabilistic loss. Last completed checkpoint is preserved."
                )
            if training and n:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["gradient_clip"]
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError(
                        "Nonfinite gradients. Last completed checkpoint is preserved."
                    )
                optimizer.step()
            total += float(loss.detach()) * n
            count += n
    if not count:
        raise ValueError("Split contains no native positive targets.")
    return total / count


def _inputs(config_path):
    config = json.loads(config_path.read_text())
    config.setdefault("ensemble_members", 20)
    config.setdefault("evaluation_seed", 314159)
    settings = base._settings(config)
    members = config.get("ensemble_members", 20)
    if isinstance(members, bool) or not isinstance(members, int) or members != 20:
        raise ValueError(
            "The internal training evaluation uses 20 members. Use RegionalLSTM.predict for the separate 100-member export."
        )
    if (
        isinstance(config["evaluation_seed"], bool)
        or not isinstance(config["evaluation_seed"], int)
        or config["evaluation_seed"] < 0
    ):
        raise ValueError("evaluation_seed must be a nonnegative integer.")
    paths = {
        key: base._resolve(config[key], config_path.parent)
        for key in ("data_file", "split_file", "test_events_file", "output_dir")
    }
    data = base._load_data(paths["data_file"], settings["time_step_hours"])
    with np.load(paths["split_file"], allow_pickle=False) as archive:
        splits = {key: archive[key].astype(np.int64) for key in archive.files}
    events = base._event_records(paths["test_events_file"])
    expected = {"E001", "E002", "E009", "E023", "E033"}
    actual = {
        str(event.get("prefix", str(event["event_id"]).split("_")[0]))
        for event in events
    }
    if actual != expected or set(config.get("test_event_prefixes", [])) != expected:
        raise ValueError("All five original held-out test events must remain excluded.")
    counts = base._validate_split_withholding(data, splits, events, config, settings)
    base._station_ids(config, data)
    return config, settings, paths, data, splits, events, counts
