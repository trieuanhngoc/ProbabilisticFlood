"""Export 100-member probabilistic forecasts without retraining the saved model.

Run from the package root with PYTHONPATH=src python -m RegionalLSTM.predict.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import train as base
from .probabilistic import train as probability
from .probabilistic import regularized_train as trainer
from .probabilistic import forecast

PACKAGE = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "probabilistic/config_paper.json"
DEFAULT_CHECKPOINT = PACKAGE / "Results/LSTM/model/final_model.pt"


def load_model(checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
    """Load the public inference checkpoint without loading arbitrary pickle objects."""
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    config, normal = state["config"], state["normalization"]
    settings = base._settings(config)
    model = trainer._make_model(config, len(normal["static_mean"]), settings, normal)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model, state


def run(config_path=DEFAULT_CONFIG, checkpoint=DEFAULT_CHECKPOINT, output=None,
        device="cpu", members=100, seed=314159, event="E009"):
    config_path = Path(config_path).resolve()
    config, settings, paths, data, splits, events, counts = probability._inputs(config_path)
    torch.set_num_threads(max(1, int(config.get("cpu_threads", 4))))
    selected_device = base._device(device)
    model, state = load_model(checkpoint, selected_device)
    if config["model"] != state["config"]["model"]:
        raise ValueError("Input configuration and frozen checkpoint architecture differ.")
    for key in ("time_step_hours", "lookback_hours", "recent_hours", "forecast_hours", "max_q_age_hours"):
        if config[key] != state["config"][key]:
            raise ValueError(f"Input configuration and checkpoint differ for {key}.")
    output = Path(output or PACKAGE / "Results/LSTM/new_runs/pretrained_evaluation").resolve()
    for protected in ("model", "training", "evaluation"):
        target = (PACKAGE / "Results/LSTM" / protected).resolve()
        if output == target or target in output.parents:
            raise ValueError("Choose a fresh output directory outside the published artifacts.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    columns = forecast.member_columns(members)
    if seed < 0:
        raise ValueError("Seed must be nonnegative.")
    requested = {str(e.get("prefix", e["event_id"].split("_")[0])) for e in events}
    if event != "all" and event not in requested:
        raise ValueError(f"Unknown event prefix {event}.")
    features = probability.ProbabilisticFeatureStore(data, state["normalization"], settings["max_age"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    stations = base._station_ids(config, data)
    frames = []
    # Keep the original event order and consume all draws. Starting a new RNG at
    # E009 would produce different members despite using the same numeric seed.
    for record in events:
        prefix = str(record.get("prefix", record["event_id"].split("_")[0]))
        keys = [key for key in splits if key == f"test_{prefix}" or key.startswith(f"test_{prefix}_")]
        if not keys:
            raise ValueError(f"Missing test split: {prefix}")
        rows = np.concatenate([splits[key] for key in keys])
        if len(np.unique(rows, axis=0)) != len(rows):
            raise ValueError("Duplicate test station/origin identities.")
        dataset = base.RegionalForecastDataset(features, rows, settings)
        frame = forecast.forecast_event(model, dataset, settings, selected_device, stations,
                                        record, state["normalization"], generator, members)
        if event == "all" or prefix == event:
            frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    pairs = forecast.native_pairs(table, columns)
    metrics = forecast.metric_table(pairs, columns, ["event", "station", "lead_hours"])
    output.mkdir(parents=True, exist_ok=False) if not output.exists() else None
    table.to_parquet(output / "test_forecasts.parquet", index=False, compression="zstd")
    metrics.to_csv(output / "metrics_by_event_station_lead.csv", index=False)
    base._atomic_json(output / "export_manifest.json", {
        "checkpoint_sha256": base._sha256(Path(checkpoint)), "members": members,
        "sampling_seed": seed, "device": str(selected_device), "event_filter": event,
        "event_rng_order": [record["event_id"] for record in events], "rows": len(table),
        "local_time_zone": "Asia/Ho_Chi_Minh (UTC+7)", "units": "m3 s-1",
        "input_sha256": {key: base._sha256(paths[key]) for key in ("data_file", "split_file", "test_events_file")},
        "member_coherence": "Joint across leads of one station and issue time; not a joint multi-station 10-day trajectory.",
        "precision_note": "Network inference uses float32; ensemble sampling and inversion use CPU float64. Hardware/library changes can alter final digits."
    })
    print(f"Saved {len(table)} forecasts with {members} members to {output}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--members", type=int, default=100)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--event", default="E009")
    parser.add_argument("--check-model", action="store_true", help="Load and inspect the frozen model; no input files needed.")
    args = parser.parse_args()
    if args.check_model:
        model, state = load_model(args.checkpoint, base._device(args.device))
        print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()),
                          "selected_epochs": state["selected_epoch_count"],
                          "forecast_leads_hours": list(range(3, 49, 3)),
                          "status": "checkpoint_loaded"}, indent=2))
    else:
        run(args.config, args.checkpoint, args.output, args.device, args.members, args.seed, args.event)


if __name__ == "__main__":
    main()
