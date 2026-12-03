"""Train the paper model with validation-based duration selection and a fresh final refit.

python -m RegionalLSTM.probabilistic.regularized_train --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .. import train as base
from . import train as original
from .regularized_model import RegularizedRegionalMultiFrequencyLSTM

ROOT = Path(__file__).resolve().parent


def _make_model(config, static_size, settings, normalization):
    m = config["model"]
    return RegularizedRegionalMultiFrequencyLSTM(
        static_size=static_size, q_mean=float(normalization["q_mean"]),
        q_std=float(normalization["q_std"]), hidden_size=int(m["hidden_size"]),
        static_embedding_size=int(m["static_embedding_size"]),
        forecast_steps=settings["lead_steps"], num_layers=int(m["num_layers"]),
        dropout=float(m["dropout"]), covariance_rank=int(m["covariance_rank"]),
        correlation_shrinkage=float(m["correlation_shrinkage"]),
        min_diagonal_std=float(m["min_diagonal_std"]),
        max_diagonal_std=float(m["max_diagonal_std"]),
        factor_limit=float(m["factor_limit"]),
        initial_diagonal_std=float(m["initial_diagonal_std"]),
    )


def _phase(phase, config, settings, features, rows, validation_rows,
           output, fingerprint, device, epochs, learning_rate_replay=None):
    directory = output / phase
    directory.mkdir(parents=True, exist_ok=True)
    base._seed(settings["seed"])
    model = _make_model(config, features.static.shape[1], settings,
                        features.normalization).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    sc = config["training"]["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=sc["factor"], patience=sc["patience"],
        threshold=sc["threshold"], threshold_mode="abs", min_lr=sc["min_lr"])
    history, best_loss, best_epoch, first = [], math.inf, 0, 1
    latest = directory / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state["fingerprint"] != fingerprint or state["phase"] != phase:
            raise ValueError("Checkpoint/config/source mismatch. Use a new output directory.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_loss, best_epoch = state["history"], state["best_loss"], state["best_epoch"]
        first = int(state["epoch"]) + 1
        # Recover best/history if a stop happened after the latest commit.
        if int(state["epoch"]) == best_epoch:
            base._atomic_checkpoint(directory / "best.pt", state)
        base._restore_rng(state["rng_state"])
        print(f"Resuming {phase} at epoch {first}.", flush=True)
    dataset = base.RegionalForecastDataset(features, rows, settings)
    validation = (base.RegionalForecastDataset(features, validation_rows, settings)
                  if validation_rows is not None else None)
    if phase == "refit" and (learning_rate_replay is None or len(learning_rate_replay) < epochs):
        raise ValueError("Refit requires the selected learning-rate trajectory.")
    for epoch in range(first, epochs + 1):
        started = time.monotonic()
        if phase == "refit":
            for group in optimizer.param_groups:
                group["lr"] = float(learning_rate_replay[epoch - 1])
        rate = float(optimizer.param_groups[0]["lr"])
        base._atomic_json(output / "run_state.json", {
            "phase": phase, "completed": False, "current_epoch": epoch,
            "last_completed_epoch": epoch - 1,
            "resume": "Rerun identical command. Latest checkpoint saves model, AdamW, scheduler and RNG."})
        online = original._epoch(model, dataset, settings, device, epoch, optimizer)
        # Same weights, dropout disabled and same criterion on BOTH full splits.
        train_eval = original._epoch(model, dataset, settings, device, epoch)
        val = (original._epoch(model, validation, settings, device, epoch)
               if validation is not None else None)
        metric = val if val is not None else train_eval
        improved = metric < best_loss
        if improved:
            best_loss, best_epoch = float(metric), epoch
        if validation is not None:
            scheduler.step(val)
        history.append({
            "phase": phase, "epoch": epoch,
            "training_nll_standardized_log_runoff": train_eval,
            "online_training_nll_standardized_log_runoff": online,
            "validation_nll_standardized_log_runoff": val,
            "training_loss_mode": "post_epoch_eval_full_training_split",
            "learning_rate": rate,
            "next_learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.monotonic() - started})
        state = {
            "phase": phase, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "rng_state": base._rng_state(), "normalization": features.normalization,
            "fingerprint": fingerprint, "config": config, "history": history,
            "best_loss": best_loss, "best_epoch": best_epoch,
            "stale_epochs": epoch - best_epoch,
            "learning_rate_replay": learning_rate_replay,
        }
        base._atomic_checkpoint(latest, state)
        if improved:
            base._atomic_checkpoint(directory / "best.pt", state)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{phase} epoch {epoch}: eval train={train_eval:.6f}; "
              f"validation={val}; online={online:.6f}; lr={rate:.2g}; "
              f"seconds={history[-1]['seconds']:.1f}", flush=True)
    if not latest.exists() or not best_epoch:
        raise RuntimeError("No completed epoch.")
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    return {"latest": latest, "history": history, "best_epoch": best_epoch,
            "best_loss": best_loss, "completed_epochs": len(history)}


def run(config_path=ROOT / "config_paper.json", device=None, check_only=False,
        evaluate_only=False):
    config_path = Path(config_path).resolve()
    config, settings, paths, data, splits, events, counts = original._inputs(config_path)
    package = Path(__file__).resolve().parents[3]
    output_path = paths["output_dir"].resolve()
    for name in ("model", "training", "evaluation"):
        protected = (package / "Results/LSTM" / name).resolve()
        if output_path == protected or protected in output_path.parents:
            raise ValueError("Training output must be separate from the published artifacts.")
    torch.set_num_threads(max(1, int(config.get("cpu_threads", 4))))
    selected_device = base._device(device or config.get("device", "auto"))
    base._seed(settings["seed"])
    normal = base.fit_normalization(data, base._allowed_hours(data, events, config, "selection"),
                                    "selection", settings["time_step_hours"])
    features = original.ProbabilisticFeatureStore(data, normal, settings["max_age"])
    model = _make_model(config, features.static.shape[1], settings, normal)
    print(f"Device={selected_device}; parameters={sum(p.numel() for p in model.parameters())}; "
          f"split rows={counts}", flush=True)
    if check_only:
        sample = base.RegionalForecastDataset(features, base._balanced_small(splits["train"], 1), settings)[0]
        with torch.no_grad():
            model.eval()
            parameters = model(*(sample[key].unsqueeze(0) for key in ("daily", "hourly", "static", "last_q")))
            loss = original.masked_gaussian_nll(parameters, sample["y"].unsqueeze(0), sample["mask"].unsqueeze(0))
            draws = model.sample(parameters, 20, torch.Generator().manual_seed(config["evaluation_seed"]))
        if not torch.isfinite(loss) or not torch.isfinite(draws).all():
            raise FloatingPointError("Nonfinite model/data check.")
        print(json.dumps({"status": "checks_passed", "splits": counts,
                          "loss": float(loss), "draw_shape": list(draws.shape)}, indent=2))
        return
    del model, features
    sources = [ROOT / name for name in ("regularized_train.py", "regularized_model.py",
                                        "model.py", "train.py", "evaluate.py")]
    sources += [ROOT.parent / "model.py", ROOT.parent / "train.py"]
    record = {"config": config, "device": str(selected_device),
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "input_sha256": {key: base._sha256(paths[key]) for key in ("data_file", "split_file", "test_events_file")},
              "source_sha256": {str(p.relative_to(ROOT.parent)): base._sha256(p) for p in sources}}
    fingerprint = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    output = paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    fp_path = output / "input_fingerprint.json"
    if fp_path.exists() and json.loads(fp_path.read_text()).get("fingerprint") != fingerprint:
        raise ValueError("Existing run has different config/data/code. Choose a new output directory.")
    base._atomic_json(fp_path, {"fingerprint": fingerprint, **record})
    base._atomic_json(output / "config_used.json", config)
    final_path = output / "final_model.pt"
    if evaluate_only and not final_path.exists():
        raise FileNotFoundError(final_path)
    if not final_path.exists():
        base._atomic_json(output / "selection_normalization.json", normal)
        features = original.ProbabilisticFeatureStore(data, normal, settings["max_age"])
        selection = _phase("selection", config, settings, features, splits["train"],
                           splits["validation"], output, fingerprint, selected_device,
                           settings["max_epochs"])
        epochs = int(selection["best_epoch"])
        replay = [row["learning_rate"] for row in selection["history"][:epochs]]
        base._atomic_json(output / "selection_summary.json", {
            "best_validation_epoch": epochs,
            "best_validation_nll_standardized_log_runoff": selection["best_loss"],
            "completed_selection_epochs": selection["completed_epochs"],
            "selection_source": "2024 validation likelihood only. No test tuning.",
            "refit_learning_rates": replay})
        del features
        normal = base.fit_normalization(data, base._allowed_hours(data, events, config, "refit"),
                                        "refit", settings["time_step_hours"])
        base._atomic_json(output / "refit_normalization.json", normal)
        features = original.ProbabilisticFeatureStore(data, normal, settings["max_age"])
        refit = _phase("refit", config, settings, features, splits["refit"], None,
                       output, fingerprint, selected_device, epochs, replay)
        state = torch.load(refit["latest"], map_location="cpu", weights_only=False)
        state.update(final_refit_complete=True, selected_epoch_count=epochs)
        base._atomic_checkpoint(final_path, state)
        del features
    state = torch.load(final_path, map_location=selected_device, weights_only=False)
    if state["fingerprint"] != fingerprint or not state.get("final_refit_complete"):
        raise ValueError("Final model fingerprint/refit mismatch.")
    features = original.ProbabilisticFeatureStore(data, state["normalization"], settings["max_age"])
    model = _make_model(config, features.static.shape[1], settings, state["normalization"]).to(selected_device)
    model.load_state_dict(state["model"])
    from .evaluate import evaluate_model
    summary = evaluate_model(model, data, features, splits, events, settings,
                             config, selected_device, output, state["normalization"])
    summary.update(output_dir=str(output), device=str(selected_device),
                   selected_epoch_count=state["selected_epoch_count"], fingerprint=fingerprint,
                   status="training_and_test_evaluation_complete")
    base._atomic_json(output / "evaluation_summary.json", summary)
    base._atomic_json(output / "run_state.json", {**summary, "phase": "complete", "completed": True})
    print(json.dumps(base._json_safe(summary), indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_paper.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    run(args.config, args.device, args.check_only, args.evaluate)


if __name__ == "__main__":
    main()
