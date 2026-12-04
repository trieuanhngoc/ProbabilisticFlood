"""Scaled L-BFGS-B orchestration with an on-disk evaluation journal.

This is a portable sharing interface, reconstructed from saved configurations
and the archived E033 driver. The original cluster helper is not present in
the source collection. It is not a byte-identical copy of that helper.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
import time
import numpy as np
from scipy.optimize import minimize
from .parameters import DEFAULT_SPACE, PARAMETER_NAMES


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def select_best(history):
    """Use the lowest evaluated loss; resolve equal losses by evaluation order."""
    return min(history, key=lambda row: (row["loss_m2"], row["evaluation"]))


def calibrate(value_and_gradient, output_directory, *, space=DEFAULT_SPACE,
              maxiter=10, maxls=20, ftol=1e-9, gtol=1e-5,
              run_identity, resume=False):
    """Fit nine parameters using loss and gradients in physical parameter units.

    ``value_and_gradient(theta)`` returns ``(scalar_MSE, gradient_shape_9)``.
    The callback may be the JAX helper in objective.py or an external engine
    that performs its own reverse pass and disk checkpoints.

    Every completed evaluation is written before the next call. Resume replays
    the deterministic search from its initial point, reusing journaled values
    only when the requested parameters match exactly. This does not resume an
    interrupted hydraulic forward or reverse pass. That belongs to the solver.
    ``run_identity`` must identify the solver, input hashes, settings and runtime.
    """
    if not run_identity or not isinstance(run_identity, str):
        raise ValueError("Provide a stable identity for the solver, inputs, and settings.")
    if maxiter < 1 or maxls < 1 or ftol < 0 or gtol < 0:
        raise ValueError("Invalid iteration limits or convergence tolerances.")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    spec = {"interface": "portable_dpl_v1", "run_identity": run_identity,
            "initial": list(space.initial), "lower": list(space.lower), "upper": list(space.upper),
            "maxiter": maxiter, "maxls": maxls, "ftol": ftol, "gtol": gtol}
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    checkpoint = output / "search_checkpoint.json"
    if checkpoint.exists():
        if not resume:
            raise FileExistsError("Output already contains a run; use resume=True or a new directory.")
        journal = json.loads(checkpoint.read_text())
        if journal.get("fingerprint") != fingerprint or journal.get("spec") != spec:
            raise ValueError("Inputs, solver, or search settings changed; use a new directory.")
        history = journal["history"]
    else:
        if any(output.iterdir()):
            raise FileExistsError("Use an empty output directory for a fresh calibration.")
        history = []
    for i, row in enumerate(history, start=1):
        if (row["evaluation"] != i or np.asarray(row["parameter_values"]).shape != (9,)
                or np.asarray(row["gradient"]).shape != (9,)
                or not np.isfinite([row["loss_m2"], *row["gradient"], *row["parameter_values"]]).all()):
            raise ValueError("The saved evaluation journal is invalid.")
    cursor = 0
    iterations = []

    def persist():
        _atomic_json(checkpoint, {"fingerprint": fingerprint, "spec": spec,
                                 "history": history, "iterations": iterations})

    persist()

    def scaled_objective(scaled):
        nonlocal cursor
        parameters = space.to_physical(scaled)
        if cursor < len(history):
            row = history[cursor]
            if not np.array_equal(parameters, np.asarray(row["parameter_values"])):
                raise ValueError("Search replay diverged from the saved journal; use a new directory.")
            loss, gradient = row["loss_m2"], np.asarray(row["gradient"])
        else:
            started = time.perf_counter()
            loss, gradient = value_and_gradient(parameters)
            loss, gradient = float(loss), np.asarray(gradient, dtype=float)
            if gradient.shape != (9,) or not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError("The evaluator returned a nonfinite loss or invalid gradient.")
            row = {"evaluation": cursor + 1, "loss_m2": loss,
                   "parameter_values": parameters.tolist(), "gradient": gradient.tolist(),
                   "elapsed_seconds": time.perf_counter() - started}
            history.append(row)
            persist()
        cursor += 1
        # Chain rule: physical = lower + scaled * (upper - lower).
        return loss, gradient * space.width

    def accepted_iteration(scaled):
        parameters = space.to_physical(scaled)
        matches = [r for r in history[:cursor]
                   if np.array_equal(parameters, np.asarray(r["parameter_values"]))]
        if not matches:
            raise RuntimeError("Accepted parameters do not match a recorded evaluation.")
        row = matches[-1]
        iterations.append({"iteration": len(iterations) + 1,
                           "evaluation": row["evaluation"], "loss_m2": row["loss_m2"],
                           "parameter_values": row["parameter_values"]})
        persist()

    result = minimize(scaled_objective, space.to_scaled(space.initial), method="L-BFGS-B",
                      jac=True, bounds=[(0.0, 1.0)] * 9, callback=accepted_iteration,
                      options={"maxiter": maxiter, "maxls": maxls, "ftol": ftol, "gtol": gtol})
    if cursor != len(history):
        raise ValueError("The replay ended before all saved evaluations were consumed.")
    best = select_best(history)
    summary = {"interface": spec["interface"], "fingerprint": fingerprint,
               "iterations_requested": maxiter, "iterations_completed": int(result.nit),
               "objective_evaluations": len(history), "best_evaluation": best["evaluation"],
               "best_loss_m2": best["loss_m2"], "best_parameter_values": best["parameter_values"],
               "initial_loss_m2": history[0]["loss_m2"], "optimizer_success": bool(result.success),
               "optimizer_message": str(result.message)}
    _atomic_json(output / "calibration_summary.json", summary)
    _atomic_json(output / "iteration_history.json", iterations)
    with (output / "best_region_parameters.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter_name", "region_id", "parameter_value"])
        for index, value in enumerate(best["parameter_values"]):
            writer.writerow(["River bed offset (m)" if index < 3 else "Manning n",
                             index + 1 if index < 3 else index - 2, value])
    with (output / "evaluation_history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["evaluation", "loss_m2", *PARAMETER_NAMES])
        writer.writerows([r["evaluation"], r["loss_m2"], *r["parameter_values"]] for r in history)
    return summary
