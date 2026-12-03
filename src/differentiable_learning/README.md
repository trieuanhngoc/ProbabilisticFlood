# Differentiable parameter learning

This module provides cell parameter mapping, water-level mean squared error (MSE), JAX gradients and scaled L-BFGS-B search. It requires an external hydraulic solver. The interface was reconstructed from saved settings; exact reproduction of the saved hydraulic runs requires the original production drivers and solver.

## Parameters and loss

The nine parameters are three river-bed offsets followed by six Manning coefficients. Bed offsets range from −5 to +5 m and start at zero. Manning coefficients range from 0.015 to 0.09 and start at 0.055. River regions are 1–3; their land counterparts are 4–6.

The bed relation is `new_bed = baseline_bed + regional_offset`, applied only to river-core cells. Positive offsets raise the bed. The external solver must preserve the initial water-surface elevation and wet-cell velocities when applying the offsets.

Each event lasts 240 hours. The loss uses hourly Cho Trang water levels from hour 72 through 240, including both endpoints. MSE is measured in m². Missing observations are excluded, and the gradient must retain the effect of the first 72 hours on later states. The configured gauge-to-mesh datum correction is zero and remains provisional.

`calibration_config.json` sets the parameter bounds, loss window and ten-iteration search budget. The selected parameter set has the lowest evaluated MSE; ties use evaluation order.

## Connect a solver

The search accepts `value_and_gradient(theta)`, returning `(loss_m2, gradient)` with nine physical-parameter derivatives. Alternatively, pass a JAX-compatible `predict(theta, times_seconds)` function to `make_value_and_gradient` in `objective.py`. That predictor must simulate the whole event from time zero and return water levels at the requested times.

The external solver handles forcings, initial states, hydraulic time stepping, station extraction and hydraulic checkpoints. The included code does not implement those operations.

For command-line use, create an importable adapter with this interface:

```python
def build_objective(*, config, input_directory):
    # Load inputs and connect the external solver.
    # run_identity must cover the inputs, source, event and model settings.
    return value_and_gradient, run_identity
```

From the package root, install the dependencies, supply the inputs, and run:

```sh
python -m pip install -r requirements-calibration.txt
PYTHONPATH=src python -m differentiable_learning \
  --backend your_adapter:build_objective \
  --config src/differentiable_learning/calibration_config.json \
  --event E023 --input Input --output Results/NewCalibration_E023
```

`your_adapter` is the module you provide. Use `--event E033` and a separate output directory for that event.

Completed evaluations are saved to disk with parameters, gradients and loss values. Add `--resume` to reuse completed evaluations with unchanged inputs and settings. The external solver is responsible for restarting an interrupted hydraulic evaluation. Run each search in its own output directory.

## Check the interface

The analytic tests use CPU JAX and do not require the hydraulic solver:

```sh
PYTHONPATH=src python -m unittest discover \
  -s src/differentiable_learning/tests -v
```

They check the bed mapping, gradients, loss window, parameter recovery and saved-evaluation replay. Code uses the package's MIT license.
