# Probabilistic Inundation Depth Forecasting

Probabilistic streamflow forecasting, hydraulic calibration and ensemble
inundation results for the Song Lam basin, Vietnam.

| Folder | Contents |
|---|---|
| Input | Empty. Add the required data here for new training or simulations. |
| Figures | Eleven figures, including two appendix figures. |
| Notebook | LSTM training and figure notebooks. |
| Results | Trained model, forecast scores, calibration results, meshes and 100 hourly inundation simulations. |
| src | Probabilistic LSTM and differentiable parameter-learning code. |

## Getting started

Use Python 3.12 or 3.13. Run these commands from this folder:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab Notebook
```

Notebook `01` covers LSTM training and prediction. Notebooks `02`–`12` display
or generate the figures from the included results. See the
[figure list](Figures/README.md) for the notebook assigned to each figure.
Set `PACKAGE_FIGURE_OUTPUT` to another directory to save new plots separately.

## Model and results

The PyTorch LSTM predicts streamflow at Yen Thuong, Son Diem and Hoa Duyet at
3-hour intervals, with leads from 3 to 48 hours. The trained model is in
`Results/LSTM/model/`. New training requires the prepared inputs described in
[the LSTM guide](src/RegionalLSTM/README.md).

| Event | Peak date | Results |
|---|---|---|
| E009 | 18 October 2010 | 100-member ensemble inundation simulation |
| E023 | 30 October 2020 | Differentiable calibration and SCE-UA comparison |
| E033 | 30 September 2025 | Differentiable calibration |

Each hydraulic simulation covers ten days, with hourly output for 34,955 cells.
The first three days are spin-up. Times use Vietnam local time (UTC+7).
All E009 members use the E023 fitted parameters with different upstream forecasts.
See [Results/README.md](Results/README.md) for file descriptions and units.

The calibration interface uses JAX and scaled L-BFGS-B for six Manning
coefficients and three additive river-bed offsets. Install
`requirements-calibration.txt` for this interface. The SWE solver and raw inputs
are not included. The interface is reconstructed; exact hydraulic reruns also
require the original production drivers. See the
[calibration guide](src/differentiable_learning/README.md).

## Licenses

Code uses MIT. Authors' figures and results use CC BY 4.0. Geographic layers
retain their source terms, including MGHydro's CC BY-NC-SA 4.0 and OpenStreetMap's
ODbL. Credits and license links are in [LICENSING.md](LICENSING.md).
