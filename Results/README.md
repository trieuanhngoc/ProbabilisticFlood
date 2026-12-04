# Results

| Folder | Contents |
|---|---|
| LSTM | Trained model, normalization, training histories, E009 forecasts and scores. |
| Calibration/E023 | Differentiable fit for 30 October 2020. |
| Calibration/E033 | Differentiable fit for 30 September 2025. |
| SCEUA/E023 | Five-shuffle benchmark and best simulation. |
| Simulation/E009 | All 100 hourly inundation simulations. |
| FigureData | Tables, arrays and map layers used by the figure notebooks. |

## Calibration files

- `best_region_parameters.csv`: three bed offsets in metres and six Manning
  coefficients in s m^(-1/3).
- `best_station_predictions.csv`: observed and simulated water levels at Cho
  Trang, residuals, interpolation flags and loss flags. Levels are in metres.
- `calibration_summary.json`: fitted values, water-level MSE in m², search budget
  and stopping status.
- `evaluation_history.csv` or `calibration_history.csv`: evaluated parameter
  sets and losses. Evaluations include rejected trial points.
- `calibrated_mesh/`: cell geometry, baseline and fitted elevations, regional
  parameters and initial state.
- `BestSimulation/`: hourly depths, hourly station levels and maximum depths.

The differentiable fits used ten L-BFGS-B iterations, with 18 evaluations for
E023 and 12 for E033. SCE-UA used five shuffles and 339 evaluations. Historical
base configurations retain their initial five-iteration budget; the summaries
record the completed runs. These configurations describe saved runs and require
external inputs and a solver for execution.

## Depth arrays

Each `hourly_depth.npz` contains `h` (241 times × 34,955 cells, metres),
`time_seconds` (0–864000 at hourly intervals), `cell_id` and `datetime_local`
(UTC+7). Load with `numpy.load(path, allow_pickle=False)`.

Join arrays to the cell table by `cell_id`. Planar coordinates use EPSG:32648
in metres; cell areas are in m². Water level is bed elevation plus water depth.
Manning region IDs 1–3 represent river regions, and 4–6 their land counterparts.
Bed offsets apply to river-core cells: `fitted bed = baseline bed + offset`.

Assessments use hours 72–240 after spin-up. E009 represents upstream discharge
uncertainty with fixed E023 hydraulic parameters. Depth files are analysis
outputs, not restart checkpoints, because momentum and solver state are absent.
