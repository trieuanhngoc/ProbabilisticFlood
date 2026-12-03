# Probabilistic regional multi-frequency LSTM

This is the trained probabilistic model used in the manuscript. It predicts streamflow at Yen Thuong, Son Diem and Hoa Duyet every 3 hours, at 16 lead times from 3 to 48 hours. Its 30-day input history combines daily inputs for the older 27 days with 3-hour inputs for the recent 3 days. Precipitation, causal streamflow histories and 12 static catchment attributes enter a shared network.

The predictive distribution is Gaussian in standardized natural-log runoff, with low-rank plus diagonal covariance across lead times. Physical streamflow follows a joint lognormal distribution. The rank is 3 and the diagonal standard deviation floor is 0.35. Correlation shrinkage is zero. The likelihood uses only native positive streamflow observations. Missing observation targets are masked, not treated as zeros.

## Run commands

Run these from the package root after installing the root requirements. Python must be able to import `src`:

```bash
export PYTHONPATH="$PWD/src"
python -m RegionalLSTM.predict --check-model
python -m RegionalLSTM.probabilistic.regularized_train --device cuda --check-only
python -m RegionalLSTM.probabilistic.regularized_train --device cuda
python -m RegionalLSTM.predict --device cpu --members 100 --event E009
```

The first command needs only the included checkpoint. The other commands require the three prepared input files below. Use `--device cpu` when CUDA is unavailable. No SWE solver is needed for these commands.

Training completes 30 selection epochs, selects the duration by minimum 2024 validation likelihood, then trains a fresh network on the refit split for that duration. In the published run the selected duration was 12 epochs. Refit replays the selection learning-rate sequence. Rerunning the same training command resumes its saved epoch checkpoints. Fresh runs go to `Results/LSTM/new_runs/paper_replication`; the published model is never a training restart target. Edit `probabilistic/config_paper.json` to give another run a different output directory.

The internal training report uses 20 members, matching the saved training protocol. The separate prediction command exports 100 members from the same final distribution. It defaults to the included final model and writes to `Results/LSTM/new_runs/pretrained_evaluation`. To evaluate a fresh fit, pass its `final_model.pt` with `--checkpoint`. The included inference checkpoint has no training state; fresh training produces complete restart checkpoints.

The forecast command consumes random draws for all five original test intervals in their original order before retaining E009. This is required to reproduce its saved member ordering with seed 314159. Member IDs are coherent across the 16 leads of one station forecast at one issue time. They do not define a single joint trajectory across stations or across successive issue times.

## Required input files

`Input` is intentionally empty. Supply the following files under `Input/LSTM/`. The sharing notebook does not download or fabricate observations. The original input-file hashes are recorded in `Results/LSTM/provenance.json`.

`data_3h.npz` is a NumPy archive loaded with `allow_pickle=False`. Its time axis uses Vietnam local time (UTC+7), represented as integer nanoseconds without a timezone suffix, with regular 3-hour spacing and local hours 01, 04, 07, and so on. The station order is `CA-YenThuong`, `CA-SonDiem`, `CA-HoaDuyet`.

| Key | Shape | Meaning |
| --- | --- | --- |
| `time_ns` | `[time]` | Local timestamp as int64 nanoseconds |
| `precip_mm` | `[time,3]` | Basin mean precipitation accumulated over the 3 hours ending at the timestamp, mm |
| `q_native` | `[time,3]` | Native observed streamflow, m3/s; NaN when missing |
| `q_observed` | `[time,3]` | Boolean native-observation mask |
| `q_input` | `[time,3]` | Streamflow available causally at that time, m3/s |
| `q_age_hours` | `[time,3]` | Age of the latest available observation, hours |
| `static_raw` | `[3,12]` | Static catchment attributes in their original feature order and units |
| `basin_area_km2` | `[3]` | Positive catchment areas, km2 |
| `station_ids` | `[3]` | Unicode station identifiers in the stated order |
| `static_feature_names` | `[12]` | Unicode attribute names in the trained order |
| `time_step_hours`, `time_grid_offset_hours` | scalars | Integer 3 and 1 |

`splits_3h.npz` contains integer arrays with two columns `[station_index, issue_time_index]`. Required keys are `train`, `validation`, `refit`, `test_E001`, `test_E002`, `test_E009`, `test_E023` and `test_E033`. The code checks complete history and target support for every selection/refit sample against the withheld events. The original counts were 156,763 training, 8,007 validation and 166,324 refit samples. The extra 1,554 refit samples are admissible once the selection/validation boundary is removed.

`test_events_3h.json` is an ordered list of records with `event_id`, `prefix`, `start_local` and `end_local`, where the end is exclusive. Preserve the order E001, E002, E009, E023, E033 and their original test windows. These five exclusions are part of the training protocol, even though only E009 forecast results are retained for the final manuscript figures. Split creation must use causal histories and exclude overlap with every held-out event; the validator raises an error if prepared indices violate that rule.

The static-feature names, units and station areas are specified in `input_schema.json`. Do not substitute attributes or change their order when using the frozen model. Normalization constants for the final refit and the selection split are stored beside the checkpoint. The code computes fresh constants from eligible training records when training again.

## Published artifacts

`Results/LSTM/model/final_model.pt` preserves every final model tensor exactly. It can be loaded with `torch.load(..., weights_only=True)`. Local paths, optimizer state and random-state metadata were removed for sharing. The original and packaged checkpoint hashes are retained in `Results/LSTM/provenance.json`.

Results and plotting tables are documented in `Results/LSTM/README.md`. The clean code has a different source fingerprint from the original run; the historical fingerprint records provenance, not a hash of this edited package. Differences between PyTorch versions, devices or numerical libraries can affect regenerated values in the last digits.
