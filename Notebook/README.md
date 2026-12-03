# Notebooks

Open these notebooks from the package root or this folder after installing `requirements.txt`.

- `01` loads the trained LSTM and provides commands for full training and 100-member forecasts. New training and forecasts require the prepared input files described in `src/RegionalLSTM/README.md`.
- `02` displays the workflow image in `Figures`.
- `03`–`12` recreate the numerical figures from `Results/FigureData`.
- `_lib` contains the plotting functions and data readers used by the figure notebooks.

Figure notebooks save to `Figures` by default. To save previews elsewhere, set an output directory before starting Jupyter:

```sh
export PACKAGE_FIGURE_OUTPUT=/path/to/previews
jupyter lab Notebook
```

The notebooks contain no cached outputs. Times use Vietnam local time (UTC+7). Arial is used when available; a substitute font may change spacing.
