"""Read the frozen, plot-ready results without pickle or external paths."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from shapely.geometry import shape

def load(root, name):
    folder = Path(root) / "Results" / "FigureData" / name
    def decode(value):
        if isinstance(value, list):
            return [decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        kind = value.get("type")
        if kind == "dataframe":
            return pd.read_parquet(folder / value["file"])
        if kind == "array":
            with np.load(folder / value["file"], allow_pickle=False) as archive:
                return archive["data"]
        if kind == "series":
            return pd.Series(decode(value["value"]))
        if kind == "datetimeindex":
            return pd.DatetimeIndex(value["values"])
        if kind == "timestamp":
            return pd.Timestamp(value["value"])
        if kind == "geometry":
            return shape(value["value"])
        return {key: decode(item) for key, item in value.items()}
    return decode(json.loads((folder / "index.json").read_text()))

def with_geometry(root, name):
    return {**load(root, name), **load(root, "geometry")}
