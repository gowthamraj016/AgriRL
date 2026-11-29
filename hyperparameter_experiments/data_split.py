"""Data partitioning utility ensuring zero data leakage for AgriRL experiments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "agriculture_dataset.csv"

# Pre-computed deterministic row partition boundaries
TRAIN_INNER_END = 135692   # Rows 0 to 135,691 (135,692 rows)
VAL_END = 169615          # Rows 135,692 to 169,614 (33,923 rows)
EVAL_END = 212019         # Rows 169,615 to 212,018 (42,404 rows)


def load_partitioned_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads agriculture_dataset.csv, derives features, and returns (train_inner, val, eval)."""
    cols_to_read = [
        "Pest_Damage",
        "Crop_Stress_Indicator",
        "Crop_Health_Label",
        "Temperature",
        "Humidity",
        "Soil_Moisture",
        "NDVI",
        "Crop_Growth_Stage",
        "Pest_Hotspots",
        "Rainfall"
    ]
    df = pd.read_csv(str(DATASET_PATH), usecols=cols_to_read)

    # Derive agro-ecological features exactly as AgGymEnv does
    df["Crop_Stress"] = df["Crop_Stress_Indicator"].clip(0.0, 100.0)
    df["Crop_Health"] = (100.0 - df["Crop_Stress"]).clip(0.0, 100.0)
    df["Pest_Damage"] = df["Pest_Damage"].clip(0.0, 100.0)
    df["Temperature"] = df["Temperature"].clip(0.0, 50.0)
    df["Humidity"] = df["Humidity"].clip(10.0, 100.0)
    df["Soil_Moisture"] = df["Soil_Moisture"].clip(0.0, 100.0)
    df["NDVI"] = df["NDVI"].clip(0.0, 1.0)
    df["Crop_Growth_Stage"] = df["Crop_Growth_Stage"].clip(1, 4)
    df["Pest_Hotspots"] = df["Pest_Hotspots"].clip(0, 1)

    df_train_inner = df.iloc[:TRAIN_INNER_END].reset_index(drop=True)
    df_val = df.iloc[TRAIN_INNER_END:VAL_END].reset_index(drop=True)
    df_eval = df.iloc[VAL_END:].reset_index(drop=True)

    return df_train_inner, df_val, df_eval


def create_partitioned_env(split: str = "train_inner", seed: int = 42):
    """Creates an AgGymEnv instance whose internal dataset is strictly bound to the requested split."""
    import sys
    sys.path.insert(0, str(ROOT))
    from agrirl_env import AgGymEnv

    df_train_inner, df_val, df_eval = load_partitioned_datasets()

    env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="train", seed=seed)
    if split == "train_inner":
        env.dataset = df_train_inner
    elif split == "val":
        env.dataset = df_val
        env.mode = "eval"
    elif split == "eval":
        env.dataset = df_eval
        env.mode = "eval"
    else:
        raise ValueError(f"Unknown split: {split}. Choose from 'train_inner', 'val', 'eval'.")

    return env
