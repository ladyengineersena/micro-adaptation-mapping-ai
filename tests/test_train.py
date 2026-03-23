"""Tests for training utilities: SequenceDataset and config."""
from pathlib import Path

import pandas as pd
import torch

from src.micro_adaptation.data import generate_synthetic
from src.micro_adaptation.train import (
    SequenceDataset,
    get_config_path,
    load_model_config,
    save_model_config,
)


def test_sequence_dataset_single_channel() -> None:
    df = generate_synthetic(n_entities=5, timesteps=40, seed=0)
    ds = SequenceDataset(df, seq_len=16, use_extra_features=False)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (16, 1)
    assert y.shape == ()


def test_sequence_dataset_three_channels() -> None:
    df = generate_synthetic(n_entities=5, timesteps=40, seed=0)
    ds = SequenceDataset(df, seq_len=16, use_extra_features=True, feature_window=5)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (16, 3)


def test_config_save_load(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    config = {"input_dim": 3, "feature_window": 5}
    save_model_config(model_path, config)
    assert get_config_path(model_path).exists()
    loaded = load_model_config(model_path)
    assert loaded["input_dim"] == 3
    assert loaded["feature_window"] == 5


def test_config_missing_returns_defaults(tmp_path: Path) -> None:
    model_path = tmp_path / "nonexistent.pt"
    loaded = load_model_config(model_path)
    assert loaded["input_dim"] == 1
