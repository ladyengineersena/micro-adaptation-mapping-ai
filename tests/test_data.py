from pathlib import Path

import pandas as pd

from src.micro_adaptation.data import generate_synthetic


def test_generate_synthetic_basic_shape(tmp_path: Path) -> None:
    df = generate_synthetic(n_entities=10, timesteps=20, seed=0)

    # Check columns
    assert set(df.columns) == {
        "entity_id",
        "time",
        "signal_value",
        "micro_adaptation_label",
    }

    # Expected number of rows
    assert len(df) == 10 * 20

    # Labels are 0/1
    assert df["micro_adaptation_label"].isin([0, 1]).all()

    # Saving should work
    out = tmp_path / "synthetic.csv"
    df.to_csv(out, index=False)
    loaded = pd.read_csv(out)
    assert len(loaded) == len(df)

