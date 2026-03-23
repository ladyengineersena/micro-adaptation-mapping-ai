import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate_synthetic(
    n_entities: int = 300,
    timesteps: int = 80,
    drift_start_min: int = 30,
    drift_start_max: int = 60,
    drift_slope: float = 0.002,
    noise_std: float = 0.01,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """
    Generate synthetic time-series with gradual micro-adaptation (drift) per entity.

    Columns:
        - entity_id
        - time
        - signal_value
        - micro_adaptation_label (0/1)
    """
    if seed is not None:
        np.random.seed(seed)

    rows = []

    for eid in range(n_entities):
        baseline = np.random.uniform(0.4, 0.6)
        micro_drift_start = np.random.randint(drift_start_min, drift_start_max)

        for t in range(timesteps):
            drift = 0.0
            label = 0

            if t >= micro_drift_start:
                drift = drift_slope * (t - micro_drift_start)
                label = 1

            noise = np.random.normal(0, noise_std)
            value = baseline + drift + noise
            rows.append((eid, t, value, label))

    df = pd.DataFrame(
        rows,
        columns=[
            "entity_id",
            "time",
            "signal_value",
            "micro_adaptation_label",
        ],
    )
    return df


def save_synthetic_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic micro-adaptation time-series data."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic_micro_adaptation.csv",
        help="Path to output CSV file.",
    )
    parser.add_argument("--n-entities", type=int, default=300)
    parser.add_argument("--timesteps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    df = generate_synthetic(
        n_entities=args.n_entities,
        timesteps=args.timesteps,
        seed=args.seed,
    )
    save_synthetic_csv(df, Path(args.output))
    print(f"Wrote synthetic data to {args.output} (rows={len(df)})")


if __name__ == "__main__":
    main()

