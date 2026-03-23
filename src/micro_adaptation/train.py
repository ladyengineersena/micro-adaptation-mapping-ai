import argparse
import json
import logging
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, random_split

from .features import rolling_mean_shift, rolling_variance
from .model import MicroAdaptationTransformer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_config_path(model_path: Path) -> Path:
    return model_path.parent / (model_path.stem + "_config.json")


def save_model_config(model_path: Path, config: dict[str, Any]) -> None:
    get_config_path(model_path).write_text(json.dumps(config, indent=2))


def load_model_config(model_path: Path) -> dict[str, Any]:
    path = get_config_path(model_path)
    if not path.exists():
        return {"input_dim": 1}
    return json.loads(path.read_text())


class SequenceDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        seq_len: int = 32,
        use_extra_features: bool = True,
        feature_window: int = 5,
    ) -> None:
        self.seq_len = seq_len
        self.use_extra_features = use_extra_features
        self.feature_window = feature_window
        self.sequences, self.labels = self._build_sequences(df)

    def _build_sequences(self, df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
        X, y = [], []
        for eid in df["entity_id"].unique():
            sub = df[df["entity_id"] == eid].sort_values("time")
            signal = sub["signal_value"].to_numpy(dtype=float)
            labels = sub["micro_adaptation_label"].to_numpy(dtype=float)

            for i in range(len(signal) - self.seq_len):
                window = signal[i : i + self.seq_len]
                target = labels[i + self.seq_len]
                if self.use_extra_features:
                    ms = rolling_mean_shift(window.tolist(), self.feature_window)
                    rv = rolling_variance(window.tolist(), self.feature_window)
                    pad_ms = self.seq_len - len(ms)
                    pad_rv = self.seq_len - len(rv)
                    ch1 = np.pad(ms, (pad_ms, 0), mode="constant", constant_values=0.0)
                    ch2 = np.pad(rv, (0, pad_rv), mode="constant", constant_values=0.0)
                    feat = np.stack([window, ch1, ch2], axis=1)
                    X.append(feat)
                else:
                    X.append(window[..., None])
                y.append(target)

        if self.use_extra_features and X:
            X_arr = np.array(X, dtype=float)
        else:
            X_arr = np.array([np.asarray(x).reshape(-1, 1) for x in X], dtype=float)
        y_arr = np.array(y, dtype=float)
        return torch.from_numpy(X_arr).float(), torch.from_numpy(y_arr).float()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """
    Standard NT-Xent loss for contrastive learning between two sets of projections.
    z1, z2: (batch_size, projection_dim)
    """
    batch_size = z1.shape[0]
    z1 = torch.nn.functional.normalize(z1, dim=1)
    z2 = torch.nn.functional.normalize(z2, dim=1)

    # Combined representations
    representations = torch.cat([z1, z2], dim=0)
    similarity_matrix = torch.matmul(representations, representations.T) / temperature

    # Mask for self-similarity
    mask = torch.eye(2 * batch_size, device=z1.device).bool()
    similarity_matrix.masked_fill_(mask, -1e9)

    # Targets: z1_i matches z2_i (which is at index i + batch_size)
    # and z2_i matches z1_i (which is at index i)
    targets = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=z1.device),
        torch.arange(batch_size, device=z1.device)
    ])

    loss = torch.nn.functional.cross_entropy(similarity_matrix, targets)
    return loss


def train_one_epoch(
    model: MicroAdaptationTransformer,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    contrastive_weight: float = 0.1,
) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        # Create an augmented version of x (e.g., adding slight noise)
        x_aug = x + torch.randn_like(x) * 0.01

        # Get projections for both
        preds, _, z1 = model(x, return_projection=True)
        _, _, z2 = model(x_aug, return_projection=True)

        # Supervised loss (BCELoss)
        sup_loss = loss_fn(preds.squeeze(), y)

        # Self-supervised contrastive loss
        cont_loss = nt_xent_loss(z1, z2)

        # Combined loss
        loss = sup_loss + contrastive_weight * cont_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def evaluate(
    model: MicroAdaptationTransformer,
    loader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_y = []
    all_p = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds, _, _ = model(x)
            p = preds.squeeze()

            loss = loss_fn(p, y)
            total_loss += loss.item() * x.size(0)

            all_y.append(y.cpu().numpy())
            all_p.append(p.cpu().numpy())

    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)

    y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, acc, auc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Micro-Adaptation Transformer.")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/synthetic_micro_adaptation.csv",
        help="Path to CSV produced by src.micro_adaptation.data.",
    )
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of data used for validation.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pt",
        help="Where to save the best validation model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Disable rolling mean-shift and variance features (use only signal).",
    )
    parser.add_argument(
        "--feature-window",
        type=int,
        default=5,
        help="Window size for rolling drift features (used when not --no-features).",
    )

    args = parser.parse_args()
    use_extra_features = not args.no_features
    input_dim = 3 if use_extra_features else 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    df = pd.read_csv(args.data_path)
    dataset = SequenceDataset(
        df,
        seq_len=args.seq_len,
        use_extra_features=use_extra_features,
        feature_window=args.feature_window,
    )
    if len(dataset) == 0:
        raise ValueError(
            "No sequences produced. Increase timesteps in data or decrease --seq-len."
        )
    logger.info("Dataset size: %d sequences", len(dataset))

    val_size = int(len(dataset) * args.val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MicroAdaptationTransformer(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCELoss()

    best_val_loss = float("inf")
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, device, optimizer, loss_fn)
        val_loss, val_acc, val_auc = evaluate(model, val_loader, device, loss_fn)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.3f} | "
            f"val_auc={val_auc:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)
            save_model_config(
                model_path,
                {"input_dim": input_dim, "feature_window": args.feature_window},
            )
            logger.info("Saved new best model to %s", model_path)


if __name__ == "__main__":
    main()

