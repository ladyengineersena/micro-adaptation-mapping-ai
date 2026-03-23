import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless by default for scripts
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .model import MicroAdaptationTransformer
from .train import SequenceDataset, evaluate as eval_metrics, load_model_config


def load_trained_model(
    model_path: Path,
    device: torch.device,
    input_dim: int = 1,
) -> MicroAdaptationTransformer:
    model = MicroAdaptationTransformer(input_dim=input_dim)
    state = torch.load(
        model_path, map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def compute_dataset_metrics(
    model: MicroAdaptationTransformer,
    data_path: Path,
    seq_len: int,
    device: torch.device,
    batch_size: int = 256,
    use_extra_features: bool = True,
    feature_window: int = 5,
) -> tuple[float, float, float]:
    """Return (loss, accuracy, auc) on the full dataset."""
    df = pd.read_csv(data_path)
    dataset = SequenceDataset(
        df,
        seq_len=seq_len,
        use_extra_features=use_extra_features,
        feature_window=feature_window,
    )
    if len(dataset) == 0:
        return float("nan"), float("nan"), float("nan")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    loss_fn = torch.nn.BCELoss()
    return eval_metrics(model, loader, device, loss_fn)


def plot_attention_example(
    model_path: Path,
    data_path: Path,
    seq_len: int = 32,
    device: str = "cpu",
    save_path: Optional[Path] = None,
    use_extra_features: bool = True,
    feature_window: int = 5,
) -> None:
    df = pd.read_csv(data_path)
    dataset = SequenceDataset(
        df,
        seq_len=seq_len,
        use_extra_features=use_extra_features,
        feature_window=feature_window,
    )

    if len(dataset) == 0:
        print("Dataset is empty; nothing to visualise.")
        return

    device_t = torch.device(device)
    config = load_model_config(model_path)
    input_dim = config.get("input_dim", 1)
    model = load_trained_model(model_path, device_t, input_dim=input_dim)

    x, y = dataset[0]
    x = x.unsqueeze(0).to(device_t)

    with torch.no_grad():
        prob, attn, _ = model(x)

    attn_weights = attn.squeeze(-1).squeeze(0).cpu().numpy()

    plt.figure(figsize=(8, 3))
    plt.plot(attn_weights, marker="o")
    plt.xlabel("Time step (within sequence)")
    plt.ylabel("Attention weight")
    plt.title(f"Attention map (predicted p={prob.item():.3f}, true={y.item():.0f})")
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
        plt.close()
        print(f"Saved attention plot to {save_path}")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation: metrics and attention visualisation.")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/synthetic_micro_adaptation.csv",
        help="Path to CSV data.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pt",
        help="Path to a trained model checkpoint.",
    )
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save attention plot to this path (e.g. outputs/attention.png).",
    )

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(args.model_path)
    data_path = Path(args.data_path)
    save_path = Path(args.save) if args.save else None
    config = load_model_config(model_path) if model_path.exists() else {}
    use_extra_features = config.get("input_dim", 1) == 3
    feature_window = config.get("feature_window", 5)

    if model_path.exists() and data_path.exists():
        input_dim = config.get("input_dim", 1)
        model = load_trained_model(model_path, device, input_dim=input_dim)
        loss, acc, auc = compute_dataset_metrics(
            model,
            data_path,
            args.seq_len,
            device,
            use_extra_features=use_extra_features,
            feature_window=feature_window,
        )
        print(f"Metrics on dataset: loss={loss:.4f}  accuracy={acc:.4f}  roc_auc={auc:.4f}")
    else:
        if not model_path.exists():
            print(f"Model not found at {model_path}; skipping metrics.")
        if not data_path.exists():
            print(f"Data not found at {data_path}; skipping metrics.")

    if model_path.exists() and data_path.exists():
        plot_attention_example(
            model_path=model_path,
            data_path=data_path,
            seq_len=args.seq_len,
            device=str(device),
            save_path=save_path,
            use_extra_features=use_extra_features,
            feature_window=feature_window,
        )


if __name__ == "__main__":
    main()

