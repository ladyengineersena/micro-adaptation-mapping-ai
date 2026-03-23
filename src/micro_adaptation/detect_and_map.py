"""
Mikro-adaptasyon tespiti ve haritalama: zaman serisi üzerinde model tahminleri ve
attention (odak) haritası üretir. Proje amacı: yavaş/ince kaymaları tespit etmek ve haritalamak.
"""
import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .model import MicroAdaptationTransformer
from .train import SequenceDataset, load_model_config

def load_trained_model(
    model_path: Path,
    device: torch.device,
    input_dim: int = 1,
) -> MicroAdaptationTransformer:
    model = MicroAdaptationTransformer(input_dim=input_dim)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def run_detection_and_mapping(
    data_path: Path,
    model_path: Path,
    output_path: Path,
    seq_len: int = 32,
    entity_id: int = 0,
    device: Optional[torch.device] = None,
) -> None:
    """
    Bir entity için: (1) zaman serisi + gerçek etiket, (2) pencere bazlı tahmin olasılığı,
    (3) örnek bir pencere için attention haritası üretir ve kaydeder.
    Ayrıca tespit özeti yazdırır.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(data_path)
    config = load_model_config(model_path)
    input_dim = config.get("input_dim", 1)
    feature_window = config.get("feature_window", 5)
    use_extra_features = input_dim == 3

    model = load_trained_model(model_path, device, input_dim=input_dim)

    # Tek entity
    sub = df[df["entity_id"] == entity_id].sort_values("time")
    if len(sub) < seq_len + 1:
        print(f"Entity {entity_id} yeterli uzunlukta değil (en az {seq_len + 1} adım gerekli).")
        return

    signal = sub["signal_value"].to_numpy(dtype=float)
    labels = sub["micro_adaptation_label"].to_numpy(dtype=float)
    T = len(signal)

    # Bu entity için veri seti (aynı pencereler)
    df_entity = sub.copy()
    dataset = SequenceDataset(
        df_entity,
        seq_len=seq_len,
        use_extra_features=use_extra_features,
        feature_window=feature_window,
    )

    # Pencere bazlı tahminler ve attention matrisi
    probs = []
    all_attentions = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            x, _ = dataset[idx]
            x = x.unsqueeze(0).to(device)
            prob, attn, _ = model(x)
            probs.append(prob.item())
            all_attentions.append(attn.squeeze().cpu().numpy())

    probs = np.array(probs)
    all_attentions = np.array(all_attentions)  # (n_windows, seq_len)
    time_pred = np.arange(seq_len, T, dtype=float)

    # Tespit özeti (bu entity)
    pred_pos = (probs >= 0.5).astype(int)
    true_slice = labels[seq_len:T]
    n_pos_pred = pred_pos.sum()
    n_pos_true = true_slice.sum()
    agree = (pred_pos == true_slice).sum()
    print("\n--- Mikro-adaptasyon tespit ve haritalama ---")
    print(f"Entity ID: {entity_id}  (zaman adımı 0..{T-1})")
    print(f"Tespit: Pencere sayısı={len(probs)}, Tahmin edilen mikro-adaptasyonlu=%{100*n_pos_pred/len(probs):.1f}, Gerçek=%{100*n_pos_true/len(true_slice):.1f}")
    print(f"Uyum (bu entity): %{100*agree/len(probs):.1f}")

    # Global tespit (tüm veri)
    full_ds = SequenceDataset(
        df, seq_len=seq_len, use_extra_features=use_extra_features, feature_window=feature_window
    )
    loader = DataLoader(full_ds, batch_size=256, shuffle=False)
    all_probs_global = []
    all_labels_global = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            p, _, _ = model(x)
            all_probs_global.append(p.squeeze().cpu().numpy())
            all_labels_global.append(y.numpy())
    all_probs_global = np.concatenate(all_probs_global)
    all_labels_global = np.concatenate(all_labels_global)
    pred_global = (all_probs_global >= 0.5).astype(int)
    acc_global = (pred_global == all_labels_global).mean()
    print(f"Tüm veri seti: Tahmin edilen mikro-adaptasyonlu=%{100*pred_global.mean():.1f}, Tespit doğruluğu=%{100*acc_global:.1f}")
    print(f"Harita kaydedildi: {output_path}\n")

    # Çizim: 3 panel
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    time_full = np.arange(T)

    # Panel 1: Zaman serisi + gerçek etiket
    ax1 = axes[0]
    ax1.plot(time_full, signal, color="C0", label="Sinyal", alpha=0.8)
    ax1.fill_between(time_full, 0, 1, where=labels > 0.5, color="green", alpha=0.2, label="Gerçek mikro-adaptasyon")
    ax1.set_ylabel("Sinyal")
    ax1.set_title(f"Zaman Serisi ve Mikro-Adaptasyon (Entity {entity_id})")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Panel 2: Model tahmin olasılığı
    ax2 = axes[1]
    ax2.plot(time_pred, probs, color="C1", label="Tahmin olasılığı", drawstyle="steps-post")
    ax2.axhline(0.5, color="gray", linestyle="--", alpha=0.7)
    ax2.fill_between(time_pred, 0.5, 1, where=probs >= 0.5, color="orange", alpha=0.3, label="Tespit (p≥0.5)")
    ax2.set_ylabel("P(mikro-adaptasyon)")
    ax2.set_title("Temporal Adaptasyon Tespiti")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Attention Heatmap (Zaman içindeki odak kayması)
    ax3 = axes[2]
    im = ax3.imshow(
        all_attentions.T,
        aspect="auto",
        extent=[time_pred[0], time_pred[-1], 0, seq_len],
        origin="lower",
        cmap="viridis",
    )
    ax3.set_xlabel("Zaman (Pencere sonu)")
    ax3.set_ylabel("Pencere içi konum")
    ax3.set_title("Attention Heatmap: Zaman İçindeki Odak Kayması")
    fig.colorbar(im, ax=ax3, label="Attention Ağırlığı")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mikro-adaptasyon tespiti ve haritalama: zaman serisi + tahmin + attention haritası."
    )
    parser.add_argument("--data-path", type=str, default="data/synthetic_micro_adaptation.csv")
    parser.add_argument("--model-path", type=str, default="models/best_model.pt")
    parser.add_argument("--output", type=str, default="outputs/micro_adaptation_map.png")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--entity-id", type=int, default=0)
    args = parser.parse_args()

    run_detection_and_mapping(
        data_path=Path(args.data_path),
        model_path=Path(args.model_path),
        output_path=Path(args.output),
        seq_len=args.seq_len,
        entity_id=args.entity_id,
    )


if __name__ == "__main__":
    main()
