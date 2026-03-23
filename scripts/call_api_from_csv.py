#!/usr/bin/env python3
"""
CSV'den bir entity'nin zaman serisini alıp API /predict endpoint'ine gönderir.
Kullanım:
  python scripts/call_api_from_csv.py
  python scripts/call_api_from_csv.py --csv data/synthetic_micro_adaptation.csv --entity-id 0 --port 8001
"""
import argparse
import json
import urllib.request
from pathlib import Path


def get_sequence_from_csv(
    csv_path: Path,
    entity_id: int = 0,
    seq_len: int = 32,
    start_index: int = 0,
) -> tuple[list[float], float | None]:
    """
    CSV'den bir entity'ye ait ardışık signal_value değerlerini alır.
    Döner: (values listesi, bir sonraki zaman adımının gerçek etiketi veya None)
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    sub = df[df["entity_id"] == entity_id].sort_values("time")
    if len(sub) < seq_len + 1:
        raise ValueError(
            f"Entity {entity_id} has only {len(sub)} rows; need at least {seq_len + 1}."
        )
    values = sub["signal_value"].iloc[start_index : start_index + seq_len].tolist()
    next_label = float(sub["micro_adaptation_label"].iloc[start_index + seq_len])
    return values, next_label


def call_predict(base_url: str, values: list[float]) -> dict:
    """POST /predict ile tahmin alır."""
    data = json.dumps({"values": values}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/predict",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CSV'den seri alıp API'ye gönderir."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="data/synthetic_micro_adaptation.csv",
        help="Sentetik CSV dosyası.",
    )
    parser.add_argument(
        "--entity-id",
        type=int,
        default=0,
        help="Entity ID (varsayılan: 0).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Gönderilecek zaman serisi uzunluğu (varsayılan: 32).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Başlangıç zaman indeksi (varsayılan: 0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="API portu (varsayılan: 8001).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="API host (varsayılan: 127.0.0.1).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    csv_path = root / args.csv
    if not csv_path.exists():
        print(f"Hata: CSV bulunamadı: {csv_path}")
        return

    base_url = f"http://{args.host}:{args.port}"
    values, true_label = get_sequence_from_csv(
        csv_path,
        entity_id=args.entity_id,
        seq_len=args.seq_len,
        start_index=args.start,
    )

    print(f"CSV: {csv_path}")
    print(f"Entity ID: {args.entity_id}, seq_len: {len(values)}, start: {args.start}")
    print(f"Gerçek etiket (bir sonraki adım): {true_label:.0f}")
    print(f"API: POST {base_url}/predict")
    print()

    try:
        result = call_predict(base_url, values)
        print("Yanıt:", result)
        prob = result.get("adaptation_prob", float("nan"))
        if not (prob != prob):  # not nan
            pred = 1 if prob >= 0.5 else 0
            print(f"Tahmin: adaptation_prob={prob:.4f} -> sınıf {pred}")
            print(f"Gerçek: {true_label:.0f}  {'OK' if pred == int(true_label) else 'Farklı'}")
    except urllib.error.URLError as e:
        print(f"API'ye ulaşılamadı: {e}")
        print(f"Servisi başlattınız mı? Örn: python -m uvicorn src.micro_adaptation.api:app --host 127.0.0.1 --port {args.port}")
    except Exception as e:
        print(f"Hata: {e}")


if __name__ == "__main__":
    main()
