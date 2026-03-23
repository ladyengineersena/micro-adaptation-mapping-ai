#!/usr/bin/env python3
"""
Run full pipeline: generate data (if missing), train, evaluate, then print API instructions.
Usage: python run.py [--skip-train] [--quick]
  --skip-train: skip training (use existing model if any)
  --quick: short training (5 epochs) for a fast check
"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> int:
    return subprocess.run(cmd, cwd=cwd, shell=False).returncode


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run micro-adaptation pipeline.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training step.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--quick", action="store_true", help="Short training (5 epochs).")
    args = parser.parse_args()

    data_path = root / "data" / "synthetic_micro_adaptation.csv"
    model_path = root / "models" / "best_model.pt"

    # 1) Generate data if missing
    if not data_path.exists():
        print("Generating synthetic data...")
        if run([sys.executable, "-m", "src.micro_adaptation.data", "--output", str(data_path)], root) != 0:
            return 1
    else:
        print("Using existing data:", data_path)

    # 2) Train unless skipped
    if not args.skip_train:
        train_cmd = [
            sys.executable, "-m", "src.micro_adaptation.train",
            "--data-path", str(data_path),
            "--model-path", str(model_path),
            "--epochs", str(5 if args.quick else args.epochs),
        ]
        print("Training...")
        if run(train_cmd, root) != 0:
            return 1
    elif not model_path.exists():
        print("No model found; run without --skip-train first.")
        return 1

    # 3) Evaluate (metrics + optional plot)
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)
    eval_cmd = [
        sys.executable, "-m", "src.micro_adaptation.evaluate",
        "--data-path", str(data_path),
        "--model-path", str(model_path),
        "--save", str(out_dir / "attention.png"),
    ]
    print("Evaluating...")
    if run(eval_cmd, root) != 0:
        return 1

    # 4) Tespit ve haritalama (mikro-adaptasyon tespiti + odak haritası)
    detect_cmd = [
        sys.executable, "-m", "src.micro_adaptation.detect_and_map",
        "--data-path", str(data_path),
        "--model-path", str(model_path),
        "--output", str(out_dir / "micro_adaptation_map.png"),
    ]
    print("Detection and mapping...")
    if run(detect_cmd, root) != 0:
        return 1

    print("\n--- Pipeline done. To serve the model via API:")
    print("  python -m uvicorn src.micro_adaptation.api:app --reload --host 127.0.0.1 --port 8000")
    print("  Then open http://127.0.0.1:8000/docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
