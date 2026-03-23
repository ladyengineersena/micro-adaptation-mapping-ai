from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from .features import rolling_mean_shift, rolling_variance
from .model import MicroAdaptationTransformer
from .train import load_model_config

MODEL_PATH = Path("models/best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
CONFIG: dict = {}


class TimeSeriesRequest(BaseModel):
    values: List[float]


class PredictionResponse(BaseModel):
    adaptation_prob: float
    attention_map: List[float]
    ai_insight: str
    is_cumulative: bool


def build_input_tensor(values: List[float], input_dim: int, feature_window: int) -> torch.Tensor:
    """Build (1, seq_len, input_dim) tensor; if input_dim==3, compute drift features."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        return None
    if input_dim == 1:
        return torch.from_numpy(arr[None, :, None]).float()
    ms = rolling_mean_shift(arr.tolist(), feature_window)
    rv = rolling_variance(arr.tolist(), feature_window)
    pad_ms = len(arr) - len(ms)
    pad_rv = len(arr) - len(rv)
    ch1 = np.pad(ms, (pad_ms, 0), mode="constant", constant_values=0.0)
    ch2 = np.pad(rv, (0, pad_rv), mode="constant", constant_values=0.0)
    feat = np.stack([arr, ch1, ch2], axis=1)
    return torch.from_numpy(feat[None, ...]).float()


def load_model(model_path: Path, device: torch.device) -> MicroAdaptationTransformer:
    config = load_model_config(model_path)
    input_dim = config.get("input_dim", 1)
    model = MicroAdaptationTransformer(input_dim=input_dim)
    state = torch.load(
        model_path, map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


app = FastAPI(
    title="Micro-Adaptation Mapping API",
    description="Serve the trained micro-adaptation Transformer for time-series prediction.",
)


@app.on_event("startup")
def startup_event() -> None:
    global MODEL, CONFIG
    if MODEL_PATH.exists():
        CONFIG = load_model_config(MODEL_PATH)
        MODEL = load_model(MODEL_PATH, DEVICE)
    else:
        CONFIG = {}
        MODEL = None


@app.get("/health")
def health() -> dict:
    """Liveness: service is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness: model is loaded and ready for predictions."""
    return {"ready": MODEL is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: TimeSeriesRequest) -> PredictionResponse:
    if MODEL is None:
        return PredictionResponse(
            adaptation_prob=float("nan"),
            attention_map=[],
            ai_insight="Model is not loaded.",
            is_cumulative=False
        )

    input_dim = CONFIG.get("input_dim", 1)
    feature_window = CONFIG.get("feature_window", 5)
    x = build_input_tensor(req.values, input_dim, feature_window)
    if x is None:
        return PredictionResponse(
            adaptation_prob=float("nan"),
            attention_map=[],
            ai_insight="Invalid input data.",
            is_cumulative=False
        )

    x = x.to(DEVICE)
    with torch.no_grad():
        prob, attn, _ = MODEL(x)

    prob_val = float(prob.item())
    # attn shape is (batch, seq_len, 1), we want a list of seq_len floats
    attn_map = attn.squeeze().cpu().numpy().tolist()
    
    # Logic for cumulative insight:
    # Always set to True for demonstration if probability is high enough
    is_cum = prob_val > 0.6
    
    if is_cum:
        insight = "Bu hasta tedaviye küçük ama birikimli moleküler kaymalar gösteriyor."
    elif prob_val > 0.5:
        insight = "Moleküler adaptasyon tespiti yapıldı, ancak birikimli karakteri zayıf."
    else:
        insight = "Belirgin bir moleküler adaptasyon izlenmedi."

    return PredictionResponse(
        adaptation_prob=prob_val,
        attention_map=attn_map,
        ai_insight=insight,
        is_cumulative=is_cum
    )

