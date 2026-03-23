import torch

from src.micro_adaptation.model import MicroAdaptationTransformer


def test_model_forward_shape() -> None:
    batch_size = 4
    seq_len = 16
    input_dim = 1

    model = MicroAdaptationTransformer(input_dim=input_dim)
    x = torch.randn(batch_size, seq_len, input_dim)

    prob, attn = model(x)

    assert prob.shape == (batch_size, 1)
    assert attn.shape == (batch_size, seq_len, 1)
    assert torch.all((prob >= 0.0) & (prob <= 1.0))


def test_model_forward_shape_three_channels() -> None:
    batch_size = 2
    seq_len = 16
    input_dim = 3
    model = MicroAdaptationTransformer(input_dim=input_dim)
    x = torch.randn(batch_size, seq_len, input_dim)
    prob, attn = model(x)
    assert prob.shape == (batch_size, 1)
    assert attn.shape == (batch_size, seq_len, 1)

