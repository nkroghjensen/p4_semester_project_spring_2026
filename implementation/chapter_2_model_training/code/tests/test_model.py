"""Tests for ``AutoEncoder`` shape, topology, and constructor validation."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from model import (
    DECODER_WIDTHS,
    DEFAULT_DROPOUT,
    DEFAULT_LEAKY_SLOPE,
    ENCODER_WIDTHS,
    INPUT_DIM,
    AutoEncoder,
)


# Output shapes

def test_forward_pass_batch_shape() -> None:
    """Batch input (N, 154) must yield output (N, 154)."""
    torch.manual_seed(0)
    model = AutoEncoder()
    x = torch.randn(32, INPUT_DIM)
    y = model(x)
    assert y.shape == (32, INPUT_DIM)


def test_forward_pass_single_window_shape() -> None:
    """Single window (154,) must yield output (154,)."""
    torch.manual_seed(0)
    model = AutoEncoder()
    x = torch.randn(INPUT_DIM)
    y = model(x)
    assert y.shape == (INPUT_DIM,)


def test_encode_returns_bottleneck_shape() -> None:
    torch.manual_seed(0)
    model = AutoEncoder()
    x = torch.randn(7, INPUT_DIM)
    z = model.encode(x)
    assert z.shape == (7, ENCODER_WIDTHS[-1])
    assert model.bottleneck_dim == 16


def test_forward_output_is_finite_on_typical_input() -> None:
    """Typical z-score input must produce finite outputs from an untrained net."""
    torch.manual_seed(0)
    model = AutoEncoder()
    x = torch.randn(64, INPUT_DIM) * 2.0
    y = model(x)
    assert torch.all(torch.isfinite(y))


# Same seed → same initial weights

def test_init_is_reproducible_under_fixed_seed() -> None:
    """Same ``torch.manual_seed`` before construction yields bit-identical weights."""
    torch.manual_seed(42)
    a = AutoEncoder()
    torch.manual_seed(42)
    b = AutoEncoder()
    sa = a.state_dict()
    sb = b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), f"Parameter {k} differs between runs"


def test_init_differs_under_different_seeds() -> None:
    """Different seeds must produce different initial weights."""
    torch.manual_seed(1)
    a = AutoEncoder()
    torch.manual_seed(2)
    b = AutoEncoder()
    # Find at least one parameter that differs.
    diff_found = False
    for k, v in a.state_dict().items():
        if not torch.equal(v, b.state_dict()[k]):
            diff_found = True
            break
    assert diff_found, "Two seeds produced identical parameters; suspicious."


# Dropout placement

def test_encoder_topology_reading_b() -> None:
    """Encoder: Linear → LeakyReLU → Dropout → Linear → LeakyReLU → Linear —
    one Dropout, not after the second leaky ReLU."""
    enc = list(AutoEncoder().encoder)
    expected_types = [
        nn.Linear, nn.LeakyReLU, nn.Dropout,
        nn.Linear, nn.LeakyReLU,
        nn.Linear,
    ]
    assert [type(m) for m in enc] == expected_types


def test_decoder_topology_reading_b() -> None:
    """Decoder mirrors encoder: one Dropout after L1, not before the output
    linear."""
    dec = list(AutoEncoder().decoder)
    expected_types = [
        nn.Linear, nn.LeakyReLU, nn.Dropout,
        nn.Linear, nn.LeakyReLU,
        nn.Linear,
    ]
    assert [type(m) for m in dec] == expected_types


def test_total_dropout_module_count_is_two() -> None:
    """Exactly two Dropout modules across the full network."""
    model = AutoEncoder()
    n_dropout = sum(1 for m in model.modules() if isinstance(m, nn.Dropout))
    assert n_dropout == 2


def test_total_leaky_relu_module_count_is_four() -> None:
    """Four LeakyReLUs total; bottleneck and output linears have no activation."""
    model = AutoEncoder()
    n_leaky = sum(
        1 for m in model.modules() if isinstance(m, nn.LeakyReLU)
    )
    assert n_leaky == 4


def test_all_leaky_relus_use_default_slope() -> None:
    """Every LeakyReLU uses the default slope 0.01."""
    model = AutoEncoder()
    for m in model.modules():
        if isinstance(m, nn.LeakyReLU):
            assert m.negative_slope == DEFAULT_LEAKY_SLOPE


def test_linear_layer_widths_match_chapter_4_spec() -> None:
    """Linear widths follow 154 → 64 → 32 → 16 → 32 → 64 → 154."""
    model = AutoEncoder()
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == 6
    expected_in_out = [
        (154, 64), (64, 32), (32, 16),
        (16, 32), (32, 64), (64, 154),
    ]
    actual_in_out = [(lin.in_features, lin.out_features) for lin in linears]
    assert actual_in_out == expected_in_out


# Constructor validation

def test_constructor_rejects_wrong_decoder_output_width() -> None:
    """``decoder_widths[-1]`` must equal ``input_dim``."""
    with pytest.raises(ValueError, match="decoder_widths"):
        AutoEncoder(decoder_widths=(32, 64, 153))  # off by one


def test_constructor_rejects_bad_dropout() -> None:
    with pytest.raises(ValueError, match="dropout"):
        AutoEncoder(dropout=1.0)
    with pytest.raises(ValueError, match="dropout"):
        AutoEncoder(dropout=-0.1)


def test_constructor_rejects_wrong_layer_count() -> None:
    with pytest.raises(ValueError, match="encoder_widths"):
        AutoEncoder(encoder_widths=(64, 16))
    with pytest.raises(ValueError, match="decoder_widths"):
        AutoEncoder(decoder_widths=(64, 154))


def test_dropout_is_inactive_in_eval_mode() -> None:
    """Dropout is inactive in ``eval()`` mode, so repeated forwards match."""
    torch.manual_seed(0)
    model = AutoEncoder(dropout=0.5)  # high p makes the test sensitive
    model.eval()
    x = torch.randn(4, INPUT_DIM)
    y1 = model(x)
    y2 = model(x)
    assert torch.equal(y1, y2)


def test_default_constants_match_chapter_4() -> None:
    """Module-level defaults match the fixed architecture constants."""
    assert INPUT_DIM == 154
    assert ENCODER_WIDTHS == (64, 32, 16)
    assert DECODER_WIDTHS == (32, 64, 154)
    assert DEFAULT_LEAKY_SLOPE == 0.01
    assert DEFAULT_DROPOUT == 0.1
