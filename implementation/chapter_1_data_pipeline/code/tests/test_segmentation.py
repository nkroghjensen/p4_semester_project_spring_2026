"""Window segmentation and overlap."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline import count_windows, segment


# count_windows()

@pytest.mark.parametrize(
    "n_samples,window_size,overlap,expected",
    [
        # Defaults: 20480 / 1024 / 0.5 must give the spec's 39
        (20480, 1024, 0.5, 39),
        # Larger window halves the count
        (20480, 2048, 0.5, 19),
        # Smaller window doubles it
        (20480, 512, 0.5, 79),
        # No overlap, exact fit -> one window
        (1024, 1024, 0.0, 1),
        # Too short, no complete window
        (1023, 1024, 0.0, 0),
        # No overlap, 4 chunks of 1024 fit in 4096
        (4096, 1024, 0.0, 4),
        # 75% overlap, stride 256 across 2048 -> (2048-1024)/256 + 1 = 5
        (2048, 1024, 0.75, 5),
    ],
)
def test_count_windows(
    n_samples: int, window_size: int, overlap: float, expected: int
) -> None:
    assert count_windows(n_samples, window_size, overlap) == expected


def test_count_windows_zero_stride_raises() -> None:
    """overlap=1 gives stride 0 — must raise."""
    with pytest.raises(ValueError):
        count_windows(20480, 1024, 1.0)


# segment()

def test_segment_default_shape() -> None:
    sig = np.arange(20480, dtype=np.float64)
    segs = segment(sig, window_size=1024, overlap=0.5)
    assert segs.shape == (39, 1024)


def test_segment_stride_correctness() -> None:
    """50% overlap → windows start at 0, 512, 1024, …"""
    sig = np.arange(20480, dtype=np.float64)
    segs = segment(sig, window_size=1024, overlap=0.5)
    for i in range(segs.shape[0]):
        # The first sample of window i must equal the global index i*512.
        assert segs[i, 0] == i * 512
        # The last sample of window i must equal i*512 + 1023.
        assert segs[i, -1] == i * 512 + 1023


def test_segment_no_overlap() -> None:
    sig = np.arange(4096, dtype=np.float64)
    segs = segment(sig, window_size=1024, overlap=0.0)
    assert segs.shape == (4, 1024)
    assert segs[0, 0] == 0
    assert segs[1, 0] == 1024
    assert segs[2, 0] == 2048
    assert segs[3, 0] == 3072


def test_segment_empty_when_too_short() -> None:
    sig = np.arange(500, dtype=np.float64)
    segs = segment(sig, window_size=1024, overlap=0.5)
    assert segs.shape == (0, 1024)
    assert segs.dtype == sig.dtype


def test_segment_returns_contiguous() -> None:
    """Output must be C-contiguous for downstream FFT."""
    sig = np.arange(20480, dtype=np.float64)
    segs = segment(sig, window_size=1024, overlap=0.5)
    assert segs.flags["C_CONTIGUOUS"]
