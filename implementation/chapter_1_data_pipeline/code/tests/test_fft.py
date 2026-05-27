"""FFT magnitude and bin truncation."""

from __future__ import annotations

import numpy as np

from pipeline import (
    apply_hanning_to_segments,
    compute_fft_magnitude,
    fft_frequencies,
    n_bins_for,
    to_db,
    truncate_bins,
)


# Bin count and spacing

def test_n_bins_for_defaults_equals_154() -> None:
    """ceil(3000 / (20000/1024)) = 154 bins."""
    assert n_bins_for(fs=20000, window_size=1024, freq_max_hz=3000.0) == 154


def test_bin_spacing_at_defaults() -> None:
    """Δf = 20000/1024 ≈ 19.53 Hz."""
    freqs = fft_frequencies(window_size=1024, fs=20000)
    assert freqs[1] - freqs[0] == 19.53125


def test_truncate_bins_to_154_covers_zero_to_just_under_3khz() -> None:
    """Bin 153 below 3 kHz, bin 154 above — ceil truncation rule."""
    freqs = fft_frequencies(window_size=1024, fs=20000)
    assert freqs[153] < 3000.0
    assert freqs[154] > 3000.0


def test_rfft_full_spectrum_has_513_bins() -> None:
    """1024-sample rfft gives 513 bins before truncation."""
    sig = np.zeros((1, 1024))
    mags = compute_fft_magnitude(sig, window_size=1024)
    assert mags.shape == (1, 513)


# FFT magnitude

def test_pure_sinusoid_peaks_at_correct_bin() -> None:
    """273.4 Hz tone should peak at bin 14."""
    fs = 20000
    N = 1024
    f0 = 14 * (fs / N)            # 273.4375 Hz — exactly on a bin centre
    t = np.arange(N) / fs
    sig = np.sin(2 * np.pi * f0 * t)
    segs = sig.reshape(1, N)
    windowed = apply_hanning_to_segments(segs)
    mags = compute_fft_magnitude(windowed, window_size=N)
    peak_bin = int(np.argmax(mags[0]))
    assert peak_bin == 14


def test_pure_sinusoid_magnitude_close_to_amplitude() -> None:
    """Hanning-corrected unit sinusoid peaks near magnitude 1."""
    fs = 20000
    N = 1024
    f0 = 14 * (fs / N)
    t = np.arange(N) / fs
    sig = np.sin(2 * np.pi * f0 * t)
    segs = sig.reshape(1, N)
    windowed = apply_hanning_to_segments(segs)
    mags = compute_fft_magnitude(windowed, window_size=N)
    peak_mag = float(mags[0].max())
    # Should be ~1.0 with the standard Hanning amplitude correction.
    assert 0.95 < peak_mag < 1.05


def test_truncate_bins_returns_first_n() -> None:
    rng = np.random.default_rng(0)
    mags = rng.standard_normal((5, 513))
    truncated = truncate_bins(mags, 154)
    assert truncated.shape == (5, 154)
    assert np.array_equal(truncated, mags[:, :154])


# Hanning window

def test_apply_hanning_zeroes_at_segment_edges() -> None:
    """Hanning zeros the first and last sample of each window."""
    segs = np.ones((3, 1024))
    out = apply_hanning_to_segments(segs)
    assert np.all(out[:, 0] == 0.0)
    assert np.all(out[:, -1] == 0.0)


def test_apply_hanning_preserves_shape() -> None:
    segs = np.random.default_rng(0).standard_normal((7, 1024))
    out = apply_hanning_to_segments(segs)
    assert out.shape == segs.shape


# dB conversion

def test_to_db_handles_zeros_via_epsilon() -> None:
    """Zero magnitude stays finite in dB thanks to epsilon."""
    mags = np.array([0.0, 1.0, 10.0])
    db = to_db(mags, epsilon=1e-12)
    assert np.all(np.isfinite(db))
    # 20*log10(1) = 0, 20*log10(10) = 20
    assert abs(db[1] - 0.0) < 1e-6
    assert abs(db[2] - 20.0) < 1e-6
