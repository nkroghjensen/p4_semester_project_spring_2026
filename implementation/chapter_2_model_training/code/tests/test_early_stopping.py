"""Tests for the ``EarlyStopper`` class in ``train.py``."""

from __future__ import annotations

import pytest

from train import EarlyStopper


# Constructor rejects bad args

def test_constructor_rejects_non_positive_patience() -> None:
    with pytest.raises(ValueError, match="patience"):
        EarlyStopper(patience=0, min_delta=1e-5)
    with pytest.raises(ValueError, match="patience"):
        EarlyStopper(patience=-1, min_delta=1e-5)


def test_constructor_rejects_negative_min_delta() -> None:
    with pytest.raises(ValueError, match="min_delta"):
        EarlyStopper(patience=3, min_delta=-1e-6)


# Initial state

def test_initial_state() -> None:
    es = EarlyStopper(patience=3, min_delta=1e-5)
    assert es.counter == 0
    assert es.should_stop is False
    assert es.best == float("inf")


# Typical loss sequences (improvement, plateau, stop)

def test_monotonically_decreasing_never_stops() -> None:
    """Strictly decreasing loss never triggers early stopping."""
    es = EarlyStopper(patience=3, min_delta=1e-5)
    losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    for i, v in enumerate(losses):
        stop = es.update(v)
        assert not stop, f"Stopped at index {i}, value {v}"
    assert es.counter == 0


def test_plateau_triggers_at_expected_step() -> None:
    """Flat plateau after improvement stops when counter reaches patience."""
    es = EarlyStopper(patience=3, min_delta=1e-5)
    sequence = [1.0, 0.5, 0.5, 0.5, 0.5]
    triggers: list[bool] = []
    for v in sequence:
        triggers.append(es.update(v))
    assert triggers == [False, False, False, False, True]
    assert es.counter == 3
    assert es.best == 0.5


def test_min_delta_treats_micro_improvement_as_no_improvement() -> None:
    """Improvements smaller than ``min_delta`` do not reset the counter."""
    es = EarlyStopper(patience=2, min_delta=1e-3)
    # best becomes 1.0
    assert es.update(1.0) is False
    # 0.9999 is within min_delta of 1.0 — not an improvement.
    assert es.update(0.9999) is False
    assert es.counter == 1
    # Another tiny drop — still within min_delta — counter hits patience.
    assert es.update(0.9998) is True
    assert es.counter == 2
    # Best was never updated past 1.0.
    assert es.best == 1.0


def test_improvement_resets_counter() -> None:
    """Intermittent improvements reset the counter and prevent stopping."""
    es = EarlyStopper(patience=3, min_delta=1e-5)
    sequence = [
        1.0,   # best=1.0
        1.0,   # counter=1
        1.0,   # counter=2
        0.5,   # IMPROVEMENT, best=0.5, counter=0
        0.5,   # counter=1
        0.4,   # IMPROVEMENT, best=0.4, counter=0
        0.4,   # counter=1
        0.4,   # counter=2
    ]
    for v in sequence:
        assert es.update(v) is False
    assert es.counter == 2
    assert es.best == 0.4


def test_noisy_loss_with_drift_triggers_at_correct_step() -> None:
    """Rising loss after a best value accumulates counter until patience."""
    es = EarlyStopper(patience=3, min_delta=1e-5)
    sequence = [
        1.00,    # best=1.0, counter=0
        0.99,    # best=0.99, counter=0
        0.985,   # best=0.985, counter=0
        0.984,   # best=0.984, counter=0
        0.985,   # not improvement, counter=1
        0.986,   # counter=2
        0.987,   # counter=3 == patience → stop
    ]
    expected_should_stop = [False, False, False, False, False, False, True]
    actual = [es.update(v) for v in sequence]
    assert actual == expected_should_stop
    assert es.best == 0.984


def test_once_stopped_stays_stopped() -> None:
    """Once ``should_stop`` is True it stays True, even if loss improves later."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    es.update(1.0)
    es.update(1.0)
    assert es.update(1.0) is True   # patience reached
    assert es.update(0.0001) is True  # huge improvement: still stopped
    # But best DOES get updated on the late improvement, because the
    # update is unconditional (caller decides whether to keep going).
    assert es.best == 0.0001


def test_patience_one_triggers_on_first_non_improvement() -> None:
    """Patience 1 stops on the first non-improvement after an initial best."""
    es = EarlyStopper(patience=1, min_delta=1e-5)
    assert es.update(1.0) is False   # best=1.0
    assert es.update(1.0) is True    # one non-improvement → stop


def test_first_update_always_improves_relative_to_infinite_best() -> None:
    """Any finite first value beats the initial ``inf`` best."""
    es = EarlyStopper(patience=2, min_delta=1e-5)
    huge_value = 1e30
    assert es.update(huge_value) is False
    assert es.best == huge_value
    assert es.counter == 0
