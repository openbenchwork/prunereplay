"""Shared fixtures for offline unit tests."""

from __future__ import annotations

import numpy as np
import optuna
import pytest

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture()
def synthetic_curves() -> tuple[np.ndarray, np.ndarray]:
    """16 synthetic 50-epoch curves with varying learning speeds and cumulative times."""
    rng = np.random.default_rng(7)
    n_curves, n_epochs = 16, 50
    epochs = np.arange(n_epochs, dtype=float)
    curves = np.empty((n_curves, n_epochs), dtype=float)
    for i in range(n_curves):
        ceiling = 60.0 + (i % 5) * 6.0
        speed = 3.0 + (i % 4) * 3.0
        noise = rng.normal(0.0, 0.4, size=n_epochs)
        curves[i] = np.clip(ceiling * (1.0 - np.exp(-epochs / speed)) + noise, 1.0, 99.0)
    # Slow starter that eventually wins: tests regret from pruning eventual winners.
    curves[-1, :5] = [2.0, 3.0, 4.0, 5.0, 6.0]
    curves[-1, 5:] = np.linspace(70.0, 97.0, n_epochs - 5)
    times = np.cumsum(rng.uniform(0.5, 2.0, size=(n_curves, n_epochs)), axis=1)
    return curves, times
