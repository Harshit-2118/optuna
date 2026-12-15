import sys

import numpy as np
import pytest

import optuna


@pytest.mark.parametrize("high", [1e308, sys.float_info.max])
def test_wide_finite_span(high):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    xs = [study.ask().suggest_float("x", -high, high) for _ in range(20)]
    assert all(np.isfinite(x) and -high <= x <= high for x in xs)
    assert min(xs) < 0 < max(xs)


def test_seeded_normal_interval():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    assert study.ask().suggest_float("x", -1, 1) == np.random.RandomState(42).uniform(-1, 1)
