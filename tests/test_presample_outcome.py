"""The deciding rule of the 1996-2007 blind test (runs/v8/preregistration_presample.json)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volregime.evaluation.verdict import (CONFIRMED, NOT_CONFIRMED, REVERSED, fold_gains, fold_test, presample_outcome,
                                          presample_verdicts)


def test_fold_gains_average_days_first():
    # fold 1: day A has two symbols, day B one; the fold gain is the mean of the two daily means
    dates = pd.to_datetime(["2000-01-03", "2000-01-03", "2000-01-04", "2000-01-05"])
    folds = np.array([1, 1, 1, 2])
    candidate = np.array([1.0, 3.0, 1.0, 0.0])
    reference = np.array([2.0, 2.0, 2.0, 1.0])     # differences: day A mean 0, day B 1, fold 2: 1
    gains = fold_gains(candidate, reference, dates, folds)
    assert gains.to_dict() == {1: 0.5, 2: 1.0}


def test_fold_test_is_the_equal_weighted_cosine_test():
    gains = pd.Series([0.1, 0.3, -0.1, 0.2, 0.05, 0.15, 0.0, 0.12, -0.02, 0.07, 0.2, 0.04], index=range(-12, 0))
    out = fold_test(gains, df=4)
    x, k = gains.to_numpy(), len(gains)
    cosines = [np.sqrt(2 / k) * np.cos(np.pi * j * (np.arange(1, k + 1) - 0.5) / k) for j in range(1, 5)]
    omega = np.mean([(c @ x) ** 2 for c in cosines])
    t = np.sqrt(k) * x.mean() / np.sqrt(omega)
    assert out["gain"] == pytest.approx(x.mean())
    assert out["se"] == pytest.approx(np.sqrt(omega / k))
    assert out["t"] == pytest.approx(t) and out["p"] == pytest.approx(2 * stats.t.sf(abs(t), 4))
    assert out["df"] == 4
    assert out["without_largest"] == pytest.approx(gains.drop(index=-11).mean())     # -11 holds 0.3, the largest gain
    assert out["without_smallest"] == pytest.approx(gains.drop(index=-10).mean())    # -10 holds -0.1
    assert out["first_half"] == pytest.approx(x[:6].mean()) and out["second_half"] == pytest.approx(x[6:].mean())
    assert out["folds"] == 12 and out["folds_better"] == 9          # 0.0 is not a gain


def test_odd_fold_count_gives_the_later_half_the_extra_fold():
    out = fold_test(pd.Series([1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 2.0, 2.0]), df=4)
    assert out["first_half"] == pytest.approx(np.mean([1, 1, 1, 5])) and out["second_half"] == pytest.approx(np.mean([5, 5, 5, 2, 2]))


def test_fold_test_holds_its_size_when_folds_are_correlated():
    rng = np.random.default_rng(3)
    rejections = 0
    for _ in range(4000):
        e = rng.standard_normal(38)
        x = np.empty(38)
        x[0] = e[0]
        for k in range(1, 38):
            x[k] = 0.15 * x[k - 1] + e[k]
        rejections += fold_test(pd.Series(x))["p"] < 0.05
    assert rejections / 4000 < 0.065          # a plain t-test over these folds rejects about 9%


def test_one_spike_fold_does_not_confirm():
    row = {"gain": 0.05, "without_largest": -0.01, "without_smallest": 0.06, "first_half": 0.08, "second_half": 0.02}
    assert presample_outcome(**row, p_holm=0.001) == NOT_CONFIRMED
    assert presample_outcome(**{**row, "without_largest": 0.01}, p_holm=0.001) == CONFIRMED
    assert presample_outcome(**{**row, "without_largest": 0.01}, p_holm=0.06) == NOT_CONFIRMED


def test_reversed_is_the_mirror():
    row = {"gain": -0.05, "without_largest": -0.06, "without_smallest": -0.02, "first_half": -0.01, "second_half": -0.09}
    assert presample_outcome(**row, p_holm=0.01) == REVERSED
    assert presample_outcome(**{**row, "first_half": 0.01}, p_holm=0.01) == NOT_CONFIRMED
    assert presample_outcome(**{**row, "without_smallest": 0.001}, p_holm=0.01) == NOT_CONFIRMED


def test_verdicts_use_holm_over_the_claims():
    rng = np.random.default_rng(0)
    strong = pd.Series(0.1 + 0.01 * rng.standard_normal(38), index=range(-38, 0))
    weak = pd.Series(0.004 + 0.01 * rng.standard_normal(38), index=range(-38, 0))     # p near 0.02-0.04 alone
    out = presample_verdicts({"G1": strong, "G2": weak})
    p_weak = fold_test(weak)["p"]
    assert out["G2"]["p_holm"] == pytest.approx(max(p_weak, 2 * fold_test(strong)["p"]))   # Holm: the larger p is not doubled
    assert out["G1"]["outcome"] == CONFIRMED
    assert out["G1"]["p_holm"] == pytest.approx(min(1.0, 2 * fold_test(strong)["p"]))
