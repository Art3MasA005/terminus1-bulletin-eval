import pytest

from t1eval.stats import mcnemar_exact, paired, proportion_ci, quantile


def test_mcnemar_hand_computed():
    # n = 7 discordant, k = 1: 2 * (C(7,0) + C(7,1)) / 2^7 = 2 * 8 / 128
    assert mcnemar_exact(1, 6) == pytest.approx(0.125)
    assert mcnemar_exact(6, 1) == pytest.approx(0.125)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    # n = 10, k = 0: 2 / 1024
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_paired_counts_only_shared_items():
    a = {"i1": True, "i2": False, "i3": True, "i4": True}
    b = {"i1": False, "i2": True, "i3": True, "x": True}
    assert paired(a, b) == {"n": 3, "win": 1, "loss": 1, "tie": 1, "both_pass": 1, "both_fail": 0}


def test_bootstrap_ci_is_deterministic_and_brackets_the_rate():
    values = [True] * 30 + [False] * 20
    ci1 = proportion_ci(values)
    ci2 = proportion_ci(values)
    assert ci1 == ci2
    lo, hi = ci1
    assert lo < 0.6 < hi
    assert 0.4 < lo and hi < 0.8
    assert proportion_ci([]) is None
    assert proportion_ci([True] * 10) == (1.0, 1.0)


def test_quantile_linear():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile([5], 0.9) == 5
    assert quantile([], 0.5) is None
