"""Statistics, stdlib only (no numpy). Fixed seeds: every number reproduces.

proportion_ci   percentile bootstrap 95% CI of a pass rate
paired          win / tie / loss of model A vs model B on the same items
mcnemar_exact   two-sided exact McNemar test on the discordant pairs
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

DEFAULT_SEED = 20261211
DEFAULT_BOOT = 10_000


def rate(values: Sequence[bool]) -> float | None:
    return None if not values else sum(values) / len(values)


def proportion_ci(
    values: Sequence[bool], *, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED, alpha: float = 0.05
) -> tuple[float, float] | None:
    n = len(values)
    if n == 0:
        return None
    rng = random.Random(seed)
    k = sum(values)
    # Resampling n Bernoulli draws with p = k/n is the same distribution as
    # resampling the items; sampling binomially keeps 10k reps fast.
    p = k / n
    stats = sorted(sum(rng.random() < p for _ in range(n)) / n for _ in range(n_boot))
    lo = stats[int(math.floor((alpha / 2) * n_boot))]
    hi = stats[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return lo, hi


def paired(a: Mapping[str, bool], b: Mapping[str, bool]) -> dict[str, int]:
    """Win/tie/loss of A vs B over the items both have a binary result for."""
    shared = sorted(set(a) & set(b))
    win = sum(1 for k in shared if a[k] and not b[k])
    loss = sum(1 for k in shared if b[k] and not a[k])
    return {
        "n": len(shared),
        "win": win,
        "loss": loss,
        "tie": len(shared) - win - loss,
        "both_pass": sum(1 for k in shared if a[k] and b[k]),
        "both_fail": sum(1 for k in shared if not a[k] and not b[k]),
    }


def mcnemar_exact(win: int, loss: int) -> float:
    """Two-sided exact p-value: P(X <= min) * 2 under Binomial(win+loss, 0.5)."""
    n = win + loss
    if n == 0:
        return 1.0
    k = min(win, loss)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def quantile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation quantile (numpy's default), for latency p50/p90."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
