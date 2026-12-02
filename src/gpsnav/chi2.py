"""Chi-square CDF / quantile without scipy (regularised incomplete gamma)."""
import math


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x)."""
    if x <= 0.0:
        return 0.0
    lg = math.lgamma(a)
    if x < a + 1.0:                      # series
        term = 1.0 / a
        total = term
        n = 1
        while abs(term) > abs(total) * 1e-16 and n < 10000:
            term *= x / (a + n)
            total += term
            n += 1
        return total * math.exp(-x + a * math.log(x) - lg)
    tiny = 1e-300                        # continued fraction for Q (modified Lentz)
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    q = math.exp(-x + a * math.log(x) - lg) * h
    return 1.0 - q


def cdf(x: float, dof: float) -> float:
    return _gammainc_lower(dof / 2.0, x / 2.0)


def ppf(p: float, dof: float) -> float:
    """Chi-square quantile by bisection (accurate to ~1e-10 relative)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = 0.0, max(1.0, dof)
    while cdf(hi, dof) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
