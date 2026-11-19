"""Analytical delay stability boundary for the proposed housing DDE.

Time in years; alpha and delta in inverse years. Constant-demand,
positive-shortage equilibrium only. This is a linear stability test,
not a nonlinear periodic-orbit continuation algorithm.
"""

from math import acos, inf, sqrt


def critical_delay(alpha: float, delta: float) -> float:
    """First imaginary-root crossing; infinity if stable at all finite delays."""
    if alpha <= 0 or delta < 0:
        raise ValueError("Require alpha > 0 and delta >= 0")
    if alpha <= delta:
        return inf
    return acos(-delta / alpha) / sqrt(alpha**2 - delta**2)


def hopf_frequency(alpha: float, delta: float) -> float:
    """Angular frequency at critical delay (radians/year)."""
    if alpha <= delta or delta < 0:
        raise ValueError("Require alpha > delta >= 0")
    return sqrt(alpha**2 - delta**2)


def stability_regime(alpha: float, delta: float, tau: float, tol=1e-9) -> str:
    if tau < 0:
        raise ValueError("Require tau >= 0")
    threshold = critical_delay(alpha, delta)
    if abs(tau - threshold) <= tol:
        return "critical"
    return "stable" if tau < threshold else "unstable"


if __name__ == "__main__":
    alpha, delta = 0.7, 0.05
    threshold = critical_delay(alpha, delta)
    print(f"alpha={alpha}, delta={delta}, critical tau={threshold:.6f} years")
    for tau in [6.1 / 12, 7.5 / 12, threshold * 0.9, threshold * 1.1]:
        print(f"tau={tau:.4f} years: {stability_regime(alpha, delta, tau)}")
