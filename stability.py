"""Local stability of the positive-shortage equilibrium (delta > 0).

At delta=0 the expressions describe the formal linear equation, not a
linearization valid in a full neighborhood of the clipped equilibrium.
"""

from math import acos, exp, inf, isfinite, pi, sqrt

import numpy as np
from scipy.special import lambertw


def _validate(alpha, delta):
    if not all(isfinite(v) for v in (alpha, delta)) or alpha <= 0 or delta < 0:
        raise ValueError("Require finite alpha > 0 and delta >= 0")


def critical_delay(alpha, delta):
    _validate(alpha, delta)
    if alpha <= delta:
        return inf
    return acos(-delta / alpha) / sqrt(alpha**2 - delta**2)


def hopf_frequency(alpha, delta):
    _validate(alpha, delta)
    if alpha <= delta:
        raise ValueError("Require alpha > delta")
    return sqrt(alpha**2 - delta**2)


def critical_period(alpha, delta):
    return 2 * pi / hopf_frequency(alpha, delta) if alpha > delta else inf


def stability_regime(alpha, delta, tau, tol=1e-9):
    if not isfinite(tau) or tau < 0:
        raise ValueError("Require finite tau >= 0")
    threshold = critical_delay(alpha, delta)
    if abs(tau - threshold) <= tol:
        return "critical"
    return "stable" if tau < threshold else "unstable"


def dominant_root(alpha, delta, tau):
    """Rightmost root of lambda+delta+alpha*exp(-lambda*tau)=0.

    For real negative Lambert W arguments, W0 has maximal real part;
    the conjugate branch can have the same real part.
    """
    _validate(alpha, delta)
    if not isfinite(tau) or tau < 0:
        raise ValueError("Require finite tau >= 0")
    if tau == 0:
        return complex(-alpha - delta)
    z = -alpha * tau * exp(delta * tau)
    w = -1.0 if abs(z + 1 / np.e) < 1e-15 else lambertw(complex(z), 0)
    return complex(w / tau - delta)


def plot_stability(out, alpha, delta, tau_max=4.0, historical=None):
    """Plot dimensional/nondimensional boundaries and the dominant root."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = np.linspace(max(delta * 1.001, 0.02), max(3.0, alpha * 1.5), 600)
    tc = np.array([critical_delay(x, delta) for x in a])
    # Parameterize nondimensional boundary by r=Delta/kappa=delta/alpha.
    r = np.linspace(0, 0.97, 600)
    kappa = np.arccos(-r) / np.sqrt(1 - r * r)
    Delta = r * kappa
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].fill_between(
        a, 0, np.minimum(tc, tau_max), alpha=0.15, color="C0", label="Stable"
    )
    ax[0].fill_between(
        a, np.minimum(tc, tau_max), tau_max, alpha=0.15, color="C3", label="Unstable"
    )
    ax[0].plot(a, tc, color="black", label="Critical delay")
    if historical is not None:
        ax[0].axhspan(
            historical[0],
            historical[1],
            color="gray",
            alpha=0.18,
            label="Observed annual mean range",
        )
    ax[0].axvline(alpha, ls=":", color="black", label="Baseline responsiveness")
    ax[0].set(
        xlabel="Responsiveness alpha (1/year)",
        ylabel="Delay (years)",
        ylim=(0, tau_max),
        title=f"Dimensional boundary (delta={delta:g})",
    )
    ax[0].legend(fontsize=8)
    ax[1].plot(Delta, kappa, color="black", label="Critical boundary")
    ax[1].fill_between(Delta, 0, kappa, alpha=0.15, color="C0", label="Stable")
    ax[1].fill_between(
        Delta, kappa, 6, where=kappa <= 6, alpha=0.15, color="C3", label="Unstable"
    )
    tau_line = np.linspace(0, tau_max, 100)
    ax[1].plot(
        delta * tau_line, alpha * tau_line, ls="--", label="Baseline delay sweep"
    )
    ax[1].set(
        xlabel="Delta = delta*tau",
        ylabel="kappa = alpha*tau",
        xlim=(0, 4),
        ylim=(0, 6),
        title="Dimensionless stability boundary",
    )
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stability_boundary.png", dpi=180)
    plt.close(fig)
    taus = np.linspace(0, tau_max, 401)
    roots = np.array([dominant_root(alpha, delta, t) for t in taus])
    pd.DataFrame(
        dict(tau_years=taus, real_per_year=roots.real, imaginary_per_year=roots.imag)
    ).to_csv(out / "characteristic_roots.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(taus, roots.real, label="Rightmost real part")
    ax.axhline(0, color="black", lw=0.8)
    critical = critical_delay(alpha, delta)
    if critical <= tau_max:
        ax.axvline(
            critical, ls="--", color="C3", label=f"Critical delay = {critical:.3f} yr"
        )
    ax.set(
        xlabel="Delay (years)",
        ylabel="Growth rate (1/year)",
        title="Analytical characteristic root",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "characteristic_roots.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    from config import ALPHA, DELTA, TAU_MAX

    print(f"Critical delay: {critical_delay(ALPHA, DELTA):.6f} years")
    print(f"Critical period: {critical_period(ALPHA, DELTA):.6f} years")
    plot_stability("results", ALPHA, DELTA, TAU_MAX)
