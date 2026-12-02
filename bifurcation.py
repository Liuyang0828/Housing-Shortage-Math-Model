"""Numerical stability transition, using constant demand and perturbed history.

Finite-time extrema are not a formal periodic-orbit continuation. The model
is exactly linear near its positive-shortage equilibrium, so the root crossing
need not be a classical nondegenerate Hopf bifurcation.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from config import (
    BASELINE,
    PERTURBATION_FRACTION,
    STABILITY_DT,
    STABILITY_MAX_YEARS,
    STABILITY_SAMPLES,
    STABILITY_YEARS,
)
from model import simulate
from stability import critical_delay, critical_period, dominant_root, stability_regime


def growth_estimate(t, u, xstar, D0, period):
    """Fit log positive peak magnitudes while the trajectory is near equilibrium."""
    peaks, _ = find_peaks(u)
    valid = peaks[
        (t[peaks] >= period) & (u[peaks] > 1e-10 * D0) & (u[peaks] < 0.1 * xstar)
    ]
    # Exclude all peaks after the first nonlinear-scale excursion.
    hits = np.flatnonzero(np.abs(u) >= 0.1 * xstar)
    if hits.size:
        valid = valid[valid < hits[0]]
    if len(valid) < 4:
        return np.nan, len(valid)
    return float(np.polyfit(t[valid], np.log(u[valid]), 1)[0]), len(valid)


def simulate_regime(
    tau,
    params=BASELINE,
    dt=STABILITY_DT,
    horizon=None,
    max_years=STABILITY_MAX_YEARS,
    perturbation_fraction=PERTURBATION_FRACTION,
):
    p = replace(params, A=0.0)
    tc = critical_delay(p.alpha, p.delta)
    period = critical_period(p.alpha, p.delta)
    if not np.isfinite(tc):
        raise ValueError("This sweep requires alpha > delta for a finite crossing")
    root = dominant_root(p.alpha, p.delta, tau)
    regime = stability_regime(p.alpha, p.delta, tau)
    if horizon is None:
        # Aim for 10 e-folds, with a practical cap. Near-critical cases may remain unresolved.
        horizon = min(
            max_years,
            max(STABILITY_YEARS, 10 / max(abs(root.real), 1e-12), 12 * period),
        )
    if horizon < 8 * period:
        raise ValueError("Horizon must contain two four-period diagnostic windows")
    t, d, h, x, hstar = simulate(
        **p.as_kwargs(),
        tau=tau,
        years=horizon,
        dt=dt,
        perturbation=perturbation_fraction * p.D0,
        method="rk4",
    )
    u = h - hstar
    window = 4 * period
    late = u[t >= t[-1] - window]
    prior = u[(t >= t[-1] - 2 * window) & (t < t[-1] - window)]
    amp = float(np.ptp(late) / 2)
    prev = float(np.ptp(prior) / 2)
    drift = abs(amp - prev) / max(amp, prev, 1e-15 * p.D0)
    late_x = x[t >= t[-1] - window]
    clipped = bool(np.min(late_x) <= 0)
    if regime == "critical":
        status = "critical_finite_horizon"
    elif regime == "stable" and max(abs(late.min()), abs(late.max())) <= 1e-5 * p.D0:
        status = "decayed"
    elif regime == "unstable" and clipped and amp > 1e-5 * p.D0 and drift < 0.02:
        status = "stationary_nonzero_candidate"
    else:
        status = "unresolved_finite_horizon"
    growth, n_peaks = growth_estimate(t, u, p.D0 - hstar, p.D0, period)
    return dict(
        tau_years=tau,
        tau_months=12 * tau,
        critical_delay_years=tc,
        stability_regime=regime,
        alpha=p.alpha,
        delta=p.delta,
        D0=p.D0,
        perturbation_fraction=perturbation_fraction,
        dt_years=float(t[1] - t[0]),
        horizon_years=float(t[-1]),
        window_years=window,
        analytical_growth_per_year=root.real,
        numerical_growth_per_year=growth,
        growth_fit_peak_count=n_peaks,
        late_min_deviation=float(late.min()),
        late_max_deviation=float(late.max()),
        late_half_range=amp,
        prior_half_range=prev,
        relative_amplitude_drift=drift,
        clipping_active_in_late_window=clipped,
        numerical_status=status,
    ), (t, u)


def run_bifurcation(out="results", *, params=BASELINE, quick=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tc = critical_delay(params.alpha, params.delta)
    if not np.isfinite(tc):
        raise ValueError("No finite critical delay for this parameter pair")
    factors = np.unique(
        np.r_[
            np.linspace(0.5, 1.75, 17 if quick else STABILITY_SAMPLES),
            0.9,
            0.98,
            1.0,
            1.02,
            1.1,
        ]
    )
    rows = []
    trajectories = {}
    for f in factors:
        row, path = simulate_regime(float(f * tc), params=params)
        rows.append(row)
        if any(np.isclose(f, g, rtol=0, atol=1e-10) for g in (0.9, 1.0, 1.1)):
            trajectories[round(float(f), 2)] = path
    df = pd.DataFrame(rows)
    df.to_csv(out / "bifurcation_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for status, group in df.groupby("numerical_status"):
        color = {
            "decayed": "C0",
            "stationary_nonzero_candidate": "C2",
            "critical_finite_horizon": "C1",
            "unresolved_finite_horizon": "C3",
        }[status]
        marker = "x" if "unresolved" in status else "o"
        ax.scatter(
            group.tau_years,
            group.late_max_deviation,
            s=22,
            c=color,
            marker=marker,
            label=status.replace("_", " "),
        )
        ax.scatter(
            group.tau_years, group.late_min_deviation, s=22, c=color, marker=marker
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(tc, color="black", ls="--", label="Analytical critical delay")
    ax.set(
        xlabel="Construction delay (years)",
        ylabel="Late-window extrema of H - H*",
        title="Finite-time numerical stability transition",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bifurcation_diagram.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharey=True)
    for ax, (factor, (t, u)) in zip(axes, sorted(trajectories.items())):
        ax.plot(t, u, lw=1)
        ax.axhline(0, color="black", lw=0.7)
        ax.set(
            ylabel="H - H*",
            title=f"Delay = {factor:.2f} × critical ({factor * tc:.3f} yr)",
        )
    axes[-1].set_xlabel("Time (years)")
    fig.tight_layout()
    fig.savefig(out / "stability_regimes.png", dpi=180)
    plt.close(fig)
    # Refinement at representative points; compare growth rate and late extrema.
    refinement = []
    for f in (0.9, 1.0, 1.1):
        ref = df.iloc[np.argmin(np.abs(df.tau_years - f * tc))]
        for step in (STABILITY_DT, STABILITY_DT / 2, STABILITY_DT / 4):
            row, _ = simulate_regime(
                f * tc, params=params, dt=step, horizon=float(ref.horizon_years)
            )
            refinement.append(row)
    pd.DataFrame(refinement).to_csv(out / "bifurcation_convergence.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df.tau_years, df.analytical_growth_per_year, label="Analytical root")
    ax.scatter(
        df.tau_years, df.numerical_growth_per_year, s=18, label="Numerical peak fit"
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(tc, color="gray", ls="--")
    ax.set(
        xlabel="Delay (years)",
        ylabel="Growth rate (1/year)",
        title="Local growth rate comparison",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "growth_rate_validation.png", dpi=180)
    plt.close(fig)
    return df


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    run_bifurcation(args.out, quick=args.quick)
