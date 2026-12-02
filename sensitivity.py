"""Finite-horizon demand-shock sweeps, not calibrated predictions."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    ALPHAS,
    AMPLITUDES,
    BASELINE,
    DELTAS,
    DT,
    RHOS,
    SHOCK_YEARS,
    TAU_MAX,
    TAU_SAMPLES,
)
from metrics import scenario_metrics


def run_sensitivity(
    out="results", *, params=BASELINE, historical=None, reference_tau=None, quick=False
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    taus = np.linspace(0, TAU_MAX, 41 if quick else TAU_SAMPLES)
    extras = []
    if historical is not None:
        extras.extend(np.linspace(*historical, 13))
    if reference_tau is not None:
        extras.extend([reference_tau, 2 * reference_tau])
    taus = np.unique(np.round(np.r_[taus, extras], 12))
    experiments = [("baseline", 0.0, params)]
    for name, values in [
        ("alpha", ALPHAS),
        ("delta", DELTAS),
        ("rho", RHOS),
        ("A", AMPLITUDES),
    ]:
        experiments.extend(
            (name, value, replace(params, **{name: value}))
            for value in values
            if value != getattr(params, name)
        )
    rows = []
    for family, value, p in experiments:
        for tau in taus:
            row, _ = scenario_metrics(
                f"{family}={value:g}", float(tau), params=p, years=SHOCK_YEARS, dt=DT
            )
            row.update(
                family=family,
                varied_value=value if family != "baseline" else np.nan,
                within_observed_annual_mean_range=(
                    historical[0] - 1e-12 <= tau <= historical[1] + 1e-12
                )
                if historical
                else False,
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sensitivity_metrics.csv", index=False)
    base = df[df.family == "baseline"]
    panels = [
        ("peak_excess_shortage", "Peak excess shortage"),
        ("cumulative_positive_excess_shortage", "Cumulative excess shortage"),
        ("excess_shortage_duration_years", "Excess shortage duration (yr)"),
        ("max_actual_housing_surplus", "Maximum actual surplus"),
        ("actual_surplus_duration_years", "Actual surplus duration (yr)"),
        ("recovery_years", "Recovery time (yr)"),
    ]

    def annotate(ax, critical=None):
        if historical is not None:
            ax.axvspan(
                12 * historical[0],
                12 * historical[1],
                color="gray",
                alpha=0.17,
                label="Observed annual mean range",
            )
        if reference_tau is not None:
            ax.axvline(
                12 * reference_tau, color="gray", ls=":", label="Latest observed mean"
            )
        if critical is not None and critical <= TAU_MAX:
            ax.axvline(
                12 * critical, color="C3", ls="--", label="Local stability threshold"
            )
        ax.set_xlabel("Delay (months)")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (key, label) in zip(axes.flat, panels):
        ax.plot(base.tau_months, base[key])
        annotate(ax, float(base.critical_delay_years.iloc[0]))
        if key == "recovery_years":
            unresolved = base[~base.recovered_within_horizon]
            ax.scatter(
                unresolved.tau_months,
                np.full(len(unresolved), SHOCK_YEARS),
                marker="x",
                s=20,
                color="C3",
                label="Not recovered by horizon",
            )
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(
        f"Delay sensitivity: baseline parameters, {SHOCK_YEARS:g}-year horizon"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / "delay_metrics.png", dpi=180)
    plt.close(fig)
    for key, title, filename in [
        (
            "cumulative_positive_excess_shortage",
            "Cumulative excess shortage",
            "parameter_sensitivity_burden.png",
        ),
        (
            "excess_shortage_duration_years",
            "Excess shortage duration (years)",
            "parameter_sensitivity_duration.png",
        ),
        (
            "peak_excess_shortage",
            "Peak excess shortage",
            "parameter_sensitivity_peak.png",
        ),
        (
            "recovery_years",
            "Recovery time (years)",
            "parameter_sensitivity_recovery.png",
        ),
        (
            "max_actual_housing_surplus",
            "Maximum actual surplus",
            "parameter_sensitivity_surplus.png",
        ),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, family in zip(axes.flat, ["alpha", "delta", "rho", "A"]):
            ax.plot(
                base.tau_months,
                base[key],
                label=f"{family}={getattr(params, family):g} (baseline)",
                color="black",
                lw=2,
            )
            for value, subset in df[df.family == family].groupby("varied_value"):
                ax.plot(subset.tau_months, subset[key], label=f"{family}={value:g}")
            if key == "recovery_years":
                ax.set_ylim(bottom=0, top=SHOCK_YEARS * 1.05)
            annotate(ax)
            ax.set_ylabel(title)
            ax.set_title(f"Vary {family}")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
        fig.suptitle(
            f"{title}: one-at-a-time sensitivity ({SHOCK_YEARS:g}-year horizon)"
        )
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)
    return df


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    run_sensitivity(args.out, quick=args.quick)
