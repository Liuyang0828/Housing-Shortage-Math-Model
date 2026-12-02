"""Run housing delay experiments and generate reproducible results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bifurcation import run_bifurcation
from census import COLUMNS, delay_years, load_census
from config import BASELINE, DT, RECOVERY_EPS, SHOCK_YEARS, TAU_MAX
from data import load_annual, load_context
from metrics import scenario_metrics
from sensitivity import run_sensitivity
from stability import critical_delay, critical_period, plot_stability

ROOT = Path(__file__).resolve().parent


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=180)
    plt.close(fig)


def observed_data(mode, snapshot, refresh=False):
    if mode == "none":
        return None, None
    if mode == "snapshot" or (mode == "auto" and snapshot.is_file() and not refresh):
        df = pd.read_csv(snapshot).sort_values("year")
        required = {"year", "starts", "completions", *COLUMNS}
        if not required.issubset(df.columns) or df.year.duplicated().any():
            raise ValueError("Invalid observed snapshot columns or duplicate years")
        return df, "supplied_annual_comparison_snapshot"
    annual = load_annual(ROOT / "data/housing_annual.csv", refresh=refresh)
    census = load_census(
        ROOT / "data/census_annual.csv", ROOT / "data/census", refresh=refresh
    )
    df = annual.merge(
        census, on="year", how="outer", validate="one_to_one"
    ).sort_values("year")
    return df, "local_Census_and_FRED_loader"


def run_data_analysis(out, observed, context_csv=None):
    if observed is not None:
        observed.to_csv(out / "annual_comparison.csv", index=False)
        recent = observed.dropna(subset=["starts", "completions"]).tail(10)
        if not recent.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(recent.year, recent.starts, marker="o", label="Starts")
            ax.plot(recent.year, recent.completions, marker="o", label="Completions")
            ax.set(
                xlabel="Year",
                ylabel="Housing units/year (approx.)",
                title="US privately owned housing construction",
            )
            ax.legend()
            save_figure(fig, out, "observed_construction.png")
        measured = observed.dropna(subset=["start_to_completion_months"])
        if not measured.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(
                measured.year, measured.start_to_completion_months, marker="o", ms=3
            )
            ax.set(
                xlabel="Year",
                ylabel="Months",
                title="Census start-to-completion: single-unit buildings built for sale",
            )
            save_figure(fig, out, "observed_construction_duration.png")
            summary = measured.start_to_completion_months.describe().to_dict()
            summary.update(
                first_year=int(measured.year.min()), last_year=int(measured.year.max())
            )
            pd.DataFrame([summary]).to_csv(
                out / "observed_duration_summary.csv", index=False
            )
    if context_csv is not None:
        ctx = load_context(context_csv)
        ctx.to_csv(out / "household_stock_context.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(ctx.year, ctx.households / 1e6, label="Households")
        ax.plot(ctx.year, ctx.housing_units / 1e6, label="Housing units")
        ax.set(
            xlabel="Year",
            ylabel="Millions of units / households",
            title="Contextual proxies (not observed shortage)",
        )
        ax.legend()
        save_figure(fig, out, "household_stock_context.png")


def get_delays(observed):
    measured = (
        None
        if observed is None
        else observed.dropna(subset=["start_to_completion_months"])
    )
    if measured is None or measured.empty:
        return None, None, None
    measured = measured.sort_values("year")
    if (measured.start_to_completion_months <= 0).any():
        raise ValueError("Observed durations must be positive")
    latest = measured.iloc[-1]
    return (
        delay_years(latest),
        int(latest.year),
        (
            measured.start_to_completion_months.min() / 12,
            measured.start_to_completion_months.max() / 12,
        ),
    )


def run_baseline_scenarios(out, reference_tau=None, reference_year=None):
    if reference_tau is None:
        scenarios = [
            ("No delay", 0.0),
            ("Illustrative 6 months", 0.5),
            ("Illustrative 12 months", 1.0),
        ]
    else:
        scenarios = [
            ("No delay", 0.0),
            (
                f"{reference_year} duration: {12 * reference_tau:.1f} months",
                reference_tau,
            ),
            (
                f"Double {reference_year}: {24 * reference_tau:.1f} months",
                2 * reference_tau,
            ),
        ]
    rows = []
    paths = {}
    timeseries = []
    for label, tau in scenarios:
        row, path = scenario_metrics(
            label, tau, params=BASELINE, years=SHOCK_YEARS, dt=DT
        )
        rows.append(row)
        paths[label] = path
        t, d, h, x, e = path
        timeseries.append(
            pd.DataFrame(
                dict(
                    scenario=label,
                    tau_years=tau,
                    time_years=t,
                    demand=d,
                    stock=h,
                    imbalance=x,
                    excess_shortage=e,
                    actual_surplus=np.maximum(-x, 0),
                )
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "baseline_metrics.csv", index=False)
    pd.concat(timeseries, ignore_index=True).to_csv(
        out / "baseline_timeseries.csv", index=False
    )
    for kind, filename, ylabel, title in [
        (
            "excess",
            "baseline_excess_shortage.png",
            "Excess shortage (X - X*)",
            "Demand shock: excess shortage",
        ),
        (
            "surplus",
            "baseline_actual_surplus.png",
            "Actual surplus max(H - D, 0)",
            "Demand shock: actual housing surplus",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for label, (t, d, h, x, e) in paths.items():
            ax.plot(t, e if kind == "excess" else np.maximum(-x, 0), label=label)
        if kind == "excess":
            ax.axhline(0, color="black", lw=0.8)
            for threshold in (-RECOVERY_EPS * BASELINE.D0, RECOVERY_EPS * BASELINE.D0):
                ax.axhline(threshold, ls=":", color="gray", lw=0.8)
        ax.set(
            xlabel="Years after demand shock",
            ylabel=ylabel,
            title=title,
            xlim=(0, min(14, SHOCK_YEARS)),
        )
        ax.legend()
        save_figure(fig, out, filename)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, (t, d, h, x, e) in paths.items():
        ax.plot(t, e, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(
        xlabel="Years after demand shock",
        ylabel="Excess shortage (X - X*)",
        title="Construction delay sensitivity",
    )
    ax.legend()
    save_figure(fig, out, "delay_sensitivity.png")
    convergence = []
    for label, tau in scenarios:
        ref, ref_path = scenario_metrics(label, tau, dt=DT / 2)
        for step in (DT * 4, DT * 2, DT):
            row, path = scenario_metrics(label, tau, dt=step)
            error = np.max(
                np.abs(path[-1] - np.interp(path[0], ref_path[0], ref_path[-1]))
            )
            convergence.append(
                dict(
                    scenario=label,
                    dt_years=step,
                    reference_dt=DT / 2,
                    max_abs_excess_path_error=float(error),
                    burden=row["cumulative_positive_excess_shortage"],
                    reference_burden=ref["cumulative_positive_excess_shortage"],
                    recovery_years=row["recovery_years"],
                    reference_recovery_years=ref["recovery_years"],
                )
            )
    pd.DataFrame(convergence).to_csv(out / "baseline_convergence.csv", index=False)
    print(
        df[
            [
                "scenario",
                "peak_excess_shortage",
                "cumulative_positive_excess_shortage",
                "excess_shortage_duration_years",
                "recovery_years",
                "max_actual_housing_surplus",
            ]
        ].to_string(index=False),
        flush=True,
    )
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--analysis",
        choices=["all", "data", "baseline", "sensitivity", "stability", "bifurcation"],
        default="all",
    )
    p.add_argument(
        "--data-mode", choices=["auto", "snapshot", "live", "none"], default="auto"
    )
    p.add_argument(
        "--observed-csv", type=Path, default=ROOT / "data/observed_snapshot.csv"
    )
    p.add_argument(
        "--context-csv",
        type=Path,
        help="Optional annual household and total stock proxy counts",
    )
    p.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh live data caches (requires source workbooks and network)",
    )
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument(
        "--quick", action="store_true", help="Reduced sweep grids for smoke testing"
    )
    args = p.parse_args()
    if args.refresh and args.data_mode in ("snapshot", "none"):
        p.error("--refresh requires --data-mode auto or live")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    observed, source = observed_data(args.data_mode, args.observed_csv, args.refresh)
    tau, year, historical = get_delays(observed)
    tc = critical_delay(BASELINE.alpha, BASELINE.delta)
    meta = dict(
        parameters=BASELINE.as_kwargs(),
        dt_years=DT,
        shock_horizon_years=SHOCK_YEARS,
        recovery_epsilon_fraction_D0=RECOVERY_EPS,
        observed_source=source,
        observed_snapshot=str(args.observed_csv)
        if source == "supplied_annual_comparison_snapshot"
        else None,
        reference_delay_years=tau,
        reference_year=year,
        historical_delay_range_years=historical,
        critical_delay_years=tc,
        critical_period_years=critical_period(BASELINE.alpha, BASELINE.delta),
        quick=args.quick,
        analysis=args.analysis,
        context_csv=str(args.context_csv) if args.context_csv else None,
    )
    (out / f"run_metadata_{args.analysis}.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(
        f"Observed source: {source}; reference delay: {tau}; critical delay: {tc:.6f} years",
        flush=True,
    )
    if args.analysis in ("all", "data"):
        run_data_analysis(out, observed, args.context_csv)
    if args.analysis in ("all", "baseline"):
        run_baseline_scenarios(out, tau, year)
    if args.analysis in ("all", "sensitivity"):
        print("Running demand-shock sensitivity...", flush=True)
        run_sensitivity(out, historical=historical, reference_tau=tau, quick=args.quick)
    if args.analysis in ("all", "stability", "bifurcation"):
        plot_stability(out, BASELINE.alpha, BASELINE.delta, TAU_MAX, historical)
    if args.analysis in ("all", "bifurcation"):
        print("Running constant-demand stability sweep...", flush=True)
        run_bifurcation(out, quick=args.quick)
    print(f"Saved outputs: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
