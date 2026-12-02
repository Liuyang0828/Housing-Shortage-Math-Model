"""Pure trajectory diagnostics plus backward-compatible baseline wrappers."""

import numpy as np
from scipy.integrate import trapezoid

from config import (
    BASELINE,
    DT,
    RECOVERY_EPS,
    SHOCK_YEARS,
)
from model import simulate
from stability import critical_delay, stability_regime

YEARS = SHOCK_YEARS


def recovery_time(t, excess, eps=0.01):
    """First sampled time after last violation; NaN if still outside at end.

    This is a finite-horizon diagnostic, not a guarantee of future recovery.
    """
    violations = np.flatnonzero(np.abs(excess) > eps)
    if not violations.size:
        return float(t[0])
    i = int(violations[-1]) + 1
    return float(t[i]) if i < len(t) else float("nan")


def duration_above(t, y, threshold=0.0):
    """Duration above threshold using linear interpolation of crossings."""
    t, y = np.asarray(t), np.asarray(y) - threshold
    left, right = y[:-1], y[1:]
    fraction = ((left > 0) & (right > 0)).astype(float)
    crossing = (left > 0) != (right > 0)
    fraction[crossing] = np.maximum(left[crossing], right[crossing]) / np.abs(
        right[crossing] - left[crossing]
    )
    return float(np.dot(np.diff(t), fraction))


def compute_metrics(t, demand, stock, imbalance, Hstar, D0, eps=RECOVERY_EPS):
    """All metrics use stock units; eps is a fraction of reference demand D0."""
    t, imbalance = np.asarray(t), np.asarray(imbalance)
    if D0 <= 0 or eps <= 0 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Positive D0, eps and increasing time grid required")
    xstar = D0 - Hstar
    e = imbalance - xstar
    tol = eps * D0
    recovery = recovery_time(t, e, tol)
    surplus = np.maximum(-imbalance, 0)
    tail = e[t >= t[-1] - min(10.0, (t[-1] - t[0]) / 2)]
    return {
        "peak_excess_shortage": float(np.max(e)),
        "peak_actual_shortage": float(np.max(np.maximum(imbalance, 0))),
        "peak_time_years": float(t[np.argmax(e)]),
        "cumulative_positive_excess_shortage": float(trapezoid(np.maximum(e, 0), t)),
        "excess_shortage_duration_years": duration_above(t, e, tol),
        "actual_shortage_duration_years": duration_above(t, imbalance),
        "cumulative_actual_shortage": float(trapezoid(np.maximum(imbalance, 0), t)),
        "min_excess_shortage": float(np.min(e)),
        "max_actual_housing_surplus": float(np.max(surplus)),
        "actual_surplus_duration_years": duration_above(t, -imbalance),
        "cumulative_actual_surplus": float(trapezoid(surplus, t)),
        "recovery_years": recovery,
        "recovered_within_horizon": bool(np.isfinite(recovery)),
        "recovery_epsilon_fraction_D0": float(eps),
        "equilibrium_shortage": float(xstar),
        "late_time_half_range": float(np.ptp(tail) / 2),
        "last_excess_shortage": float(e[-1]),
        "horizon_years": float(t[-1]),
    }


def excess_shortage(tau, dt=DT, *, params=BASELINE, years=YEARS, method="euler"):
    t, d, h, x, hstar = simulate(
        **params.as_kwargs(), tau=tau, years=years, dt=dt, method=method
    )
    return t, d, h, x, x - (params.D0 - hstar)


def scenario_metrics(
    label, tau, dt=DT, *, params=BASELINE, years=YEARS, eps=RECOVERY_EPS, method="euler"
):
    t, d, h, x, hstar = simulate(
        **params.as_kwargs(), tau=tau, years=years, dt=dt, method=method
    )
    e = x - (params.D0 - hstar)
    row = dict(
        scenario=label,
        tau_years=tau,
        tau_months=12 * tau,
        dt_years=float(t[1] - t[0]),
        method=method,
        **params.as_kwargs(),
        critical_delay_years=critical_delay(params.alpha, params.delta),
        stability_regime=stability_regime(params.alpha, params.delta, tau),
    )
    row.update(compute_metrics(t, d, h, x, hstar, params.D0, eps))
    # Preserve legacy CSV fields only when their labels are accurate.
    if eps == 0.01 and params.D0 == 1:
        row["recovery_years_epsilon_0p01"] = row["recovery_years"]
    if years == 30:
        row["last_excess_shortage_year_30"] = row["last_excess_shortage"]
    return row, (t, d, h, x, e)
