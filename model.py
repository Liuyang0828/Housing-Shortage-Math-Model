"""Housing-stock DDE; Euler baseline and optional history-interpolated RK4.

H'(t) = alpha * max(D(t-tau)-H(t-tau), 0) - delta * H(t).
D(t<0)=D0; D(t>=0)=D0+A*exp(-rho*t).
Constant prehistory H(t<=0)=Hstar+perturbation. Perturbation is in stock units.
"""

from math import ceil, exp, floor, isfinite

import numpy as np


def equilibrium(D0, alpha, delta):
    if not all(isfinite(v) and v > 0 for v in (D0, alpha, delta)):
        raise ValueError("D0, alpha and delta must be finite and positive")
    return alpha * D0 / (alpha + delta)


def simulate(
    D0, A, rho, alpha, delta, tau, years=30, dt=0.01, perturbation=0.0, method="euler"
):
    """Return (t, D, H, X, Hstar), preserving the original interface.

    dt is a maximum step; the uniform grid ends exactly at years. Euler is
    first order. RK4 uses linear interpolation of previously computed history
    (not generally fourth order for DDEs). For positive delay RK4 requires
    tau >= actual grid step. Demand jumps at t=0; refine dt for shock studies.
    """
    vals = (D0, A, rho, alpha, delta, tau, years, dt, perturbation)
    if (
        not all(isfinite(v) for v in vals)
        or min(D0, alpha, delta, rho, years, dt) <= 0
        or A < 0
        or tau < 0
    ):
        raise ValueError("Invalid parameter values")
    if method not in ("euler", "rk4"):
        raise ValueError("method must be 'euler' or 'rk4'")
    Hstar = equilibrium(D0, alpha, delta)
    initial = Hstar + perturbation
    if initial < 0:
        raise ValueError("Initial housing stock must be nonnegative")
    n = max(1, ceil(years / dt - 1e-12))
    t = np.linspace(0.0, years, n + 1)
    hstep = years / n
    if delta * hstep > 1:
        raise ValueError("Time step too large for nonnegative stock update")
    if method == "rk4" and 0 < tau < hstep - 1e-12 * hstep:
        raise ValueError("Positive RK4 delay must be at least one grid step")
    H = np.empty(n + 1)
    H[0] = initial
    D = D0 + A * np.exp(-rho * t)
    # Delay history evaluation costs O(1) per step, rather than searching
    # the entire history. The tolerance avoids roundoff at the shock jump.
    tol = 1e-11 * hstep
    lag_steps = tau / hstep
    k = int(floor(lag_steps))
    frac = lag_steps - k
    if frac < 1e-10:
        frac = 0.0
    elif 1.0 - frac < 1e-10:
        k += 1
        frac = 0.0
    pre_C = alpha * max(D0 - initial, 0.0)
    if method == "euler":
        for i in range(n):
            j = i - k
            if j < 0 or (j == 0 and frac > 0):
                C = pre_C
            else:
                if frac == 0:
                    hs = H[j]
                    ds = D[j]
                else:
                    hs = (1 - frac) * H[j] + frac * H[j - 1]
                    ds = D0 + A * exp(-rho * ((j - frac) * hstep))
                C = alpha * max(ds - hs, 0.0)
            H[i + 1] = H[i] + hstep * (C - delta * H[i])
    else:

        def rhs(stage_t, stage_h, i):
            s = stage_t - tau
            if tau == 0:
                C = alpha * max(D0 + A * exp(-rho * stage_t) - stage_h, 0.0)
            elif s < -tol:
                C = pre_C
            else:
                q = max(0.0, min(float(i), s / hstep))
                j = int(q)
                f = q - j
                hs = H[j] if j == i else H[j] + f * (H[j + 1] - H[j])
                C = alpha * max(D0 + A * exp(-rho * max(s, 0.0)) - hs, 0.0)
            return C - delta * stage_h

        for i in range(n):
            ti, hi = t[i], H[i]
            k1 = rhs(ti, hi, i)
            k2 = rhs(ti + hstep / 2, hi + hstep * k1 / 2, i)
            k3 = rhs(ti + hstep / 2, hi + hstep * k2 / 2, i)
            k4 = rhs(ti + hstep, hi + hstep * k3, i)
            H[i + 1] = hi + hstep * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if not np.isfinite(H).all() or np.min(H) < -1e-12 * D0:
        raise FloatingPointError("Invalid numerical stock; reduce dt")
    return t, D, H, D - H, Hstar


def construction_flows(
    t, demand, stock, D0, alpha, delta, tau, perturbation=0.0, A=None, rho=None
):
    """Return starts and completions, in stock units/year.

    Pass A and rho for exact delayed exponential demand (recommended); otherwise
    interpolate demand on the supplied time grid. Prehistory is constant.
    """
    t, demand, stock = map(np.asarray, (t, demand, stock))
    initial = equilibrium(D0, alpha, delta) + perturbation
    s = t - tau
    delayed_h = np.interp(s, t, stock, left=initial)
    if A is not None and rho is not None:
        delayed_d = np.where(s < 0, D0, D0 + A * np.exp(-rho * np.maximum(s, 0)))
    else:
        delayed_d = np.interp(s, t, demand, left=D0)
    return alpha * np.maximum(demand - stock, 0), alpha * np.maximum(
        delayed_d - delayed_h, 0
    )
