"""Housing stock DDE, solved by fixed-step explicit Euler (educational baseline)."""

import numpy as np


def simulate(D0, A, rho, alpha, delta, tau, years=30, dt=0.01):
    """All stocks in housing units, time in years, rates in 1/year.

    For t < 0, demand is D0 and housing stock is at equilibrium.
    Delay is resolved using linear interpolation of stored history.
    """
    if min(D0, alpha, delta, rho, years, dt) <= 0 or A < 0 or tau < 0:
        raise ValueError("Invalid parameter values")
    Hstar = alpha * D0 / (alpha + delta)
    t = np.arange(0, years + dt / 2, dt)
    H = np.empty(len(t))
    H[0] = Hstar

    def delayed_construction(s):
        if s < 0:
            return alpha * max(D0 - Hstar, 0)
        h = np.interp(s, t[: i + 1], H[: i + 1])
        demand = D0 + A * np.exp(-rho * s)
        return alpha * max(demand - h, 0)

    for i in range(len(t) - 1):
        H[i + 1] = H[i] + dt * (delayed_construction(t[i] - tau) - delta * H[i])
    D = D0 + A * np.exp(-rho * t)
    X = D - H
    return t, D, H, X, Hstar
