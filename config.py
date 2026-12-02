"""Central experimental settings. Rates are per year; stocks use D0 units."""

from dataclasses import dataclass

D0, A, RHO, ALPHA, DELTA = 1.0, 0.20, 0.50, 0.70, 0.05
DT = 0.005
SHOCK_YEARS = 30.0
RECOVERY_EPS = 0.01  # fraction of D0
TAU_MAX, TAU_SAMPLES = 4.0, 161
STABILITY_DT = 0.02  # RK4 with interpolated history; refinement tested separately
STABILITY_YEARS, STABILITY_MAX_YEARS = 200.0, 600.0
STABILITY_SAMPLES = 61
PERTURBATION_FRACTION = 0.001
# Illustrative, not estimated or asserted to be empirically plausible.
ALPHAS = (0.35, 0.70, 1.40, 2.80)
DELTAS = (0.005, 0.01, 0.025, 0.05)
RHOS = (0.25, 0.50, 1.0, 2.0)
AMPLITUDES = (0.10, 0.20, 0.40)  # absolute stocks when D0=1


@dataclass(frozen=True)
class Parameters:
    D0: float = D0
    A: float = A
    rho: float = RHO
    alpha: float = ALPHA
    delta: float = DELTA

    def as_kwargs(self):
        return dict(
            D0=self.D0, A=self.A, rho=self.rho, alpha=self.alpha, delta=self.delta
        )


BASELINE = Parameters()
# Legacy notebook reference scenarios. The main runner obtains these from data.
TAUS = [
    ("No delay", 0.0),
    ("2025 duration: 6.1 months", 6.1 / 12),
    ("Double 2025: 12.2 months", 12.2 / 12),
]
