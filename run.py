"""Plot observed construction and run transparent delay scenarios."""

from pathlib import Path

import matplotlib.pyplot as plt

from census import attach_census, delay_years, load_census
from data import load_annual
from model import simulate

out = Path("results")
out.mkdir(exist_ok=True)
annual = load_annual()
census = load_census()
merged = attach_census(annual, census)
merged.to_csv(out / "annual_comparison.csv", index=False)
ax = annual.tail(10).plot(x="year", y=["starts", "completions"], marker="o")
ax.set(ylabel="Housing units/year (approx.)", title="Observed US housing construction")
plt.tight_layout()
plt.savefig(out / "observed_construction.png", dpi=180)
plt.close()

# Use measured construction time only if a Census row contains it.
# Other model parameters remain hypothetical and normalized.
measured = census.dropna(subset=["start_to_completion_months"])
print(measured)
if len(measured):
    latest = measured.iloc[-1]
    tau_empirical = delay_years(latest)
    delays = [0.0, tau_empirical, 2 * tau_empirical]
    print(f"Census-informed lag: {tau_empirical:.3f} years (year {int(latest.year)})")
else:
    delays = [0.0, 1.0, 2.0, 3.0]
    print("No Census duration values entered; using illustrative delays.")
D0, A, rho, alpha, delta = 1.0, 0.20, 0.5, 0.7, 0.05
for tau in delays:
    t, D, H, X, Hstar = simulate(D0, A, rho, alpha, delta, tau)
    plt.plot(t, X - (D0 - Hstar), label=f"tau={tau:.2f} yr")
plt.axhline(0, color="black", linewidth=0.7)
plt.xlabel("Years after demand shock")
plt.ylabel("Housing imbalance above baseline (normalized)")
plt.title("Scenario: construction delay sensitivity")
plt.legend()
plt.tight_layout()
plt.savefig(out / "delay_sensitivity.png", dpi=180)
plt.close()

if census["start_to_completion_months"].notna().any():
    ax = census.plot(x="year", y="start_to_completion_months", marker="o", legend=False)
    ax.set(ylabel="Months", title="Census start-to-completion duration")
    plt.tight_layout()
    plt.savefig(out / "observed_construction_duration.png", dpi=180)
    plt.close()
print("Saved outputs in results/")
