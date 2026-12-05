# MATH 636 — Housing Shortage and Construction Delay: U01–U06

This supplementary analysis preserves the group's original delay differential equation and existing reference construction duration. It does not use ACS, fit parameters to new data, or change the mathematical model. The 30-year horizon is a hypothetical shock experiment, not a national housing forecast.

## Repository placement
Place this directory at the repository root alongside `empirical_analysis/`. The earlier empirical work is retained as supplementary material and is not required by this analysis. No changes to the original model files are needed. The `outputs/` directory intentionally avoids the repository-wide `results/` ignore rule.

## Course connection
October 5 lecture, pp. 15–20, and `UncertaintyAnalysis.ipynb`: Latin hypercube sampling, uniform/normal parameter inputs, solve the model for each sample, summarize with quantiles and boxplots. U06 extends the classroom control-strategy idea (September 28 and 30 lectures) to a shortage-burden target; the specific inverse grid search is our application, not a claim that this exact algorithm was taught.

## Run
Python 3.10+ recommended. Install `python -m pip install -r requirements.txt`.
- `python U01_U04_uncertainty.py` reproduces U01–U04 (10,000 parameter sets, three delays, two Euler step sizes).
- `python U05_U06_sensitivity_control.py` reproduces U05–U06. Numba is used only to accelerate the same Euler update. All outputs are written into `outputs/`.

## Original model and metrics
H'(t) = alpha max(D(t-tau) - H(t-tau), 0) - delta H(t).
D(t) = 1 + A exp(-rho t) for t >= 0, and D=1 before the shock. Constant history H*=alpha/(alpha+delta). Delay in years internally; displayed in months. Each sample uses its own equilibrium. E(t)=D(t)-H(t)-(1-H*). B=integral_0^30 max(E(t),0) dt, computed by the trapezoidal rule. Recovery is the first sampled time following the last |E|>0.01, through year 30; missing means outside the tolerance at the horizon. Actual surplus=max(H-D,0). Local stability threshold is acos(-delta/alpha)/sqrt(alpha^2-delta^2); all sampled alpha>delta>0.

## U05 — distribution/range/seed sensitivity
Each design uses 10,000 LHS parameter sets (order alpha, delta, A, rho). Matched samples across delays 0, 6.1, 12.2 months. Steps 0.005 and 0.0025 years. The broad uniform ranges are from the teammate's config.py: [0.35,0.005,0.10,0.25] to [2.80,0.05,0.40,2.00]. Narrow uniform ranges are illustrative: [0.35,0.025,0.10,0.25] to [1.40,0.05,0.30,1.00]. Bounded normal uses independent truncated normal marginals with location [0.70,0.05,0.20,0.50], scale=(broad upper-lower)/4, and broad bounds; location is not the mean after truncation. Seed 636, with a second broad uniform seed 637. These distributions and the narrower bounds are assumptions, not estimated uncertainty or real-world probabilities. Spearman coefficients are descriptive rank associations, not causal effects or global sensitivity indices. Quantile intervals are sample prediction intervals under the assumed design, not statistical confidence intervals for estimated parameters.

## U06 — model-based control and prediction
Deterministic reference: A=0.20, rho=0.50, alpha=0.70, delta=0.05, tau=6.1 months. The target is its 30-year cumulative excess shortage. Scan delays 0–6.1 months in increments of 0.1 month for alternative shock amplitudes and decay rates; repeat at steps 0.00125 and 0.000625 years. Largest feasible grid point is not an exact continuous optimum; no feasible grid point is not a global impossibility theorem. A separate paired experiment increases each LHS sample's A by 10% relative to itself and tests delays 6.1, 4, 3 and 0 months against that same sample's original 6.1-month burden. The new A can exceed the original sampling bound by design. Report fractions meeting the target, not actual market probabilities. Delay zero is a mathematical counterfactual, not an engineering recommendation.

## Files
- `U01_U04_uncertainty.py` — original U01–U04 classroom-style Python simulation.
- `U05_U06_sensitivity_control.py` — U05–U06 analysis and plots.
- `outputs/samples.csv`, `summary.csv`, `burden_boxplot.png` — U01–U04 outputs.
- `outputs/U05_summary.csv`, `U05_paired.csv`, `U05_rank.csv`, `U05_refinement.csv`, `U05_samples.csv`, `U05_crosscheck.txt`, `U05_distribution_sensitivity.png` — U05.
- `outputs/U06_control_grid.csv`, `U06_control_summary.csv`, `U06_paired_policy.csv`, `U06_policy_samples.csv`, `U06_control_prediction.png`, `U06_paired_policy.png` — U06.

## Main findings
At both step sizes every sampled parameter set in all four U05 designs has B(0)<B(6.1)<B(12.2). This is finite-sample numerical evidence, not a theorem. At 12.2 months, the locally unstable fraction differs substantially by assumed parameter distribution (50.43% broad, 0% narrow, 10.82% bounded normal). Deterministic U06: a 22% shock meets the baseline target at 3.8 months but not 3.9; reducing rho to 0.4 meets it at 4.0 but not 4.1. The 25%, 30%, and rho=0.25 scenarios do not meet it anywhere on the tested grid. For a relative 10% increase in sampled shocks, a 3-month lag meets the original target in 95.10%, 83.19%, and 86.08% of broad, narrow, and bounded-normal samples, respectively (fine step). All these are conditional model results.
