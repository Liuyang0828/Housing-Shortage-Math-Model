# Demand shock, recovery and oversupply (C01-C06)

## Scope

One original DDE, three parameter scenarios. No new external data or extension model. Original baseline (alpha=0.7, delta=0.05) is the team's config. Empirical fit (alpha=0.31815475348, delta=0) is the refined q=1 joint fit in A16. Conditional sensitivity (alpha=0.35580560441, delta=0.001) is the fixed-positive-removal fit in A20, not an independently identified removal rate. The shock parameters D0=1, A=0.2 and rho=0.5 are the team's theoretical reference, not empirical estimates. Demand is constant before t=0 and D0+A exp(-rho*t) afterwards; constant stock history is the corresponding equilibrium (D0 when delta=0).

## Methods

Run `python run_shock.py` from any directory with numpy, pandas, numba and matplotlib. The script reads the sibling Model_Diagnostics results. Independent history-interpolated RK4 uses exact delayed exponential demand; positive delays exceed the grid step. The delayed demand jump limits the nominal convergence order, so step refinement is reported rather than asserting fourth-order global accuracy. All runs use the unchanged clipped DDE. For each scenario scan 51 distinct delays from 0 to 24 months, 30-year horizon. Also vary shock amplitude (0.1,0.2,0.4), decay (0.25,0.5,1,2), construction responsiveness (half/double), and seven existing fixed-removal profile scenarios. Check selected delays at horizons 30,100,300,1000 and step sizes 0.005,0.0025,0.00125. 433 total runs, including overlapping settings. Long horizons are mathematical experiments, not forecasts.

Let X=D-H, X*=1-H*, E=X-X*. Peak excess is max(E); cumulative burden is integral max(E,0) over the stated horizon. Excess duration counts E>0.01; actual shortage duration counts X>0. Recovery is the first grid time after the last violation of |E|<=epsilon within the finite horizon, with epsilon=0.005,0.01,0.02. Missing recovery means not recovered by the stated horizon, not automatically infinite. First entry is separate. Maximum oversupply is max(0,-min(X)), not negative excess relative to equilibrium. Units are normalized D0 or D0-years, not actual units.

## Results for A=0.2, rho=0.5

| Scenario | Delay (months) | Burden (30 years) | Maximum actual surplus / D0 | Recovery (1%, extended horizon) |
|---|---:|---:|---:|---:|
| Original baseline | 0 | 0.125851 | 0 | 6.42 |
| Original baseline | 6.1 | 0.155144 | 0 | 5.97 |
| Original baseline | 12.2 | 0.205066 | 0.017293 | 5.23 |
| Original baseline | 24 | 0.552471 | 0.086641 | 38.73 |
| Empirical fit | 0 | 0.181368 | 0.057703 | No return to original band |
| Empirical fit | 6.1 | 0.202075 | 0.064238 | No return to original band |
| Empirical fit | 12.2 | 0.230675 | 0.073443 | No return to original band |
| Empirical fit | 24 | 0.283825 | 0.090353 | No return to original band |
| Conditional sensitivity | 0 | 0.172846 | 0.049417 | 52.18 |
| Conditional sensitivity | 6.1 | 0.194692 | 0.057422 | 59.79 |
| Conditional sensitivity | 12.2 | 0.225607 | 0.069049 | 70.59 |
| Conditional sensitivity | 24 | 0.281342 | 0.090410 | 90.46 |

- Initial excess E(0)=A exactly. All 153 baseline delay runs and 168 shock/response sensitivity runs have maximum excess at the initial level (within numerical tolerance); this is not a universal theorem about all possible parameters.
- Burden increases at every sampled delay in each baseline scenario. Across the 36 A/rho/scenario combinations, the four sampled delays also show nondecreasing burden. This is numerical evidence over the tested range only.
- Original baseline recovery is nonmonotonic, with a 30-year-window minimum of 5.02 years at 10.5 months; at 24 months it takes about 38.73 years. At the 2% band the first three delays instead give 4.225,4.535,4.895 years. Recovery depends on definition and horizon.
- Empirical zero-removal scenario: H is nondecreasing. Starting at H*=1, a positive transient shock produces positive construction, hence H>1 at some time. Since demand tends to 1 and H cannot fall, delayed construction eventually stops and permanent surplus remains. No nonconstant periodic stock solution is possible. For the selected delays surplus exceeds 1% even without delay. This is a property of the fitted boundary scenario, not a claim about the real market.
- Conditional positive removal: a low removal rate permits slow stock reduction once construction is clipped. All four selected delays recover by 100 years, so the 30-year non-recovery is not permanent. The long time is conditional, not a real-world estimate.
- Higher A and slower rho raise burden in the reference comparisons; doubling alpha lowers burden at 6.1 months but raises maximum oversupply. This is a trade-off, not a policy estimate.
- Refinement from dt=0.0025 to 0.00125 gives maximum burden difference 0.00007652 and maximum oversupply difference 0.00002628 across 12 representative cases. Numerical values are reported at finite resolution.

## Files

C01_parameters.csv, C01_trajectories.csv/png: parameter provenance and trajectories. C02_C04_delay_sweep.csv and C_burden.png, C_peak_excess.png, C_recovery_01.png, C_max_oversupply.png: baseline sweep. C03_horizon.csv: horizon and recovery metrics (NaN is not recovered). C05_sensitivity.csv, C05_removal_sensitivity.csv, C05_refinement.csv: parameter and step sensitivity. Recovery plot gaps denote missing finite-horizon recovery. See parent Research_Update_README.md for integration with empirical diagnostics and bifurcation analysis.
