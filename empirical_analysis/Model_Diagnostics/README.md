# Model Diagnostics and Limitations

## Purpose and scope

This is a supplemental research update for group discussion, not a replacement for the existing model or a proposed extension. The aim is to document limitations, the checks already performed, the numerical results, and what each check does or does not establish. The group can select the findings most relevant to the final project.

Only the existing ACS/IPUMS aggregates and the group's existing construction data are used. No additional external dataset is introduced. The original equation, historical demand proxy, and theoretical demand-shock framework are unchanged:

$$H'(t)=\alpha\max\{D(t-\tau)-H(t-\tau),0\}-\delta H(t).$$

The historical input remains $D=H_{obs}+qF-V$, with $q$ an assumed conversion fraction, not an estimated economic parameter.

## Limitations and diagnostic evidence

All RMSEs and stock/flow counts below are in millions of housing units unless otherwise stated. Results are conditional on the model and data definitions.

| Limitation or question | Diagnostic | Result | Interpretation / remaining limitation |
|---|---|---|---|
| Data aggregation or merge error | Reconcile state and national totals, record counts, housing identities and construction observations (A16). | 18 national years, 918 state-year rows; 26,818,590 original records and 24,350,367 retained; aggregation and accounting identities pass. | No aggregate inconsistency found. Raw ACS extraction and cleaning were not independently rerun in this supplement. |
| Demand proxy versus effective market demand | Four fixed q scenarios and direct inspection of the construction fit (A16; original A04/A08). | Refined flow RMSE for q=0.25, 0.5, 0.75, 1: 0.991, 0.648, 0.390, 0.315. | Proxy measures potential housing need, not willingness and ability to pay. Better fit at q=1 does not identify the true q. No alternative proxy is constructed. |
| Reversed completion trend during 2007-2011 | Full sample and separately initialized historical subsamples (A16/A17). | Observed completions fall from 1.514 to 0.585; refined q=1 model rises from 0.732 to 1.211. Crisis-window flow RMSE is 0.517 versus 0.060 in the 2012-2024 simulation window. | Fit is period-dependent. Subsamples have different observation counts and initial conditions; this is not a causal test of the financial crisis or evidence to discard the full sample. |
| Objective weighting | Stock-only, joint weights 0.25, 1, 4, and completion-only (A18). | Completion-only RMSE 0.310 versus joint 0.315; the reversal persists. | Weighting does not explain the reversal in the tested settings. |
| Unobserved pre-2006 history | Initial gap at the left edge of the delay interval varied from 0 to 8, linearly joined to the initial observed proxy (A19). | 2007 predictions 0.603-0.776, 2011 predictions 1.169-1.224; reversal persists. | History matters, but these scenarios do not resolve the reversal; actual prehistory remains unknown. |
| Removal-rate boundary | Approximate stock-flow accounting and seven fixed delta scenarios, refitting alpha (A20). | Stock grows 20.424; private completions 19.857; implied removal residual -0.568. Flow RMSE rises from 0.315 at delta=0 to 0.400 at delta=0.001 and 0.893 at delta=0.005. | Nonnegative removal cannot exactly reconcile these observed quantities. Coverage and timing differ. Zero is a fitted boundary, not a claim of zero actual housing loss. |
| Effective delay is not identified | Seven fixed delays from 0 to 24 months, refitting alpha and delta (A21). | Flow RMSE 0.299 at zero delay, 0.315 at 6.1 months, 0.369 at 24 months; reversal persists. | Zero has the best fit among tested delays, not evidence that actual construction takes no time. Keep 6.1 months as an illustrative reference from group data. |
| Missing 2020 ACS | Include observed 2020 completions and compare left, linear and right demand interpolation (A16/A21). | Alpha 0.308-0.328; 2020 predicted completions 1.148-1.614 versus observed 1.284. | Interpolation affects local results; the missing demand is not observed. All tested interpolations retain the early reversal and zero removal boundary. |
| Numerical precision and optimization | Refine Euler step to 0.00015625 years, halve again at fixed parameters, dense bounded grid plus local starts (A16). | At q=1, annual flow changes by at most about 5 units; at q=0.25, about 7,636 units. | Reference fit is numerically robust; low-q trajectories and local minima require caution. No global optimum proof. |
| Predictive interpretation | Parameters fitted through 2016; conditional holdout compared with simple benchmarks (A23). | DDE stock/flow RMSE 1.275/0.156 versus linear-stock/mean-flow 2.380/0.408. | Future proxy includes observed stock. This is conditional validation, not independent forecasting. |
| Stability at fitted delta=0 | Equilibrium and linearization conditions reviewed; positive-delta scenario separately simulated (A23). | At delta=0, constant equilibria satisfy H >= D for positive alpha and constant demand. At delta=0.001, fitted alpha=0.355806 and critical delay=53.07 months; below/above threshold perturbations decay/grow. | Positive-delta formula is not a valid full-neighborhood linearization at the clipped zero-gap boundary. Critical values are scenario-specific. No classical nondegenerate Hopf or stable limit cycle is established. |
| Delay effect on shortage | Refined demand-shock simulations with original and conditional positive-removal parameters (A23). | Moving from zero to 12.2 months increases cumulative positive excess shortage by 63.1% and 30.6%, respectively. | Mathematical scenario comparison, not a causal estimate or a universal monotonicity theorem. |

## Refined full-sample reference results

The completion comparison uses matched calendar years 2007-2023, including 2020. ACS stock observations exclude 2020; 2006 is the initial stock. Complete calendar-year predictions for 2006 and 2024 are outside the simulated interval. Annual ACS estimates are approximated as midyear observations.

| q | alpha | delta | Stock RMSE | Completion RMSE |
|---:|---:|---:|---:|---:|
| 0.25 | 4.651223 | 0 | 2.404469 | 0.991028 |
| 0.50 | 3.034751 | 0 | 1.316659 | 0.647617 |
| 0.75 | 0.691530 | 0 | 1.061441 | 0.390378 |
| 1.00 | 0.318155 | 0 | 0.894057 | 0.315405 |

![Matched completion comparison](results/A16_Completion_Matched.png)

The empirical fit and the illustrative positive-removal stability scenario are distinct. Do not substitute delta=0 into the positive-shortage stability formula as if its assumptions still held. The original theoretical parameters are retained for the group's existing experiments.

## Suggested discussion priorities (not final selections)

1. Reversed historical trend: compare subsamples and show that objective, delay, and history changes do not eliminate the discrepancy.
2. Zero removal-rate boundary: explain the stock-flow mismatch and how it changes equilibrium conditions.
3. Numerical refinement and matched completion years: establish that the main mismatch is not a numerical or year-alignment artifact.
4. Conditional validation and stability: decide how much of the supplementary evidence belongs in the final project.

Other remaining limitations include national aggregation, formal sampling uncertainty and parameter confidence intervals. These have not been resolved by the present checks. No independent demand or removal-rate identification is claimed.

## Reproduction and output index

Place `Model_Diagnostics/` inside `empirical_analysis/` and run from the repository root:

```bash
python empirical_analysis/Model_Diagnostics/A16_A23_diagnostics.py
```

Dependencies: numpy, pandas, scipy, matplotlib; numba is optional but strongly recommended for dense searches. The script reads existing aggregate data and the group's `data/housing_annual.csv`. If absent, it uses the existing A07 snapshot plus the group's observed 2020 completion value. Use `--data`, `--construction`, and `--out` for alternate paths. `--resume` reuses existing A16/A17 outputs. The original numerical work was executed in two stages; this revision removes the externally motivated delta=0.006 row and its code setting without changing the remaining experiments. The retained outputs are from that run, not a new full rerun.

| Output | Contents |
|---|---|
| `A16_Refined_Fits.csv` | Four q scenarios, step refinement, fitted parameters and error metrics |
| `A16_Completion_Predictions.csv` / `A16_Completion_Matched.png` | Matched annual observed and predicted completions |
| `A17_Subsamples.csv` | Historical period comparisons |
| `A18_Objective_Sensitivity.csv` | Objective weight comparisons |
| `A19_Initial_History.csv` | Initial gap sensitivity |
| `A20_Removal_Profile.csv` / `A20_Stock_Flow.csv` | Removal sensitivity and stock-flow accounting |
| `A21_Delay_Sensitivity.csv` / `A21_Missing_2020.csv` | Delay and missing-demand sensitivity |
| `A23_Conditional_Holdout.csv` | Conditional benchmark comparison |
| `A23_Stability_Refinement.csv` / `A23_Shock_Refinement.csv` | Refined mathematical experiments |

Existing sources: [group repository](https://github.com/RealSladX/Housing-Shortage-Math-Model) and the ACS/IPUMS extraction and methodology documented in the parent empirical-analysis README. No additional external files are needed.
