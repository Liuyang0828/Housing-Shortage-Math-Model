# Empirical calibration: supplemental mathematical experiments

For group discussion. The original team DDE, existing repository files, historical ACS/IPUMS demand proxy and shock function remain unchanged. No additional external dataset, presale or extension is introduced. All three folders supplement rather than replace the merged empirical analysis. The direct empirical fit is the main empirical result; the team's original parameters are a theoretical benchmark; positive-removal conditional fits are sensitivity scenarios. These are not separate models.

## Main results and discussion priorities

| Topic | Evidence | Interpretation |
|---|---|---|
| Historical fit | Refined q=1 alpha=0.318155, delta=0; stock/flow RMSE 0.894/0.315 million; early reversal persists | Demand proxy represents potential need, not effective market demand. Conditional fit, not causal forecast. |
| Removal boundary | Existing stock-flow residual -0.568 million; fixed positive delta increases flow error | Zero removal is a fitted boundary due to model/data coverage; not actual zero housing loss. |
| Bifurcation | Original positive-removal threshold 28.23 months; conditional positive-removal threshold 53.07 months | Mathematical scenario-specific loss of local stability; not observed bifurcation or proof of classical Hopf. |
| Direct empirical dynamics | H' >= 0 when delta=0; constant-demand equilibria H>=D0 | No nonconstant periodic housing-stock solution. Transient demand shocks can leave permanent oversupply. |
| Shortage burden | 51 delay settings per scenario; 0 to 12.2 months increases 30-year burden by about 62.9%, 27.2%, 30.5% | The team delay-burden result survives direct empirical calibration in tested scenarios. |
| Recovery | Original baseline nonmonotone, 1% threshold minimum near 10.5 months; conditional low-removal recovery 52-90 years at four selected delays | Recovery depends on parameters, threshold and horizon; not a real-world prediction. |

## Folder guide and reproduction

1. Model_Diagnostics: A16-A23 existing-data audits and limitations. Read README and run A16_A23_diagnostics.py (requires existing aggregate CSVs in sibling Math636_Housing_Data and team data/housing_annual.csv; the script has a documented snapshot fallback). Saved outputs are retained from the prior diagnostic run; raw ACS microdata are not included or rerun.
2. Bifurcation_Analysis: B01-B05 stability boundary, numerical extrema, roots, refinement, zero-removal proof and tests. 65 distinct delays per positive-removal scenario, 130 total (corrected prior count). Run run_bifurcation.py. The earlier A11 profile snapshot is explicitly distinguished from refined q=1 results.
3. Demand_Shock_Analysis: C01-C06, 433 runs including repeated settings for validation. Run run_shock.py; uses the saved A16 and A20 parameter CSVs. All C results are newly computed. Read the separate README for metrics and recovery conventions.

Dependencies: numpy, pandas, scipy, matplotlib, numba. No raw ACS files, notebook workspace or external datasets are included. Copy the contents of this package's empirical_analysis folder into the existing empirical_analysis directory without replacing the original README or model files. Review all additions in a new branch based on upstream main before opening a PR. No remote changes were made by this work.
