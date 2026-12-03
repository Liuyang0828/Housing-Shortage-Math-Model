# Empirical Data Analysis and Calibration of the Original DDE

## 1. Motivation

I wanted to connect our existing housing shortage model to observed U.S. housing data. Our original DDE and theoretical demand-shock experiments remain unchanged. The empirical work constructs a historical demand proxy, fits the original equation, and checks its assumptions against observed housing stocks and construction flows.

## 2. Data and extraction

I used the U.S. Census Bureau's American Community Survey (ACS) 1-year Public Use Microdata Sample (PUMS), accessed through [IPUMS USA](https://usa.ipums.org/usa/). I selected household records only, for 2006–2019 and 2021–2024, covering the 50 states and Washington, D.C. The standard 2020 1-year PUMS was not released; experimental data are excluded.

- [ACS PUMS](https://www.census.gov/programs-surveys/acs/microdata.html)
- [2020 data release documentation](https://www.census.gov/programs-surveys/acs/microdata/access/2020.html)
- Extract fields: `YEAR, SAMPLE, SERIAL, CBSERIAL, HHWT, CLUSTER, STRATA, GQ, STATEFIP, VACANCY, NFAMS, NSUBFAM`.
- 26,818,590 original records; 24,350,367 retained housing records; 18 national and 918 state-year observations.
- Construction starts, completions and duration are from the existing [group repository](https://github.com/RealSladX/Housing-Shortage-Math-Model), with the data snapshot embedded in the merge script.

The extract is not included. To obtain it, register with IPUMS, choose the years and fields above, select CSV and household records only, then download the extract. Cite the version shown in your extract documentation using the [IPUMS citation guide](https://usa.ipums.org/usa/cite.shtml). Source data are provided by the U.S. Census Bureau.

## 3. Demand and shortage measurement

I adapted the idea in [Zillow Research's housing deficit methodology](https://www.zillow.com/research/the-national-housing-deficit-stopped-getting-worse-in-2024-holding-at-4-7-million/): compare additional family units sharing housing with vacant units available for rent or sale. Rather than importing Zillow's estimates, I constructed our own series from the ACS extract.

Using household weights `HHWT`, define occupied units N, extra family units F, available vacant units V and other vacant units R. Retain GQ codes 0, 1 and 2; exclude group quarters. Count rent/sale vacancies using IPUMS VACANCY codes 1 and 2, respectively. The additional family count is

$$F(t)=\sum_{i\in\mathcal O(t)} w_i\max(NFAMS_i-1,0).$$

IPUMS NFAMS also counts unrelated individuals as separate family units and does not separately count every related subfamily. NSUBFAM is summarized separately, not added to F. The parameter q represents the assumed share of additional family units requiring independent housing; it is not estimated independently.

$$H=N+V+R,\qquad D_{res}=N+qF,$$

$$D=N+qF+R,\qquad S=D-H=qF-V,\qquad 0\le q\le1.$$

D is a target stock proxy for compatibility with the original model, not directly observed market demand. R is included so that unavailable vacancies are not treated as immediately usable supply. We compare q = 0.25, 0.50, 0.75 and 1.00.

## 4. Results from the ACS data

| Metric | 2006 | 2024 |
|---|---:|---:|
| Housing stock (million) | 126.310 | 146.734 |
| Occupied units (million) | 111.616 | 132.730 |
| Additional family units (million) | 6.836 | 8.884 |
| Available vacant units (million) | 4.835 | 3.629 |

Housing stock rose about 16.2%, additional family units rose about 29.9%, and available vacancies fell about 24.9%. Under a constant q, the estimated signed gap moved toward shortage between the endpoints:

$$S(2024)-S(2006)=2.047192q+1.206161>0$$

(in millions of units, for q in [0,1]). This does not imply a monotonic trend or a positive gap in every scenario. The break-even conversion rate V/F fell from 70.72% to 40.85%.

| q | 2006 signed gap (million) | 2024 signed gap (million) |
|---:|---:|---:|
| 0.25 | -3.126 | -1.408 |
| 0.50 | -1.417 | 0.813 |
| 0.75 | 0.293 | 3.034 |
| 1.00 | 2.002 | 5.255 |

![Housing components](Math636_Housing_Data/A04_components.png)

![Shortage scenarios](Math636_Housing_Data/A04_sensitivity.png)

As a spot check, 2024 weighted housing stock (146,734,312) and available vacancies (3,628,677) differ from ACS detailed-table benchmarks by about 0.0045% and 0.58%, respectively. See the [validation table](Math636_Housing_Data/A06_External_Validation.csv) and Census tables [B25002](https://data.census.gov/table/ACSDT1Y2024.B25002) and [B25004](https://data.census.gov/table/ACSDT1Y2024.B25004). These are checks of aggregation, not independent validation of demand.

## 5. Calibration of our original DDE

$$H'(t)=\alpha\max\{D(t-\tau)-H(t-\tau),0\}-\delta H(t).$$

I retained the original equation and Euler approach, using piecewise linear interpolation of the demand proxy, constant initial history based on 2006 observations, and a fixed delay of 6.1 months. The missing 2020 demand is interpolated for integration only. The joint least-squares objective uses equal numerical weights for stock residuals and annual completion residuals in millions of units. ACS annual stock estimates are treated as midyear snapshots; annual completion quantities are integrated over calendar-year windows fully covered by the simulation.

| q | alpha (per year) | delta (per year) | Stock RMSE (million) | Completion RMSE (million) |
|---:|---:|---:|---:|---:|
| 0.25 | 3.40325 | ~0 | 2.628 | 0.801 |
| 0.50 | 3.01209 | ~0 | 1.318 | 0.662 |
| 0.75 | 0.69176 | ~0 | 1.062 | 0.401 |
| 1.00 | 0.31822 | ~0 | 0.894 | 0.324 |

The q=1 scenario fits best in this joint full-sample experiment, but does not establish q=1 as the true conversion rate. The conditional holdout completion RMSE for q=1 is 0.159 million; the stock RMSE is 1.275 million. The demand proxy includes observed stock, so this is not an independent forecast.

![Housing stock fit](Math636_Housing_Data/A10_stock.png)

![Completion fit](Math636_Housing_Data/A10_completion.png)

The removal-rate estimate is a boundary solution. Over the approximate 2006–2024 matched window, observed stock increased 20.424 million while private completions totaled 19.857 million. The residual is negative, inconsistent with an exact stock-flow identity with nonnegative removals. Survey timing, coverage and other changes to housing stock may explain the discrepancy. This is not evidence that real removals are zero.

## 6. Mathematical implications and numerical experiments

For positive alpha and delta and constant demand Dbar, the original model has the equilibrium H* = alpha Dbar/(alpha+delta). Its local characteristic equation is

$$\lambda+\delta+\alpha e^{-\lambda\tau}=0.$$

When alpha > delta > 0, the first critical delay is

$$\tau_c=\frac{\arccos(-\delta/\alpha)}{\sqrt{\alpha^2-\delta^2}}.$$

At delta=0 the original max function is nondifferentiable at H*=Dbar, and every constant H* >= Dbar is an equilibrium. We cannot directly apply the positive-removal stability formula to that boundary case.

To illustrate the original stability analysis with positive removal, I fixed delta=0.001 and recalibrated alpha=0.355911 (q=1). This is a sensitivity scenario, not an independently measured removal rate. Its critical delay is about 4.42 years, compared with about 2.35 years for our original theoretical parameters (0.7, 0.05). The 6.1-month reference is below both thresholds. Numerical perturbations decay below the critical delay and grow above it, in the tested cases.

![Stability experiments](Math636_Housing_Data/A13_Stability.png)

Using the original normalized demand shock, the cumulative positive excess shortage over 30 years increases from 0.12559 to 0.20567 when delay increases from zero to 12.2 months under the original parameters (63.8%), and from 0.17262 to 0.22590 under the positive-removal scenario (30.9%). Recovery time is not necessarily increasing with delay because of overshooting. These are scenario results, not causal estimates for the U.S. market.

![Demand shock](Math636_Housing_Data/A14_Shock.png)

## 7. Limitations

- NFAMS is a proxy for potential household formation, not directly observed willingness or ability to live separately. q is unidentified, and related subfamilies may be missed. The measure ignores local matching, affordability and normal vacancy reserves.
- Our q=1 2024 gap (5.255 million) differs from Zillow's reported 4.743 million; the extraction and operational definitions have not been reconciled. The methods are analogous, not an exact replication.
- The demand proxy contains observed stock, so historical fits and holdouts are conditional. No causal effect of delay or independent forecasting performance is established.
- Private completions and total housing stock have different coverage; the removal rate is weakly identified. The positive-removal case is a sensitivity choice. The 6.1-month single-family-for-sale construction duration is a reference, not an estimated economy-wide effective delay.
- The ACS extract lacks replicate weights. Formal sampling and parameter confidence intervals were not calculated. Only selected ACS table benchmarks were checked.
- The stability thresholds are parameter-dependent, local theoretical results. A stable nonlinear periodic orbit or nondegenerate Hopf bifurcation is not established.

## 8. Code and reproduction

The original group files are unchanged. Open `Math636_Final_Analysis.ipynb` from this folder. It displays the packaged results by default. Set `RECOMPUTE = True` to rerun the model analysis, or `RUN_RAW = True` to regenerate annual aggregates from your own extract in Downloads. Install dependencies with `pip install -r requirements.txt` if necessary.

| File | Purpose |
|---|---|
| `A02_A04_housing.py` | Chunked ACS cleaning, weighting and shortage scenarios |
| `A06_A08_model_test.py` | Merge construction data and initial flow diagnostics |
| `A10_original_dde.py` | Original DDE fitting, conditional holdout and convergence |
| `A11_A14_original_analysis.py` | Parameter sensitivity, stability and shock experiments |
| `A15_final_checks.py` | Stock-flow accounting, benchmark and characteristic spectrum |
| `Math636_Housing_Data/` | Annual aggregates, model results and figures |

The raw processing was independently reproduced in Python. No C compiler is required. Do not upload the raw IPUMS extract without permission under the [IPUMS terms of use](https://usa.ipums.org/usa/terms.shtml). Only aggregated outputs are included here.

## Appendix: Alternative measurement approaches

- **Zillow Research:** [2024 Housing Deficit](https://www.zillow.com/research/the-national-housing-deficit-stopped-getting-worse-in-2024-holding-at-4-7-million/). Compares secondary family units sharing homes with vacant rent/sale units. This is the conceptual basis for our chosen proxy.
- **HUD:** [Worst Case Housing Needs: 2023 Report to Congress](https://www.huduser.gov/portal/sites/default/files/pdf/Worst-Case-Housing-Needs-2023.pdf). Uses American Housing Survey data to study unmet affordable rental needs and the adequacy and availability of rental stock by income. It measures a different concept from aggregate physical shortage.
- **Realtor.com:** [Housing Supply Gap Exceeds 4 Million Homes in 2025](https://www.realtor.com/research/us-housing-supply-gap-2026/). Compares household formation and construction starts, supplemented with pent-up household demand based on age-specific headship rates. This is a potential alternative measurement approach, not an implemented robustness check.

HUD and Realtor.com provide useful context and potential avenues for future cross-method comparisons. We did not reproduce those estimates or use them to calibrate the current model. We chose the Zillow-inspired approach because it gives annual stock-based quantities directly compatible with the original DDE's D-H term.
