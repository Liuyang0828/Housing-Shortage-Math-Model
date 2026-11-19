# Housing Shortage and Construction Delay

Minimal MATH 636 reproducible model. Python 3.10+.

## Run

```bash
python -m pip install -r requirements.txt
python run.py
```

First run requires internet access to download FRED CSV, which republishes U.S. Census/HUD New Residential Construction data. Cache: `data/housing_annual.csv`. To refresh, run `python -c "from data import load_annual; load_annual(refresh=True)"`.

Data source: https://fred.stlouisfed.org/series/HOUST and https://fred.stlouisfed.org/series/COMPUTSA . Both monthly SAAR, thousands of units. Each monthly value is multiplied by 1000/12, then summed over 12 complete months to approximate annual counts. This is not an official Census annual count and may differ from published unadjusted annual totals.

## Model

`H'(t) = alpha * max(D(t-tau) - H(t-tau), 0) - delta * H(t)`

`D(t) = D0 + A exp(-rho*t)` for `t>=0`, `D(t)=D0` before shock.

History `H(t)=alpha*D0/(alpha+delta)` for `t<=0`. `X=D-H` is signed imbalance; positive values indicate shortage, negative values surplus.

The solver is explicit Euler with linear interpolation, designed as a transparent first implementation, not a production DDE solver. Check convergence by halving `dt`. The numerical results are illustrative and NOT fitted to Census data. Starts/completions do not identify demand, total housing stock, or actual construction lag.

## Next scientific steps

1. Verify solver convergence and equilibrium preservation.
2. Add a defensible household demand or housing stock series.
3. Choose estimation targets, fit parameters, and report uncertainty.
4. Compute peak excess shortage and recovery metrics.

## Adding direct Census tables

Existing `data.py` still fetches monthly starts/completions via FRED, which republishes Census/HUD data. To incorporate the three **direct Census tables**, download annual national data from:

- https://www.census.gov/construction/nrc/data/series.html — starts and completions; already covered via FRED. Use Census original workbook for an official annual count if desired.
- https://www.census.gov/construction/nrc/data/time.html — average permit-to-start and start-to-completion durations (months).
- https://www.census.gov/construction/nrs/data/series.html — annual new single-family home sales (units).

Census workbooks have complex, varying headers. **Manually select a consistent housing category and year column**, then enter annual values in `data/census_annual.csv` with columns:

`year,permit_to_start_months,start_to_completion_months,new_home_sales`

The provided CSV has only headers; no observations have been fabricated. Use blank cells for unavailable data. For duration, use a consistent building category (e.g. 1-unit built-for-sale) and document that choice. Census construction starts/completions series here cover all housing units; new home sales cover new single-family homes, so don't treat them as directly interchangeable.

`census.py` validates and merges annual data; `run.py` writes `results/annual_comparison.csv`, plots observed construction duration when supplied, and uses latest observed start-to-completion mean as a *scenario* lag `tau` in years. This is not full calibration: observed average construction duration is not necessarily the effective delay in a national aggregate housing-stock model. The demand shock and other parameters remain hypothetical.
