# Baseline DDE: validation, diagnostics and data audit

These notebooks extend the team's existing housing-shortage DDE analysis. They do not alter the original `model.py`, `stability.py`, `run.py`, or source data.

## Contents

- `notebooks/baseline_validation.ipynb` — six numerical and mathematical behavior checks for the original solver.
- `notebooks/baseline_diagnostics.ipynb` — cumulative positive excess shortage, recovery thresholds, surplus, convergence diagnostics, and delay scenarios.
- `notebooks/baseline_data_audit.ipynb` — inspect FRED/Census annual cached data, source/units/coverage/missingness, and mapping to DDE model variables.

## Preview results included (not separately estimated data)

- `figures/` contains two primary incremental plots: normalized excess shortage and actual housing surplus. The data-audit notebook can regenerate descriptive Census/FRED construction charts, so duplicate previews are not committed.
- `tables/baseline_metrics.csv` provides delay-scenario metrics from the original solver. Recovery time depends on the selected threshold.
- `tables/baseline_data_to_model_crosswalk.csv` documents which empirical measures correspond (or do not correspond) to model variables.
- The tables and figures are selected previews of notebook-generated outputs, not additional independent analyses. Run the notebooks to regenerate these analyses. Output files are written to ignored `analysis/results/` so the original team's `results/` remains unchanged.

## Run (no custom paths)

1. Keep this `analysis/` folder **inside the team repository** next to `model.py`, `stability.py`, and `data/`.
2. Install the repository requirements: `python -m pip install -r requirements.txt` in your Python environment. No additional packages are required by the three notebooks beyond the dependencies listed there and a Jupyter kernel.
3. Open `analysis/notebooks/` in JupyterLab and run cells top to bottom.
4. Outputs are written to `analysis/results/` and `analysis/results/data_audit/`; the source data under `data/` is never overwritten.

## Scope and limitations

The numerical scenarios are normalized and illustrative; the team's existing model parameters are not empirically fitted. FRED HOUST and COMPUTSA are starts and completions (flows), not total housing stock or observed shortage. Census start-to-completion estimates are category-specific and serve as scenario references, not proof of a structural aggregate delay. Model validation tests check selected properties; they are not an empirical validation of the model.

Sources: https://fred.stlouisfed.org/series/HOUST ; https://fred.stlouisfed.org/series/COMPUTSA ; https://www.census.gov/construction/nrc/data/time.html ; https://www.census.gov/construction/nrs/data/series.html
