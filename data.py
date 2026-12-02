"""Download Census/HUD construction series distributed by FRED."""

from pathlib import Path

import pandas as pd

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=HOUST,COMPUTSA"


def load_annual(path="data/housing_annual.csv", refresh=False):
    path = Path(path)
    if refresh or not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        monthly = pd.read_csv(URL, parse_dates=["observation_date"])
        monthly.to_csv(path.parent / "RAW_FRED_STLOUISFED.csv", index=False)
        monthly = monthly.rename(columns={"observation_date": "date"})
        for name in ("HOUST", "COMPUTSA"):
            monthly[name] = pd.to_numeric(monthly[name], errors="coerce")
        # Thousands of units at seasonally adjusted annual rate -> approximate monthly units.
        monthly["starts_units"] = monthly["HOUST"] * 1000 / 12
        monthly["completions_units"] = monthly["COMPUTSA"] * 1000 / 12
        monthly["year"] = monthly.date.dt.year
        annual = (
            monthly.groupby("year")
            .agg(
                starts=("starts_units", "sum"),
                completions=("completions_units", "sum"),
                months=("date", "count"),
                starts_valid=("starts_units", "count"),
                completions_valid=("completions_units", "count"),
            )
            .reset_index()
        )
        annual = annual.loc[
            (annual.months == 12)
            & (annual.starts_valid == 12)
            & (annual.completions_valid == 12),
            ["year", "starts", "completions"],
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        annual.to_csv(path, index=False)
    return pd.read_csv(path)


def load_context(path):
    """Optional annual household/total-stock counts; not measured shortage."""
    import numpy as np

    df = pd.read_csv(path)
    required = ["year", "households", "housing_units"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Context CSV must contain {required}")
    df = df[required].apply(pd.to_numeric, errors="raise")
    if (
        not np.isfinite(df.to_numpy()).all()
        or (df.year % 1 != 0).any()
        or df.year.duplicated().any()
        or (df[["households", "housing_units"]] <= 0).any().any()
    ):
        raise ValueError(
            "Context requires unique integer years and finite positive counts"
        )
    df["year"] = df.year.astype(int)
    return df.sort_values("year").reset_index(drop=True)
