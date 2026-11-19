"""Load national Census construction delays and new-home market data.

Run from the repository root. Source XLSX files belong in data/census/.
Annual delay series use *single-unit buildings built for sale*.
Sales and for-sale inventory are national new single-family homes.
"""

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

COLUMNS = (
    "permit_to_start_months",
    "start_to_completion_months",
    "new_home_sales",
    "new_homes_for_sale",
)

# XLSX columns are 1-based (C = built-for-sale duration, B = US total).
SOURCES = {
    "permit_to_start_months": (
        "avg_authtostart_construction.xlsx",
        "United States",
        3,
        1,
    ),
    "start_to_completion_months": (
        "avg_starttocomp_construction.xlsx",
        "United States",
        3,
        1,
    ),
    "new_home_sales": ("New_Houses_Sold.xlsx", "Annual", 2, 1000),
    "new_homes_for_sale": ("New_Houses_For_Sale.xlsx", "Annual", 2, 1000),
}

DISTRIBUTIONS = {
    "permit_to_start": "pct_authtostart_by_number_of_months_to_startt.xlsx",
    "start_to_completion": "pct_completed_buildings_by_number_of_months_from_start.xlsx",
}
REGIONS = {"United States", "Northeast", "Midwest", "South", "West"}


def _year(value):
    try:
        year = int(value)
        if str(value).strip() == str(year) and 1900 <= year <= 2100:
            return year
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _number(value):
    if value is None or str(value).strip().upper() in {"", "(NA)", "NA", "Z", "A"}:
        return float("nan")
    return float(value)


def _annual_column(file_path, sheet_name, column_number, scale, duration=False):
    book = load_workbook(file_path, read_only=True, data_only=True)
    try:
        sheet = book[sheet_name]
        sheet.reset_dimensions()
        records = []
        for row in sheet.iter_rows(values_only=True):
            if not row:
                continue
            year = _year(row[0])
            if year is None:
                continue
            value = _number(
                row[column_number - 1] if len(row) >= column_number else None
            )
            # Census encodes unavailable early built-for-sale durations as 0.
            if duration and value == 0:
                value = float("nan")
            records.append((year, value * scale))
    finally:
        book.close()
    if not records:
        raise ValueError(f"No annual observations found: {file_path}")
    result = pd.DataFrame(records, columns=["year", "value"])
    if result.year.duplicated().any():
        raise ValueError(f"Duplicate years in {file_path}")
    return result.set_index("year")["value"]


def _validate(df):
    if "year" not in df:
        raise ValueError("Census annual CSV must include year")
    years = pd.to_numeric(df["year"], errors="raise")
    if years.isna().any() or (years % 1 != 0).any() or years.duplicated().any():
        raise ValueError("Census years must be whole, nonmissing and unique")
    df = df.copy()
    df["year"] = years.astype(int)
    for col in COLUMNS:
        if col not in df:
            df[col] = float("nan")
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (df[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot be negative")
    return df[["year", *COLUMNS]].sort_values("year").reset_index(drop=True)


def build_census_csv(raw_dir="data/census", output="data/census_annual.csv"):
    """Extract annual US observations from four raw Excel files, then save CSV."""
    raw_dir = Path(raw_dir)
    missing = [
        filename
        for filename, _, _, _ in SOURCES.values()
        if not (raw_dir / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing Census workbooks in {raw_dir}: {missing}")
    columns = {}
    for name, (filename, sheet, column, scale) in SOURCES.items():
        columns[name] = _annual_column(
            raw_dir / filename,
            sheet,
            column,
            scale,
            duration=name.endswith("_months"),
        )
    df = _validate(pd.DataFrame(columns).rename_axis("year").reset_index())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, na_rep="")
    return df


def load_census(path="data/census_annual.csv", raw_dir="data/census", refresh=False):
    """Use cached annual CSV, auto-build from Excel when CSV absent/empty.

    Set refresh=True to rebuild after changing raw Excel files.
    """
    path = Path(path)
    if refresh or not path.is_file():
        if Path(raw_dir).is_dir():
            return build_census_csv(raw_dir, path)
        if not path.is_file():
            return _validate(pd.DataFrame(columns=["year", *COLUMNS]))
    df = pd.read_csv(path)
    if df.empty and Path(raw_dir).is_dir():
        return build_census_csv(raw_dir, path)
    return _validate(df)


def load_delay_distribution(stage, raw_dir="data/census", region="United States"):
    """Read 2025 percentages (not relative standard errors) for built-for-sale units."""
    if stage not in DISTRIBUTIONS:
        raise ValueError(f"stage must be one of {sorted(DISTRIBUTIONS)}")
    if region not in REGIONS:
        raise ValueError(f"Unknown region: {region}")
    source = Path(raw_dir) / DISTRIBUTIONS[stage]
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        ws = book["Percent Distribution"]
        ws.reset_dimensions()
        in_region = False
        records = []
        for row in ws.iter_rows(values_only=True):
            if not row:
                continue
            label = str(row[0]).strip() if row[0] is not None else ""
            if label == "Relative Standard Error":
                break
            if label in REGIONS:
                in_region = label == region
                continue
            if in_region and ("month" in label.lower()):
                value = _number(row[2] if len(row) > 2 else None)  # column C
                records.append((2025, region, stage, label, value))
    finally:
        book.close()
    if len(records) != 5:
        raise ValueError(f"Expected 5 percentage bins in {source} for {region}")
    return pd.DataFrame(
        records, columns=["year", "region", "stage", "duration_bin", "percent"]
    )


def attach_census(construction, census):
    """Join on year; preserve missing values, reject nonunique years."""
    return construction.merge(census, on="year", how="left", validate="one_to_one")


def delay_years(row, include_permitting=False):
    """Convert observed average duration to scenario delay tau (years)."""
    months = row["start_to_completion_months"]
    if include_permitting:
        months += row["permit_to_start_months"]
    if pd.isna(months):
        raise ValueError("Missing duration data for selected year")
    return float(months) / 12
