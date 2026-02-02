"""
F) Fix Pre-Premiere Views - Null out impossible view data
=========================================================

For films premiering in 2025+, null out any 2023/2024 views data.
This is a P0 violation - no views can exist before a title premieres.

Created: 2026-01-30
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

# Configuration
BASE_PATH = Path(r'C:\Users\RoyT6\Downloads')
INPUT_FILE = BASE_PATH / 'BFD_VIEWS_V27.75.parquet'
OUTPUT_FILE = BASE_PATH / 'BFD_VIEWS_V27.76.parquet'  # New version
LOG_FILE = BASE_PATH / 'Credibility Engine' / 'Engine' / 'pre_premiere_correction_log.json'

print("=" * 70)
print("PRE-PREMIERE VIEWS CORRECTION SCRIPT")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 70)

# Load database
print("\nLoading database...")
df = pd.read_parquet(str(INPUT_FILE))
print(f"  Loaded: {len(df):,} rows x {len(df.columns):,} columns")

# Parse premiere year
print("\nParsing premiere dates...")
df['_premiere_year'] = pd.to_datetime(df['premiere_date'], errors='coerce').dt.year
premiere_coverage = df['_premiere_year'].notna().sum()
print(f"  Premiere year parsed: {premiere_coverage:,} / {len(df):,} ({premiere_coverage/len(df)*100:.1f}%)")

# Identify pre-premiere columns by year
def get_views_cols_by_year(df, year):
    """Get all views columns for a specific year."""
    cols = [c for c in df.columns if f'_{year}_' in c and c.startswith('views_')
            and not any(x in c for x in ['lag', 'log', 'bucket', 'pred'])]
    return cols

views_2019 = get_views_cols_by_year(df, 2019)
views_2020 = get_views_cols_by_year(df, 2020)
views_2021 = get_views_cols_by_year(df, 2021)
views_2022 = get_views_cols_by_year(df, 2022)
views_2023 = get_views_cols_by_year(df, 2023)
views_2024 = get_views_cols_by_year(df, 2024)

print(f"\nViews columns by year:")
print(f"  2019: {len(views_2019)}, 2020: {len(views_2020)}, 2021: {len(views_2021)}")
print(f"  2022: {len(views_2022)}, 2023: {len(views_2023)}, 2024: {len(views_2024)}")

# Correction tracking
corrections = {
    'timestamp': datetime.now().isoformat(),
    'input_file': str(INPUT_FILE),
    'output_file': str(OUTPUT_FILE),
    'corrections': []
}

total_nulled = 0

# Null out pre-premiere views
print("\n" + "-" * 50)
print("APPLYING CORRECTIONS")
print("-" * 50)

# Films premiering in 2020 - null 2019 views
mask_2020 = (df['_premiere_year'] == 2020) & (df['title_type'] == 'film')
if mask_2020.any():
    count = mask_2020.sum()
    nulled = 0
    for col in views_2019:
        if col in df.columns:
            before = df.loc[mask_2020, col].notna().sum()
            df.loc[mask_2020, col] = np.nan
            nulled += before
    print(f"  2020 films: {count:,} titles, nulled {nulled:,} cells in 2019 columns")
    corrections['corrections'].append({'premiere_year': 2020, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019]})
    total_nulled += nulled

# Films premiering in 2021 - null 2019-2020 views
mask_2021 = (df['_premiere_year'] == 2021) & (df['title_type'] == 'film')
if mask_2021.any():
    count = mask_2021.sum()
    nulled = 0
    for col in views_2019 + views_2020:
        if col in df.columns:
            before = df.loc[mask_2021, col].notna().sum()
            df.loc[mask_2021, col] = np.nan
            nulled += before
    print(f"  2021 films: {count:,} titles, nulled {nulled:,} cells in 2019-2020 columns")
    corrections['corrections'].append({'premiere_year': 2021, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020]})
    total_nulled += nulled

# Films premiering in 2022 - null 2019-2021 views
mask_2022 = (df['_premiere_year'] == 2022) & (df['title_type'] == 'film')
if mask_2022.any():
    count = mask_2022.sum()
    nulled = 0
    for col in views_2019 + views_2020 + views_2021:
        if col in df.columns:
            before = df.loc[mask_2022, col].notna().sum()
            df.loc[mask_2022, col] = np.nan
            nulled += before
    print(f"  2022 films: {count:,} titles, nulled {nulled:,} cells in 2019-2021 columns")
    corrections['corrections'].append({'premiere_year': 2022, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020, 2021]})
    total_nulled += nulled

# Films premiering in 2023 - null 2019-2022 views
mask_2023 = (df['_premiere_year'] == 2023) & (df['title_type'] == 'film')
if mask_2023.any():
    count = mask_2023.sum()
    nulled = 0
    for col in views_2019 + views_2020 + views_2021 + views_2022:
        if col in df.columns:
            before = df.loc[mask_2023, col].notna().sum()
            df.loc[mask_2023, col] = np.nan
            nulled += before
    print(f"  2023 films: {count:,} titles, nulled {nulled:,} cells in 2019-2022 columns")
    corrections['corrections'].append({'premiere_year': 2023, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020, 2021, 2022]})
    total_nulled += nulled

# Films premiering in 2024 - null 2019-2023 views
mask_2024 = (df['_premiere_year'] == 2024) & (df['title_type'] == 'film')
if mask_2024.any():
    count = mask_2024.sum()
    nulled = 0
    for col in views_2019 + views_2020 + views_2021 + views_2022 + views_2023:
        if col in df.columns:
            before = df.loc[mask_2024, col].notna().sum()
            df.loc[mask_2024, col] = np.nan
            nulled += before
    print(f"  2024 films: {count:,} titles, nulled {nulled:,} cells in 2019-2023 columns")
    corrections['corrections'].append({'premiere_year': 2024, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020, 2021, 2022, 2023]})
    total_nulled += nulled

# Films premiering in 2025 - null 2019-2024 views
mask_2025 = (df['_premiere_year'] == 2025) & (df['title_type'] == 'film')
if mask_2025.any():
    count = mask_2025.sum()
    nulled = 0
    for col in views_2019 + views_2020 + views_2021 + views_2022 + views_2023 + views_2024:
        if col in df.columns:
            before = df.loc[mask_2025, col].notna().sum()
            df.loc[mask_2025, col] = np.nan
            nulled += before
    print(f"  2025 films: {count:,} titles, nulled {nulled:,} cells in 2019-2024 columns")
    corrections['corrections'].append({'premiere_year': 2025, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020, 2021, 2022, 2023, 2024]})
    total_nulled += nulled

# Films premiering in 2026 - null 2019-2025 views
mask_2026 = (df['_premiere_year'] == 2026) & (df['title_type'] == 'film')
if mask_2026.any():
    count = mask_2026.sum()
    nulled = 0
    views_2025 = get_views_cols_by_year(df, 2025)
    for col in views_2019 + views_2020 + views_2021 + views_2022 + views_2023 + views_2024 + views_2025:
        if col in df.columns:
            before = df.loc[mask_2026, col].notna().sum()
            df.loc[mask_2026, col] = np.nan
            nulled += before
    print(f"  2026 films: {count:,} titles, nulled {nulled:,} cells in 2019-2025 columns")
    corrections['corrections'].append({'premiere_year': 2026, 'titles': int(count), 'cells_nulled': int(nulled), 'years_cleared': [2019, 2020, 2021, 2022, 2023, 2024, 2025]})
    total_nulled += nulled

# Drop temporary column
df.drop('_premiere_year', axis=1, inplace=True)

# Summary
print("\n" + "=" * 50)
print("CORRECTION SUMMARY")
print("=" * 50)
print(f"  Total cells nulled: {total_nulled:,}")

corrections['total_cells_nulled'] = int(total_nulled)

# Save corrected database
print(f"\nSaving corrected database to: {OUTPUT_FILE}")
df.to_parquet(str(OUTPUT_FILE), index=False)
size_mb = OUTPUT_FILE.stat().st_size / (1024**2)
print(f"  Saved: {len(df):,} rows x {len(df.columns):,} columns ({size_mb:.1f} MB)")

# Save correction log
with open(LOG_FILE, 'w') as f:
    json.dump(corrections, f, indent=2)
print(f"  Log saved to: {LOG_FILE}")

print("\n" + "=" * 50)
print("CORRECTION COMPLETE")
print("=" * 50)
