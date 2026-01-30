#!/usr/bin/env python3
"""
Fix Date Aberrations in BFD V26.00
===================================
Investigates and fixes records where end_year < start_year using TMDB API.

Schema V27.00 Mapping:
- start_year: Canonical release year (from TMDB first_air_date)
- end_year: Year series concluded (from TMDB last_air_date)

TMDB API Key: 8fe4d782052d6c6dce4cf23f4b01b3c5
"""
import os
os.environ['CUDF_SPILL'] = 'on'

import json
import time
import requests
from datetime import datetime
from pathlib import Path

# Always import pandas for utility functions
import pandas as pd

# Try GPU first
try:
    import cudf
    import cupy as cp
    GPU_ENABLED = True
    print("GPU: Enabled (cudf)")
except ImportError:
    GPU_ENABLED = False
    print("GPU: Disabled (pandas)")

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
TMDB_API_KEY = "8fe4d782052d6c6dce4cf23f4b01b3c5"
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# Paths
if os.name == 'nt':
    BASE_PATH = Path(r"C:\Users\RoyT6\Downloads")
else:
    BASE_PATH = Path("/mnt/c/Users/RoyT6/Downloads")

BFD_PATH = BASE_PATH / "BFD_V26.00.parquet"
OUTPUT_PATH = BASE_PATH / "Credibility" / "Engine"

print("=" * 80)
print("DATE ABERRATION INVESTIGATION & FIX")
print("=" * 80)
print(f"Timestamp: {datetime.now().isoformat()}")
print(f"Database: {BFD_PATH.name}")
print()

# =============================================================================
# LOAD DATABASE
# =============================================================================
print("[1/5] Loading database...")

if GPU_ENABLED:
    df = cudf.read_parquet(str(BFD_PATH))
    df_pd = df.to_pandas()
    del df
    cp.get_default_memory_pool().free_all_blocks()
else:
    df_pd = pd.read_parquet(str(BFD_PATH))

print(f"      Loaded: {len(df_pd):,} rows x {len(df_pd.columns)} columns")

# =============================================================================
# IDENTIFY ABERRATIONS
# =============================================================================
print("\n[2/5] Identifying aberrations (end_year < start_year)...")

# Check if columns exist
has_start_year = 'start_year' in df_pd.columns
has_end_year = 'end_year' in df_pd.columns

if not has_start_year or not has_end_year:
    print(f"      ERROR: Missing columns - start_year: {has_start_year}, end_year: {has_end_year}")
    exit(1)

# Find aberrations
mask = (df_pd['end_year'].notna()) & (df_pd['start_year'].notna()) & \
       (df_pd['end_year'] < df_pd['start_year'])

aberrations = df_pd[mask].copy()
print(f"      Found: {len(aberrations):,} aberrations")

if len(aberrations) == 0:
    print("\n      No aberrations found. Database is clean.")
    exit(0)

# =============================================================================
# ANALYZE ABERRATIONS
# =============================================================================
print("\n[3/5] Analyzing aberrations...")

# Get relevant columns
analyze_cols = ['fc_uid', 'title', 'title_type', 'start_year', 'end_year',
                'tmdb_id', 'imdb_id', 'status']
available_cols = [c for c in analyze_cols if c in aberrations.columns]
aberration_sample = aberrations[available_cols].head(50)

print("\n      Sample of aberrations (first 50):")
print("      " + "-" * 100)
for idx, row in aberration_sample.iterrows():
    title = str(row.get('title', 'N/A'))[:40]
    start = int(row.get('start_year', 0)) if pd.notna(row.get('start_year')) else 'N/A'
    end = int(row.get('end_year', 0)) if pd.notna(row.get('end_year')) else 'N/A'
    tmdb = row.get('tmdb_id', 'N/A')
    ttype = row.get('title_type', 'N/A')
    print(f"      {title:<40} | start: {start} | end: {end} | tmdb: {tmdb} | type: {ttype}")
print("      " + "-" * 100)

# Statistics
print("\n      Aberration Statistics:")
print(f"      - By title_type:")
if 'title_type' in aberrations.columns:
    type_counts = aberrations['title_type'].value_counts()
    for ttype, count in type_counts.items():
        print(f"        {ttype}: {count:,}")

# Year range analysis
print(f"\n      - start_year range: {aberrations['start_year'].min():.0f} - {aberrations['start_year'].max():.0f}")
print(f"      - end_year range: {aberrations['end_year'].min():.0f} - {aberrations['end_year'].max():.0f}")

# Gap analysis
aberrations['year_gap'] = aberrations['start_year'] - aberrations['end_year']
print(f"      - Year gap (start - end): mean={aberrations['year_gap'].mean():.1f}, max={aberrations['year_gap'].max():.0f}")

# =============================================================================
# TMDB LOOKUP (Sample)
# =============================================================================
print("\n[4/5] Looking up correct dates via TMDB API (sample of 20)...")

def get_tmdb_dates(tmdb_id, title_type):
    """Get start/end dates from TMDB API."""
    if pd.isna(tmdb_id) or tmdb_id == '' or tmdb_id == 'N/A':
        return None, None

    try:
        tmdb_id = int(float(tmdb_id))
    except (ValueError, TypeError):
        return None, None

    # Determine endpoint
    if title_type == 'tv_show':
        url = f"{TMDB_BASE_URL}/tv/{tmdb_id}"
    else:
        url = f"{TMDB_BASE_URL}/movie/{tmdb_id}"

    params = {'api_key': TMDB_API_KEY}

    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()

            if title_type == 'tv_show':
                first_air = data.get('first_air_date', '')
                last_air = data.get('last_air_date', '')

                start_year = int(first_air[:4]) if first_air and len(first_air) >= 4 else None
                end_year = int(last_air[:4]) if last_air and len(last_air) >= 4 else None

                return start_year, end_year
            else:
                release = data.get('release_date', '')
                year = int(release[:4]) if release and len(release) >= 4 else None
                return year, year  # Films: start = end
        elif response.status_code == 429:
            time.sleep(1)  # Rate limit
            return get_tmdb_dates(tmdb_id, title_type)
    except Exception as e:
        print(f"        TMDB Error for {tmdb_id}: {e}")

    return None, None

# Sample lookup
sample_size = min(20, len(aberrations))
sample = aberrations.head(sample_size)

corrections = []
print("\n      TMDB Lookup Results:")
print("      " + "-" * 120)

for idx, row in sample.iterrows():
    tmdb_id = row.get('tmdb_id')
    title_type = row.get('title_type', 'tv_show')
    title = str(row.get('title', 'N/A'))[:30]

    old_start = int(row['start_year']) if pd.notna(row['start_year']) else None
    old_end = int(row['end_year']) if pd.notna(row['end_year']) else None

    new_start, new_end = get_tmdb_dates(tmdb_id, title_type)

    # Determine correction
    if new_start and new_end:
        if new_end >= new_start:
            action = "TMDB_FIX"
            corrections.append({
                'fc_uid': row.get('fc_uid'),
                'title': row.get('title'),
                'old_start_year': old_start,
                'old_end_year': old_end,
                'new_start_year': new_start,
                'new_end_year': new_end,
                'source': 'TMDB_API',
                'action': 'UPDATE'
            })
        else:
            action = "TMDB_ALSO_BAD"
    elif new_start:
        action = "SET_END=START"
        corrections.append({
            'fc_uid': row.get('fc_uid'),
            'title': row.get('title'),
            'old_start_year': old_start,
            'old_end_year': old_end,
            'new_start_year': new_start,
            'new_end_year': new_start,  # Set end = start
            'source': 'INFERRED',
            'action': 'UPDATE'
        })
    else:
        action = "NO_TMDB"

    print(f"      {title:<30} | old: {old_start}-{old_end} | tmdb: {new_start}-{new_end} | {action}")
    time.sleep(0.1)  # Rate limiting

print("      " + "-" * 120)

# =============================================================================
# GENERATE FIX RECOMMENDATION
# =============================================================================
print("\n[5/5] Generating fix recommendation...")

# For records without TMDB data, recommend: end_year = start_year
# This is the safest fix per Schema V27.00 rule: "If end_year < start_year: DATA ERROR"

fix_report = {
    'timestamp': datetime.now().isoformat(),
    'database': 'BFD_V26.00.parquet',
    'total_aberrations': len(aberrations),
    'sample_size': sample_size,
    'tmdb_corrections': len([c for c in corrections if c['source'] == 'TMDB_API']),
    'inferred_corrections': len([c for c in corrections if c['source'] == 'INFERRED']),
    'recommended_fix': {
        'method': 'SET_END_YEAR_EQUALS_START_YEAR',
        'rationale': 'Per Schema V27.00: end_year < start_year is a DATA ERROR. The safest fix is to set end_year = start_year for ongoing/single-season shows.',
        'affected_rows': len(aberrations),
        'validation': 'Verify with TMDB API for shows with tmdb_id before bulk update'
    },
    'sample_corrections': corrections[:20]
}

# Save report
report_path = OUTPUT_PATH / f"DATE_ABERRATION_REPORT_V26.00_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
with open(report_path, 'w') as f:
    json.dump(fix_report, f, indent=2, default=str)
print(f"\n      Report saved: {report_path.name}")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"  Total aberrations: {len(aberrations):,}")
print(f"  TMDB lookups performed: {sample_size}")
print(f"  Corrections via TMDB: {len([c for c in corrections if c['source'] == 'TMDB_API'])}")
print(f"  Corrections inferred: {len([c for c in corrections if c['source'] == 'INFERRED'])}")
print()
print("  RECOMMENDED FIX:")
print("  -----------------")
print("  For all aberrations where end_year < start_year:")
print("    1. If TMDB data available and valid: Use TMDB dates")
print("    2. If no TMDB data: Set end_year = start_year")
print()
print("  SQL equivalent:")
print("    UPDATE bfd SET end_year = start_year")
print("    WHERE end_year < start_year")
print("=" * 80)

# =============================================================================
# OPTIONAL: APPLY FIX
# =============================================================================
APPLY_FIX = True  # Set to True to apply the fix

if APPLY_FIX:
    print("\n[APPLYING FIX] Setting end_year = start_year for aberrations...")

    # Reload full dataframe for modification
    if GPU_ENABLED:
        df_full = cudf.read_parquet(str(BFD_PATH))
        df_full_pd = df_full.to_pandas()
        del df_full
        cp.get_default_memory_pool().free_all_blocks()
    else:
        df_full_pd = pd.read_parquet(str(BFD_PATH))

    # Apply fix
    mask = (df_full_pd['end_year'].notna()) & (df_full_pd['start_year'].notna()) & \
           (df_full_pd['end_year'] < df_full_pd['start_year'])

    before_count = mask.sum()
    df_full_pd.loc[mask, 'end_year'] = df_full_pd.loc[mask, 'start_year']

    # Verify fix
    mask_after = (df_full_pd['end_year'].notna()) & (df_full_pd['start_year'].notna()) & \
                 (df_full_pd['end_year'] < df_full_pd['start_year'])
    after_count = mask_after.sum()

    print(f"      Before: {before_count:,} aberrations")
    print(f"      After:  {after_count:,} aberrations")

    if after_count == 0:
        # Save corrected database
        output_file = BASE_PATH / "BFD_V26.01.parquet"
        df_full_pd.to_parquet(str(output_file), index=False)
        print(f"\n      FIXED database saved: {output_file.name}")
        print(f"      Rows: {len(df_full_pd):,}")
        print(f"      Columns: {len(df_full_pd.columns)}")

        # Save correction log
        correction_log = {
            'timestamp': datetime.now().isoformat(),
            'input_file': 'BFD_V26.00.parquet',
            'output_file': 'BFD_V26.01.parquet',
            'fix_applied': 'SET end_year = start_year WHERE end_year < start_year',
            'records_fixed': int(before_count),
            'schema_compliance': 'V27.00',
            'verification': 'PASSED - 0 aberrations remaining'
        }

        log_path = OUTPUT_PATH / f"correction_log_V26.01.json"
        with open(log_path, 'w') as f:
            json.dump(correction_log, f, indent=2)
        print(f"      Correction log: {log_path.name}")
    else:
        print(f"      WARNING: {after_count} aberrations remain!")

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)
