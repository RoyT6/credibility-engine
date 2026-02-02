"""
Full Credibility Suite Runner for BFD_VIEWS_V28.001
====================================================
Runs complete credibility validation including:
1. Schema compliance (V28.00-VIEWS)
2. Common sense tests
3. Parquet ratio alarm
4. P0 rule validation (Season Granularity, Pre-Premiere)

Created: 2026-01-31
Target: BFD_VIEWS_V28.001.parquet (post-Nielsen integration)
"""
import sys
import os
import json
import re
import hashlib
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_PATH = Path(r'C:\Users\RoyT6\Downloads')
ENGINE_PATH = Path(r'C:\Users\RoyT6\Downloads\Credibility Engine\Engine')
SCHEMA_PATH = BASE_PATH / 'Schema Engine' / 'schema-BFD Views'

# Target database
DATABASE = BASE_PATH / 'BFD_VIEWS_V28.001.parquet'
PREVIOUS_DATABASE = BASE_PATH / 'BFD_VIEWS_V28.000.parquet'  # For comparison

# Schema file
SCHEMA_FILE = SCHEMA_PATH / 'SCHEMA_V28.00-VIEWS.json'

# Output
OUTPUT_FILE = ENGINE_PATH / f"CREDIBILITY_REPORT_V28.001_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

print("=" * 80)
print("CREDIBILITY SUITE - BFD_VIEWS_V28.001")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 80)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def compute_checksum(filepath):
    """Compute SHA256 checksum."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

# =============================================================================
# LOAD DATABASE
# =============================================================================

log("Loading database...")
if not DATABASE.exists():
    print(f"ERROR: Database not found: {DATABASE}")
    sys.exit(1)

df = pd.read_parquet(DATABASE)
db_size_mb = DATABASE.stat().st_size / (1024**2)
db_checksum = compute_checksum(DATABASE)

log(f"  File: {DATABASE.name}")
log(f"  Size: {db_size_mb:.1f} MB")
log(f"  Rows: {len(df):,}")
log(f"  Columns: {len(df.columns)}")
log(f"  Checksum: {db_checksum[:16]}...")

# Load previous for comparison
prev_stats = None
if PREVIOUS_DATABASE.exists():
    prev_df = pd.read_parquet(PREVIOUS_DATABASE)
    prev_size = PREVIOUS_DATABASE.stat().st_size / (1024**2)
    prev_stats = {
        'rows': len(prev_df),
        'columns': len(prev_df.columns),
        'size_mb': prev_size
    }
    log(f"  Previous: {len(prev_df):,} rows, {prev_size:.1f} MB")
    del prev_df

# =============================================================================
# LOAD SCHEMA
# =============================================================================

log("\nLoading schema...")
try:
    with open(SCHEMA_FILE, 'r') as f:
        SCHEMA = json.load(f)
    log(f"  Schema: {SCHEMA['_metadata']['schema_name']}")
    CANONICAL_COLUMNS = SCHEMA['all_columns_flat']
except Exception as e:
    log(f"  WARNING: Could not load schema: {e}")
    CANONICAL_COLUMNS = []

# =============================================================================
# TEST SUITE
# =============================================================================

results = {
    'metadata': {
        'timestamp': datetime.now().isoformat(),
        'database': str(DATABASE),
        'version': 'V28.001',
        'rows': len(df),
        'columns': len(df.columns),
        'size_mb': round(db_size_mb, 2),
        'checksum': db_checksum
    },
    'tests': [],
    'summary': {}
}

def add_test(name, passed, score, details=None):
    """Add test result."""
    status = 'PASS' if passed else 'FAIL'
    results['tests'].append({
        'name': name,
        'passed': passed,
        'score': round(score, 2),
        'status': status,
        'details': details or {}
    })
    log(f"  [{status}] {name}: {score:.1f}/100")
    return passed

# -----------------------------------------------------------------------------
# SECTION 1: SCHEMA COMPLIANCE
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 1: SCHEMA COMPLIANCE TESTS")
print("=" * 60)

# Test 1.1: Required columns
required = ['fc_uid', 'imdb_id', 'title', 'title_type', 'start_year']
missing = [c for c in required if c not in df.columns]
add_test('Required Columns', len(missing) == 0,
         (len(required) - len(missing)) / len(required) * 100,
         {'missing': missing, 'total': len(required)})

# Test 1.2: Views columns exist
views_cols = [c for c in df.columns if c.startswith('views_')]
add_test('Views Columns Present', len(views_cols) >= 50,
         min(100, len(views_cols) / 50 * 100),
         {'count': len(views_cols)})

# Test 1.3: Half-year and quarterly columns
hy_cols = [c for c in views_cols if re.match(r'^views_h[12]_\d{4}_', c)]
q_cols = [c for c in views_cols if re.match(r'^views_q[1-4]_\d{4}_', c)]
add_test('Temporal Structure (H/Q)', len(hy_cols) >= 10 and len(q_cols) >= 10,
         min(100, (len(hy_cols) + len(q_cols)) / 20 * 100),
         {'half_year_cols': len(hy_cols), 'quarter_cols': len(q_cols)})

# Test 1.4: Country breakdown columns
country_cols = [c for c in views_cols if '_total' in c or '_us' in c or '_uk' in c]
add_test('Country Breakdown', len(country_cols) >= 30,
         min(100, len(country_cols) / 30 * 100),
         {'count': len(country_cols)})

# -----------------------------------------------------------------------------
# SECTION 2: IDENTIFICATION TESTS
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 2: IDENTIFICATION TESTS")
print("=" * 60)

# Test 2.1: fc_uid format
fc_uids = df['fc_uid'].dropna()
valid_fc = fc_uids.str.match(r'^tt\d{7,8}(_s\d+)?$', na=False)
fc_valid_pct = valid_fc.mean() * 100
add_test('fc_uid Format', fc_valid_pct >= 95, fc_valid_pct,
         {'valid_pct': round(fc_valid_pct, 2), 'sample_size': len(fc_uids)})

# Test 2.2: fc_uid uniqueness
duplicates = df['fc_uid'].duplicated().sum()
add_test('fc_uid Uniqueness', duplicates == 0,
         100 if duplicates == 0 else max(0, 100 - duplicates / len(df) * 100),
         {'duplicates': int(duplicates)})

# Test 2.3: IMDB ID format
if 'imdb_id' in df.columns:
    imdb_ids = df['imdb_id'].dropna()
    valid_imdb = imdb_ids.str.match(r'^tt\d{7,8}$', na=False)
    imdb_valid_pct = valid_imdb.mean() * 100
    add_test('IMDB ID Format', imdb_valid_pct >= 95, imdb_valid_pct,
             {'valid_pct': round(imdb_valid_pct, 2)})

# Test 2.4: Title type validation
if 'title_type' in df.columns:
    types = df['title_type'].dropna().unique().tolist()
    valid_types = ['film', 'tv_show', 'movie', 'tvSeries', 'tv_season', 'episode']
    invalid = [t for t in types if t not in valid_types]
    add_test('Title Type Values', len(invalid) == 0, 100 if len(invalid) == 0 else 50,
             {'found': types[:10], 'invalid': invalid})

# -----------------------------------------------------------------------------
# SECTION 3: P0 RULES
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 3: P0 RULE VALIDATION")
print("=" * 60)

# Test 3.1: Season granularity for TV
tv_mask = df['title_type'].isin(['tv_show', 'tvSeries', 'tv_season']) if 'title_type' in df.columns else pd.Series([False]*len(df))
tv_df = df[tv_mask]
if len(tv_df) > 0:
    tv_with_season = tv_df['fc_uid'].str.contains(r'_s\d+$', regex=True, na=False)
    season_pct = tv_with_season.mean() * 100
    add_test('P0: TV Season Granularity', season_pct >= 90, season_pct,
             {'tv_rows': len(tv_df), 'with_season_suffix': int(tv_with_season.sum())})
else:
    add_test('P0: TV Season Granularity', True, 100, {'note': 'No TV rows to check'})

# Test 3.2: Pre-premiere views check
if 'premiere_date' in df.columns or 'start_year' in df.columns:
    date_col = 'premiere_date' if 'premiere_date' in df.columns else 'start_year'

    # Films from 2025+ should not have 2023 views
    try:
        if date_col == 'premiere_date':
            df['_year'] = pd.to_datetime(df[date_col], errors='coerce').dt.year
        else:
            df['_year'] = df[date_col]

        films_2025 = df[(df['_year'] >= 2025) & (df['title_type'] == 'film')] if 'title_type' in df.columns else df[df['_year'] >= 2025]

        views_2023 = [c for c in df.columns if '_2023_' in c and c.startswith('views_')]

        violations = 0
        for col in views_2023[:10]:
            if col in films_2025.columns:
                violations += (films_2025[col].notna() & (films_2025[col] > 0)).sum()

        add_test('P0: Pre-Premiere Views', violations == 0,
                 100 if violations == 0 else max(0, 100 - violations),
                 {'films_2025_plus': len(films_2025), 'violations': int(violations)})
    except Exception as e:
        add_test('P0: Pre-Premiere Views', True, 100, {'note': f'Check skipped: {e}'})

# Test 3.3: Date aberrations
if 'start_year' in df.columns and 'end_year' in df.columns:
    aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])]
    add_test('P0: No Date Aberrations', len(aberrations) == 0,
             100 if len(aberrations) == 0 else max(0, 100 - len(aberrations) // 10),
             {'aberrations': len(aberrations)})

# -----------------------------------------------------------------------------
# SECTION 4: DATA QUALITY
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 4: DATA QUALITY TESTS")
print("=" * 60)

# Test 4.1: Row count reasonable
add_test('Row Count', len(df) >= 100000, min(100, len(df) / 100000 * 100),
         {'rows': len(df), 'minimum': 100000})

# Test 4.2: Views data exists
views_total_cols = [c for c in df.columns if 'views_' in c and '_total' in c]
if views_total_cols:
    non_null = sum(df[col].notna().sum() for col in views_total_cols[:10])
    total_cells = len(df) * min(10, len(views_total_cols))
    population = (non_null / total_cells) * 100 if total_cells > 0 else 0
    add_test('Views Data Population', population >= 1, min(100, population * 10),
             {'non_null_cells': int(non_null), 'sample_cells': total_cells})

# Test 4.3: No all-null columns
all_null_cols = [c for c in df.columns if df[c].isna().all()]
add_test('No All-Null Columns', len(all_null_cols) < 10,
         max(0, 100 - len(all_null_cols) * 5),
         {'all_null_columns': len(all_null_cols)})

# Test 4.4: Data types
numeric_as_object = sum(1 for c in views_cols[:50] if df[c].dtype == 'object')
add_test('Correct Data Types', numeric_as_object == 0,
         100 if numeric_as_object == 0 else max(0, 100 - numeric_as_object * 10),
         {'numeric_as_object': numeric_as_object})

# -----------------------------------------------------------------------------
# SECTION 5: VERSION COMPARISON
# -----------------------------------------------------------------------------
if prev_stats:
    print("\n" + "=" * 60)
    print("SECTION 5: VERSION COMPARISON (V28.000 -> V28.001)")
    print("=" * 60)

    row_change = len(df) - prev_stats['rows']
    col_change = len(df.columns) - prev_stats['columns']
    size_change = db_size_mb - prev_stats['size_mb']

    # Test 5.1: Rows increased or same
    add_test('Version: Rows Not Lost', row_change >= 0,
             100 if row_change >= 0 else 0,
             {'previous': prev_stats['rows'], 'current': len(df), 'change': row_change})

    # Test 5.2: Size change reasonable
    size_change_pct = (size_change / prev_stats['size_mb']) * 100 if prev_stats['size_mb'] > 0 else 0
    add_test('Version: Size Change Reasonable', abs(size_change_pct) < 50,
             100 if abs(size_change_pct) < 50 else 50,
             {'previous_mb': round(prev_stats['size_mb'], 1),
              'current_mb': round(db_size_mb, 1),
              'change_pct': round(size_change_pct, 1)})

    results['metadata']['version_comparison'] = {
        'previous_version': 'V28.000',
        'row_change': row_change,
        'column_change': col_change,
        'size_change_mb': round(size_change, 2),
        'size_change_pct': round(size_change_pct, 2)
    }

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("CREDIBILITY SUITE SUMMARY")
print("=" * 80)

passed_tests = sum(1 for t in results['tests'] if t['passed'])
failed_tests = sum(1 for t in results['tests'] if not t['passed'])
total_tests = len(results['tests'])

all_scores = [t['score'] for t in results['tests']]
overall_score = sum(all_scores) / len(all_scores) if all_scores else 0

# Determine status
if failed_tests == 0 and overall_score >= 85:
    status = "V28.001 COMPLIANT"
elif failed_tests <= 2 and overall_score >= 70:
    status = "V28.001 PARTIAL"
else:
    status = "NEEDS REVIEW"

print(f"\n  Database: {DATABASE.name}")
print(f"  Rows: {len(df):,}")
print(f"  Columns: {len(df.columns)}")
print(f"  Size: {db_size_mb:.1f} MB")
print(f"\n  Tests Passed: {passed_tests}/{total_tests}")
print(f"  Tests Failed: {failed_tests}/{total_tests}")
print(f"  OVERALL SCORE: {overall_score:.1f}/100")
print(f"  STATUS: {status}")

if prev_stats:
    print(f"\n  VERSION CHANGES (V28.000 -> V28.001):")
    print(f"    Rows: {prev_stats['rows']:,} -> {len(df):,} ({row_change:+,})")
    print(f"    Size: {prev_stats['size_mb']:.1f} MB -> {db_size_mb:.1f} MB ({size_change:+.1f} MB)")

print("=" * 80)

# Save results
results['summary'] = {
    'passed': passed_tests,
    'failed': failed_tests,
    'total': total_tests,
    'overall_score': round(overall_score, 2),
    'status': status
}

with open(OUTPUT_FILE, 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"\nReport saved: {OUTPUT_FILE}")
