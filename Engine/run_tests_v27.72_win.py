"""
Run credibility tests for BFD V27.72 Split Schema (Windows version)
====================================================================

Tests the new V27.72 split database schema:
- BFD_META_V27.72.parquet   - Core metadata
- BFD_ML_V27.72.parquet     - ML features
- BFD_VIEWS_V27.72.parquet  - Views/engagement data
- CREATIVE_TALENT_V27.66    - Cast/crew
- SEASON_AGGREGATES_V27.66  - Season data

Created: 2026-01-27
"""
import sys
import os
sys.path.insert(0, r"C:\Users\RoyT6\Downloads\Credibility\Engine")

from pathlib import Path
from datetime import datetime
import json

# Import centralized config
from db_config import (
    DATABASE_FILES, CURRENT_VERSION, BASE_PATH, ENGINE_PATH,
    validate_database_files, get_total_database_size, is_split_schema
)

print("=" * 80)
print(f"CREDIBILITY TEST SUITE - BFD V{CURRENT_VERSION} (SPLIT SCHEMA)")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 80)

# Validate all database files exist
print("\n" + "-" * 60)
print("DATABASE FILE VALIDATION")
print("-" * 60)

file_status = validate_database_files()
all_files_exist = True
for name, info in file_status.items():
    status = "OK" if info['exists'] else "MISSING"
    size = f"{info['size_mb']:.1f} MB" if info['exists'] else "N/A"
    print(f"  {name.upper():12} [{status}] {size:>10}")
    if not info['exists']:
        all_files_exist = False

if not all_files_exist:
    print("\nERROR: Some database files are missing!")
    sys.exit(1)

print(f"\nTotal Database Size: {get_total_database_size():.1f} MB")

# Use pandas (Windows)
import pandas as pd
import numpy as np

print("\nUsing: pandas (CPU)")

# =============================================================================
# LOAD DATABASES
# =============================================================================

print("\n" + "-" * 60)
print("LOADING DATABASES...")
print("-" * 60)

try:
    df_meta = pd.read_parquet(str(DATABASE_FILES['meta']))
    print(f"  META:    {len(df_meta):,} rows x {len(df_meta.columns):,} columns")

    df_ml = pd.read_parquet(str(DATABASE_FILES['ml']))
    print(f"  ML:      {len(df_ml):,} rows x {len(df_ml.columns):,} columns")

    df_views = pd.read_parquet(str(DATABASE_FILES['views']))
    print(f"  VIEWS:   {len(df_views):,} rows x {len(df_views.columns):,} columns")

    df_talent = pd.read_parquet(str(DATABASE_FILES['talent']))
    print(f"  TALENT:  {len(df_talent):,} rows x {len(df_talent.columns):,} columns")

    df_seasons = pd.read_parquet(str(DATABASE_FILES['seasons']))
    print(f"  SEASONS: {len(df_seasons):,} rows x {len(df_seasons.columns):,} columns")

    total_cols = len(df_meta.columns) + len(df_ml.columns) + len(df_views.columns) - 2  # subtract duplicate fc_uid
    print(f"\n  TOTAL: {len(df_meta):,} rows x {total_cols:,} columns (META+ML+VIEWS)")

except Exception as e:
    print(f"ERROR loading databases: {e}")
    sys.exit(1)


# =============================================================================
# V27.72 SCHEMA TESTS
# =============================================================================

def run_meta_tests(df):
    """Run tests on META table."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("META TABLE TESTS")
    print("=" * 60)

    # Test 1: Required columns
    required = ['fc_uid', 'imdb_id', 'title', 'title_type', 'start_year', 'genres']
    missing = [c for c in required if c not in df.columns]
    passed = len(missing) == 0
    results['tests'].append({
        'name': 'META Required Columns',
        'passed': passed,
        'score': 100 if passed else 0,
        'details': {'missing': missing}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] Required Columns: {len(required) - len(missing)}/{len(required)}")
    results['passed' if passed else 'failed'] += 1

    # Test 2: IMDB ID format (tt followed by 7-8 digits)
    if 'imdb_id' in df.columns:
        sample = df['imdb_id'].dropna().head(10000)
        valid_pattern = sample.str.match(r'^tt\d{7,8}$', na=False)
        valid_pct = valid_pattern.mean() * 100
        passed = valid_pct >= 95
        results['tests'].append({
            'name': 'IMDB ID Format',
            'passed': passed,
            'score': valid_pct,
            'details': {'valid_pct': round(valid_pct, 2), 'sample_size': len(sample)}
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] IMDB ID Format: {valid_pct:.1f}% valid")
        results['passed' if passed else 'failed'] += 1

    # Test 3: Title consistency
    if 'title' in df.columns:
        empty_titles = (df['title'].isna() | (df['title'] == '')).sum()
        short_titles = (df['title'].str.len() < 2).sum()
        long_titles = (df['title'].str.len() > 300).sum()
        total_issues = empty_titles + short_titles + long_titles
        passed = total_issues < len(df) * 0.01  # Less than 1%
        results['tests'].append({
            'name': 'Title Consistency',
            'passed': passed,
            'score': 100 - (total_issues / len(df) * 100),
            'details': {'empty': int(empty_titles), 'short': int(short_titles), 'long': int(long_titles)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Title Consistency: {total_issues:,} issues ({total_issues/len(df)*100:.2f}%)")
        results['passed' if passed else 'warnings'] += 1

    # Test 4: Year plausibility (1895-2030)
    if 'start_year' in df.columns:
        valid_years = df['start_year'].dropna()
        out_of_range = ((valid_years < 1895) | (valid_years > 2030)).sum()
        passed = out_of_range < len(valid_years) * 0.01
        results['tests'].append({
            'name': 'Year Plausibility',
            'passed': passed,
            'score': 100 - (out_of_range / len(valid_years) * 100) if len(valid_years) > 0 else 0,
            'details': {'out_of_range': int(out_of_range), 'total_with_year': len(valid_years)}
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] Year Plausibility: {out_of_range:,} out of range")
        results['passed' if passed else 'failed'] += 1

    # Test 5: Date aberrations (end_year >= start_year)
    if 'start_year' in df.columns and 'end_year' in df.columns:
        aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) &
                        (df['end_year'] < df['start_year'])]
        aberration_count = len(aberrations)
        passed = aberration_count == 0
        results['tests'].append({
            'name': 'Date Aberrations',
            'passed': passed,
            'score': 100 if passed else max(0, 100 - aberration_count),
            'details': {'aberrations': aberration_count}
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] Date Aberrations: {aberration_count}")
        results['passed' if passed else 'failed'] += 1

    # Test 6: Genre coverage
    if 'genres' in df.columns:
        all_genres = df['genres'].dropna().str.lower()
        key_genres = ['drama', 'comedy', 'action', 'horror', 'documentary', 'animation', 'romance', 'thriller']
        found_genres = sum(1 for g in key_genres if all_genres.str.contains(g, na=False).any())
        passed = found_genres >= 6
        results['tests'].append({
            'name': 'Genre Coverage',
            'passed': passed,
            'score': (found_genres / len(key_genres)) * 100,
            'details': {'found': found_genres, 'expected': len(key_genres)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Genre Coverage: {found_genres}/{len(key_genres)} key genres")
        results['passed' if passed else 'warnings'] += 1

    # Test 7: title_type validation
    if 'title_type' in df.columns:
        unique_types = df['title_type'].dropna().unique().tolist()
        valid_types = ['film', 'tv_show', 'movie', 'tv_season']
        invalid = [t for t in unique_types if t not in valid_types]
        passed = len(invalid) == 0
        results['tests'].append({
            'name': 'Title Type Validation',
            'passed': passed,
            'score': 100 if passed else 50,
            'details': {'types_found': unique_types[:10], 'invalid': invalid}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Title Types: {len(unique_types)} types found")
        results['passed' if passed else 'warnings'] += 1

    # Test 8: fc_uid format
    if 'fc_uid' in df.columns:
        sample = df['fc_uid'].dropna().head(1000)
        valid = sum(1 for uid in sample if uid and (str(uid).startswith('tt') or '_s' in str(uid) or '_m' in str(uid)))
        pct = (valid / len(sample)) * 100 if len(sample) > 0 else 0
        passed = pct >= 90
        results['tests'].append({
            'name': 'fc_uid Format',
            'passed': passed,
            'score': pct,
            'details': {'valid': valid, 'sample': len(sample)}
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] fc_uid Format: {pct:.1f}% valid")
        results['passed' if passed else 'failed'] += 1

    # Test 9: Row count
    expected_min = 400000
    passed = len(df) >= expected_min
    results['tests'].append({
        'name': 'Row Count',
        'passed': passed,
        'score': 100 if passed else (len(df) / expected_min) * 100,
        'details': {'actual': len(df), 'expected_min': expected_min}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] Row Count: {len(df):,} (expected >= {expected_min:,})")
    results['passed' if passed else 'failed'] += 1

    # Test 10: Column count
    expected_min_cols = 1000
    passed = len(df.columns) >= expected_min_cols
    results['tests'].append({
        'name': 'Column Count',
        'passed': passed,
        'score': 100 if passed else 80,
        'details': {'actual': len(df.columns), 'expected_min': expected_min_cols}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Column Count: {len(df.columns)} (expected >= {expected_min_cols})")
    results['passed' if passed else 'warnings'] += 1

    return results


def run_views_tests(df):
    """Run tests on VIEWS table."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("VIEWS TABLE TESTS")
    print("=" * 60)

    # Test 1: Required columns
    required = ['fc_uid', 'views_estimated', 'flixpatrol_points']
    missing = [c for c in required if c not in df.columns]
    passed = len(missing) == 0
    results['tests'].append({
        'name': 'VIEWS Required Columns',
        'passed': passed,
        'score': 100 if passed else 50,
        'details': {'missing': missing}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Required Columns: {len(required) - len(missing)}/{len(required)}")
    results['passed' if passed else 'warnings'] += 1

    # Test 2: Temporal views columns (h1/h2 pattern)
    temporal_cols = [c for c in df.columns if c.startswith('views_h') and '_20' in c]
    passed = len(temporal_cols) >= 100
    results['tests'].append({
        'name': 'Temporal Views Columns',
        'passed': passed,
        'score': min(100, len(temporal_cols)),
        'details': {'count': len(temporal_cols)}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Temporal Views Columns: {len(temporal_cols)}")
    results['passed' if passed else 'warnings'] += 1

    # Test 3: 22-country allocation
    countries_22 = ['us', 'gb', 'de', 'fr', 'br', 'mx', 'au', 'ca', 'es', 'it',
                    'jp', 'kr', 'in', 'nl', 'se', 'be', 'dk', 'fi', 'no', 'ar', 'total']
    found_countries = set()
    for col in df.columns:
        for country in countries_22:
            if f'_{country}' in col:
                found_countries.add(country)
    country_pct = (len(found_countries) / len(countries_22)) * 100
    passed = country_pct >= 80
    results['tests'].append({
        'name': '22-Country Allocation',
        'passed': passed,
        'score': country_pct,
        'details': {'found': len(found_countries), 'expected': len(countries_22), 'countries': list(found_countries)[:10]}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Country Allocation: {len(found_countries)}/{len(countries_22)} countries")
    results['passed' if passed else 'warnings'] += 1

    # Test 4: FlixPatrol columns
    fp_cols = ['flixpatrol_id', 'flixpatrol_points', 'netflix_hours_viewed', 'netflix_views']
    found_fp = [c for c in fp_cols if c in df.columns]
    passed = len(found_fp) >= 2
    results['tests'].append({
        'name': 'FlixPatrol/Netflix Columns',
        'passed': passed,
        'score': (len(found_fp) / len(fp_cols)) * 100,
        'details': {'found': found_fp}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] FlixPatrol/Netflix Columns: {len(found_fp)}/{len(fp_cols)}")
    results['passed' if passed else 'warnings'] += 1

    # Test 5: views_estimated has data
    if 'views_estimated' in df.columns:
        non_null = (df['views_estimated'] > 0).sum()
        pct = (non_null / len(df)) * 100
        passed = pct >= 10  # At least 10% should have views
        results['tests'].append({
            'name': 'views_estimated Population',
            'passed': passed,
            'score': min(100, pct * 2),  # Scale to 100
            'details': {'non_null': int(non_null), 'percentage': round(pct, 2)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] views_estimated: {non_null:,} rows ({pct:.1f}%)")
        results['passed' if passed else 'warnings'] += 1

    # Test 6: Negative values check
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:50]  # Sample first 50
    negative_issues = 0
    for col in numeric_cols:
        if 'views' in col.lower() or 'points' in col.lower():
            if (df[col] < 0).any():
                negative_issues += 1
    passed = negative_issues == 0
    results['tests'].append({
        'name': 'No Negative Values',
        'passed': passed,
        'score': 100 if passed else 80,
        'details': {'columns_with_negatives': negative_issues}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Negative Values Check: {negative_issues} columns with negatives")
    results['passed' if passed else 'warnings'] += 1

    return results


def run_ml_tests(df):
    """Run tests on ML features table."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("ML TABLE TESTS")
    print("=" * 60)

    # Test 1: fc_uid exists
    passed = 'fc_uid' in df.columns
    results['tests'].append({
        'name': 'ML Primary Key',
        'passed': passed,
        'score': 100 if passed else 0,
        'details': {}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] Primary Key (fc_uid)")
    results['passed' if passed else 'failed'] += 1

    # Test 2: Lag features
    lag_cols = [c for c in df.columns if '_lag' in c]
    passed = len(lag_cols) >= 20
    results['tests'].append({
        'name': 'Lag Features',
        'passed': passed,
        'score': min(100, len(lag_cols) * 2),
        'details': {'count': len(lag_cols)}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Lag Features: {len(lag_cols)} columns")
    results['passed' if passed else 'warnings'] += 1

    # Test 3: Roll features
    roll_cols = [c for c in df.columns if '_roll' in c]
    passed = len(roll_cols) >= 20
    results['tests'].append({
        'name': 'Roll Features',
        'passed': passed,
        'score': min(100, len(roll_cols) * 2),
        'details': {'count': len(roll_cols)}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Roll Features: {len(roll_cols)} columns")
    results['passed' if passed else 'warnings'] += 1

    # Test 4: Row count matches META
    passed = len(df) == len(df_meta)
    results['tests'].append({
        'name': 'Row Count Match',
        'passed': passed,
        'score': 100 if passed else 0,
        'details': {'ml_rows': len(df), 'meta_rows': len(df_meta)}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] Row Count Match: ML={len(df):,} META={len(df_meta):,}")
    results['passed' if passed else 'failed'] += 1

    return results


def run_join_integrity_tests():
    """Test that tables can be joined correctly."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("JOIN INTEGRITY TESTS")
    print("=" * 60)

    # Test 1: META-ML join integrity
    meta_uids = set(df_meta['fc_uid'].dropna())
    ml_uids = set(df_ml['fc_uid'].dropna())
    overlap = len(meta_uids & ml_uids)
    passed = overlap == len(meta_uids)
    results['tests'].append({
        'name': 'META-ML Join',
        'passed': passed,
        'score': (overlap / len(meta_uids)) * 100 if len(meta_uids) > 0 else 0,
        'details': {'meta_unique': len(meta_uids), 'ml_unique': len(ml_uids), 'overlap': overlap}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] META-ML Join: {overlap:,}/{len(meta_uids):,} match")
    results['passed' if passed else 'failed'] += 1

    # Test 2: META-VIEWS join integrity
    views_uids = set(df_views['fc_uid'].dropna())
    overlap = len(meta_uids & views_uids)
    passed = overlap == len(meta_uids)
    results['tests'].append({
        'name': 'META-VIEWS Join',
        'passed': passed,
        'score': (overlap / len(meta_uids)) * 100 if len(meta_uids) > 0 else 0,
        'details': {'meta_unique': len(meta_uids), 'views_unique': len(views_uids), 'overlap': overlap}
    })
    print(f"  [{'PASS' if passed else 'FAIL'}] META-VIEWS Join: {overlap:,}/{len(meta_uids):,} match")
    results['passed' if passed else 'failed'] += 1

    # Test 3: SEASONS references valid fc_uids
    if 'fc_uid' in df_seasons.columns:
        season_uids = set(df_seasons['fc_uid'].dropna())
        overlap = len(meta_uids & season_uids)
        pct = (overlap / len(season_uids)) * 100 if len(season_uids) > 0 else 0
        passed = pct >= 95
        results['tests'].append({
            'name': 'SEASONS References Valid',
            'passed': passed,
            'score': pct,
            'details': {'season_unique': len(season_uids), 'valid_refs': overlap}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] SEASONS References: {overlap:,}/{len(season_uids):,} valid ({pct:.1f}%)")
        results['passed' if passed else 'warnings'] += 1

    # Test 4: TALENT references valid fc_uids
    if 'fc_uid' in df_talent.columns:
        talent_uids = set(df_talent['fc_uid'].dropna())
        overlap = len(meta_uids & talent_uids)
        pct = (overlap / len(talent_uids)) * 100 if len(talent_uids) > 0 else 0
        passed = pct >= 95
        results['tests'].append({
            'name': 'TALENT References Valid',
            'passed': passed,
            'score': pct,
            'details': {'talent_unique': len(talent_uids), 'valid_refs': overlap}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] TALENT References: {overlap:,}/{len(talent_uids):,} valid ({pct:.1f}%)")
        results['passed' if passed else 'warnings'] += 1

    return results


def run_talent_tests(df):
    """Run tests on CREATIVE_TALENT table."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("TALENT TABLE TESTS")
    print("=" * 60)

    # Test 1: Required columns
    required = ['fc_uid', 'name', 'role', 'credit_type']
    missing = [c for c in required if c not in df.columns]
    passed = len(missing) == 0
    results['tests'].append({
        'name': 'TALENT Required Columns',
        'passed': passed,
        'score': 100 if passed else 50,
        'details': {'missing': missing}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Required Columns: {len(required) - len(missing)}/{len(required)}")
    results['passed' if passed else 'warnings'] += 1

    # Test 2: Credit types
    if 'credit_type' in df.columns:
        types = df['credit_type'].dropna().unique()
        passed = len(types) >= 2
        results['tests'].append({
            'name': 'Credit Type Diversity',
            'passed': passed,
            'score': min(100, len(types) * 25),
            'details': {'types': list(types)[:10]}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Credit Types: {len(types)} types")
        results['passed' if passed else 'warnings'] += 1

    # Test 3: Name completeness
    if 'name' in df.columns:
        non_empty = df['name'].notna() & (df['name'] != '')
        pct = non_empty.mean() * 100
        passed = pct >= 95
        results['tests'].append({
            'name': 'Name Completeness',
            'passed': passed,
            'score': pct,
            'details': {'percentage': round(pct, 2)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Name Completeness: {pct:.1f}%")
        results['passed' if passed else 'warnings'] += 1

    return results


def run_seasons_tests(df):
    """Run tests on SEASON_AGGREGATES table."""
    results = {'tests': [], 'passed': 0, 'failed': 0, 'warnings': 0}

    print("\n" + "=" * 60)
    print("SEASONS TABLE TESTS")
    print("=" * 60)

    # Test 1: Required columns
    required = ['show_imdb_id', 'season_number', 'fc_uid']
    missing = [c for c in required if c not in df.columns]
    passed = len(missing) == 0
    results['tests'].append({
        'name': 'SEASONS Required Columns',
        'passed': passed,
        'score': 100 if passed else 50,
        'details': {'missing': missing}
    })
    print(f"  [{'PASS' if passed else 'WARN'}] Required Columns: {len(required) - len(missing)}/{len(required)}")
    results['passed' if passed else 'warnings'] += 1

    # Test 2: Season number range
    if 'season_number' in df.columns:
        valid_seasons = df['season_number'].dropna()
        out_of_range = ((valid_seasons < 1) | (valid_seasons > 50)).sum()
        passed = out_of_range < len(valid_seasons) * 0.01
        results['tests'].append({
            'name': 'Season Number Range',
            'passed': passed,
            'score': 100 - (out_of_range / len(valid_seasons) * 100) if len(valid_seasons) > 0 else 0,
            'details': {'out_of_range': int(out_of_range)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] Season Number Range: {out_of_range} out of 1-50")
        results['passed' if passed else 'warnings'] += 1

    # Test 3: show_imdb_id format
    if 'show_imdb_id' in df.columns:
        sample = df['show_imdb_id'].dropna().head(1000)
        valid = sample.str.match(r'^tt\d{7,8}$', na=False).mean() * 100
        passed = valid >= 95
        results['tests'].append({
            'name': 'show_imdb_id Format',
            'passed': passed,
            'score': valid,
            'details': {'valid_pct': round(valid, 2)}
        })
        print(f"  [{'PASS' if passed else 'WARN'}] show_imdb_id Format: {valid:.1f}% valid")
        results['passed' if passed else 'warnings'] += 1

    return results


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Run all test suites
    all_results = {}

    # Run tests
    all_results['meta'] = run_meta_tests(df_meta)
    all_results['views'] = run_views_tests(df_views)
    all_results['ml'] = run_ml_tests(df_ml)
    all_results['join'] = run_join_integrity_tests()
    all_results['talent'] = run_talent_tests(df_talent)
    all_results['seasons'] = run_seasons_tests(df_seasons)

    # Calculate totals
    total_passed = sum(r['passed'] for r in all_results.values())
    total_failed = sum(r['failed'] for r in all_results.values())
    total_warnings = sum(r['warnings'] for r in all_results.values())
    total_tests = total_passed + total_failed + total_warnings

    # Calculate overall score
    all_test_scores = []
    for suite_results in all_results.values():
        for test in suite_results['tests']:
            all_test_scores.append(test['score'])
    overall_score = sum(all_test_scores) / len(all_test_scores) if all_test_scores else 0

    # Summary
    print("\n" + "=" * 80)
    print(f"FINAL SUMMARY - BFD V{CURRENT_VERSION} (SPLIT SCHEMA)")
    print("=" * 80)
    print(f"  Version: V{CURRENT_VERSION}")
    print(f"  Schema: Split (META + ML + VIEWS + TALENT + SEASONS)")
    print("-" * 40)
    print(f"  META Rows:    {len(df_meta):,}")
    print(f"  META Columns: {len(df_meta.columns):,}")
    print(f"  ML Columns:   {len(df_ml.columns):,}")
    print(f"  VIEWS Columns: {len(df_views.columns):,}")
    print(f"  TALENT Rows:  {len(df_talent):,}")
    print(f"  SEASONS Rows: {len(df_seasons):,}")
    print("-" * 40)
    print(f"  Tests Passed:   {total_passed}")
    print(f"  Tests Failed:   {total_failed}")
    print(f"  Tests Warnings: {total_warnings}")
    print(f"  OVERALL SCORE:  {overall_score:.1f}/100")
    print("=" * 80)

    # Determine compliance status
    if total_failed == 0 and overall_score >= 80:
        status = f"V{CURRENT_VERSION} COMPLIANT"
    elif total_failed <= 2 and overall_score >= 60:
        status = f"V{CURRENT_VERSION} PARTIAL"
    else:
        status = f"V{CURRENT_VERSION} NEEDS REVIEW"
    print(f"  STATUS: {status}")
    print("=" * 80)

    # Save report
    output_file = ENGINE_PATH / f"test_report_BFD_V{CURRENT_VERSION}_split.json"
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'version': CURRENT_VERSION,
        'schema_type': 'split',
        'database_files': {k: str(v) for k, v in DATABASE_FILES.items()},
        'row_counts': {
            'meta': len(df_meta),
            'ml': len(df_ml),
            'views': len(df_views),
            'talent': len(df_talent),
            'seasons': len(df_seasons),
        },
        'column_counts': {
            'meta': len(df_meta.columns),
            'ml': len(df_ml.columns),
            'views': len(df_views.columns),
            'talent': len(df_talent.columns),
            'seasons': len(df_seasons.columns),
        },
        'test_results': all_results,
        'summary': {
            'passed': total_passed,
            'failed': total_failed,
            'warnings': total_warnings,
            'overall_score': round(overall_score, 2),
            'status': status
        }
    }

    with open(output_file, 'w') as f:
        json.dump(report_data, f, indent=2, default=str)
    print(f"\nReport saved to: {output_file}")
