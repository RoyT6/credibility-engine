"""
Run credibility tests for BFD_V27.54 (Windows version)
=====================================================================

Tests BFD database after FlixPatrol views merge including:
- Standard credibility checks
- V27 column validation
- FlixPatrol merge verification
- Schema compliance checks

Created: 2026-01-25
"""
import sys
import os
sys.path.insert(0, r"C:\Users\RoyT6\Downloads\Credibility\Engine")

from pathlib import Path
from datetime import datetime
import json

print("=" * 80)
print("CREDIBILITY TEST SUITE - BFD V27.54")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 80)

# Target BFD file
base_path = Path(r"C:\Users\RoyT6\Downloads")
bfd_path = base_path / "BFD_V27.54.parquet"

if not bfd_path.exists():
    print(f"ERROR: {bfd_path} not found!")
    sys.exit(1)

print(f"\nTesting: {bfd_path.name}")
print(f"File size: {bfd_path.stat().st_size / (1024**3):.2f} GB")

# Import test suite
try:
    from common_sense_test import CommonSenseTestSuite, print_report_summary
    COMMON_SENSE_AVAILABLE = True
except ImportError as e:
    print(f"WARNING: Could not import CommonSenseTestSuite: {e}")
    COMMON_SENSE_AVAILABLE = False

# Use pandas (Windows)
import pandas as pd
import numpy as np

print("Using: pandas (CPU)")

# =============================================================================
# V27.54 SPECIFIC TESTS (FlixPatrol Merge Focus)
# =============================================================================

def run_v27_schema_tests(df):
    """Run V27.54 specific schema validation tests."""
    results = {
        'tests': [],
        'passed': 0,
        'failed': 0,
        'warnings': 0
    }

    print("\n" + "=" * 60)
    print("V27.54 SCHEMA COMPLIANCE TESTS")
    print("=" * 60)

    # Test 1: Check for required columns
    required_cols = ['fc_uid', 'title', 'title_type', 'views_computed', 'imdb_id']
    missing_required = [c for c in required_cols if c not in df.columns]
    test1_passed = len(missing_required) == 0
    results['tests'].append({
        'name': 'Required Columns',
        'passed': test1_passed,
        'score': 100 if test1_passed else 0,
        'details': {'missing': missing_required}
    })
    print(f"  [{'PASS' if test1_passed else 'FAIL'}] Required Columns: {len(required_cols) - len(missing_required)}/{len(required_cols)}")
    results['passed' if test1_passed else 'failed'] += 1

    # Test 2: FlixPatrol columns exist
    fp_cols = ['flixpatrol_id', 'flixpatrol_points', 'flixpatrol_rank']
    found_fp = [c for c in fp_cols if c in df.columns]
    fp_score = (len(found_fp) / len(fp_cols)) * 100
    test2_passed = len(found_fp) >= 1
    results['tests'].append({
        'name': 'FlixPatrol Columns Present',
        'passed': test2_passed,
        'score': fp_score,
        'details': {'found': found_fp, 'missing': [c for c in fp_cols if c not in df.columns]}
    })
    print(f"  [{'PASS' if test2_passed else 'WARN'}] FlixPatrol Columns: {len(found_fp)}/{len(fp_cols)} ({fp_score:.0f}%)")
    results['passed' if test2_passed else 'warnings'] += 1

    # Test 3: Temporal views columns (h1/h2 pattern)
    temporal_cols = [c for c in df.columns if c.startswith('views_h') and '_20' in c]
    test3_passed = len(temporal_cols) >= 100
    results['tests'].append({
        'name': 'Temporal Views Columns',
        'passed': test3_passed,
        'score': min(100, len(temporal_cols)),
        'details': {'count': len(temporal_cols)}
    })
    print(f"  [{'PASS' if test3_passed else 'WARN'}] Temporal Views Columns: {len(temporal_cols)}")
    results['passed' if test3_passed else 'warnings'] += 1

    # Test 4: Check temporal columns have data
    sample_temporal = [c for c in temporal_cols if '2024' in c or '2025' in c][:5]
    temporal_with_data = 0
    for col in sample_temporal:
        if (df[col] > 0).sum() > 0:
            temporal_with_data += 1
    test4_passed = temporal_with_data >= 3
    results['tests'].append({
        'name': 'Temporal Columns Have Data',
        'passed': test4_passed,
        'score': (temporal_with_data / len(sample_temporal)) * 100 if sample_temporal else 0,
        'details': {'sample_checked': len(sample_temporal), 'with_data': temporal_with_data}
    })
    print(f"  [{'PASS' if test4_passed else 'WARN'}] Temporal Columns With Data: {temporal_with_data}/{len(sample_temporal)}")
    results['passed' if test4_passed else 'warnings'] += 1

    # Test 5: 22-country allocation columns check
    countries_22 = ['us', 'cn', 'in', 'gb', 'br', 'de', 'jp', 'fr', 'ca', 'mx', 'au', 'es', 'it', 'kr', 'ru', 'tr', 'nl', 'se', 'ie', 'sg', 'hk', 'row']
    country_cols_found = 0
    for country in countries_22:
        pattern_cols = [c for c in df.columns if f'_{country}' in c and c.startswith('views_')]
        if len(pattern_cols) > 0:
            country_cols_found += 1
    country_score = (country_cols_found / len(countries_22)) * 100
    test5_passed = country_score >= 80
    results['tests'].append({
        'name': '22-Country Allocation',
        'passed': test5_passed,
        'score': country_score,
        'details': {'countries_with_views': country_cols_found, 'expected': len(countries_22)}
    })
    print(f"  [{'PASS' if test5_passed else 'WARN'}] 22-Country Allocation: {country_cols_found}/{len(countries_22)} countries ({country_score:.0f}%)")
    results['passed' if test5_passed else 'warnings'] += 1

    # Test 6: Column count check
    col_count = len(df.columns)
    expected_min = 2200
    test6_passed = col_count >= expected_min
    results['tests'].append({
        'name': 'Column Count',
        'passed': test6_passed,
        'score': 100 if test6_passed else (80 if col_count > 2000 else 50),
        'details': {'actual': col_count, 'expected_min': expected_min}
    })
    print(f"  [{'PASS' if test6_passed else 'WARN'}] Column Count: {col_count} (expected >= {expected_min})")
    results['passed' if test6_passed else 'warnings'] += 1

    # Test 7: Abstract signal columns
    abs_cols = [c for c in df.columns if c.startswith('abs_')]
    test7_passed = len(abs_cols) >= 20
    results['tests'].append({
        'name': 'Abstract Signal Columns',
        'passed': test7_passed,
        'score': min(100, len(abs_cols) * 5),
        'details': {'count': len(abs_cols)}
    })
    print(f"  [{'PASS' if test7_passed else 'WARN'}] Abstract Signals: {len(abs_cols)} columns")
    results['passed' if test7_passed else 'warnings'] += 1

    # Test 8: title_type validation
    if 'title_type' in df.columns:
        unique_types = df['title_type'].dropna().unique().tolist()
        valid_types = ['film', 'tv_show', 'movie']
        invalid_types = [t for t in unique_types if t not in valid_types and t is not None and str(t) != 'nan']
        test8_passed = len(invalid_types) == 0
        results['tests'].append({
            'name': 'Title Type Validation',
            'passed': test8_passed,
            'score': 100 if test8_passed else 50,
            'details': {'unique_types': unique_types[:10], 'invalid': invalid_types}
        })
        print(f"  [{'PASS' if test8_passed else 'WARN'}] Title Type Validation: {len(unique_types)} types")
        results['passed' if test8_passed else 'warnings'] += 1

    # Test 9: fc_uid format validation
    if 'fc_uid' in df.columns:
        sample_uids = df['fc_uid'].dropna().head(100).tolist()
        valid_pattern = 0
        for uid in sample_uids:
            if uid and (str(uid).startswith('tt') or '_s' in str(uid)):
                valid_pattern += 1
        uid_score = (valid_pattern / len(sample_uids)) * 100 if sample_uids else 0
        test9_passed = uid_score >= 90
        results['tests'].append({
            'name': 'fc_uid Format',
            'passed': test9_passed,
            'score': uid_score,
            'details': {'valid_sample': valid_pattern, 'sample_size': len(sample_uids)}
        })
        print(f"  [{'PASS' if test9_passed else 'WARN'}] fc_uid Format: {valid_pattern}/{len(sample_uids)} valid ({uid_score:.0f}%)")
        results['passed' if test9_passed else 'warnings'] += 1

    # Test 10: Date aberration check (end_year >= start_year)
    if 'start_year' in df.columns and 'end_year' in df.columns:
        aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])]
        aberration_count = len(aberrations)
        test10_passed = aberration_count == 0
        results['tests'].append({
            'name': 'Date Aberration Check',
            'passed': test10_passed,
            'score': 100 if test10_passed else max(0, 100 - aberration_count // 10),
            'details': {'aberrations': aberration_count}
        })
        print(f"  [{'PASS' if test10_passed else 'FAIL'}] Date Aberrations: {aberration_count}")
        results['passed' if test10_passed else 'failed'] += 1

    # Test 11: Row count check
    row_count = len(df)
    expected_min_rows = 750000
    test11_passed = row_count >= expected_min_rows
    results['tests'].append({
        'name': 'Row Count',
        'passed': test11_passed,
        'score': 100 if test11_passed else 50,
        'details': {'actual': row_count, 'expected_min': expected_min_rows}
    })
    print(f"  [{'PASS' if test11_passed else 'FAIL'}] Row Count: {row_count:,} (expected >= {expected_min_rows:,})")
    results['passed' if test11_passed else 'failed'] += 1

    # Test 12: views_computed has data
    if 'views_computed' in df.columns:
        views_non_null = (df['views_computed'] > 0).sum()
        views_pct = (views_non_null / len(df)) * 100
        test12_passed = views_pct >= 50
        results['tests'].append({
            'name': 'views_computed Population',
            'passed': test12_passed,
            'score': min(100, views_pct),
            'details': {'non_null': int(views_non_null), 'percentage': round(views_pct, 2)}
        })
        print(f"  [{'PASS' if test12_passed else 'WARN'}] views_computed: {views_non_null:,} ({views_pct:.1f}%)")
        results['passed' if test12_passed else 'warnings'] += 1

    # Calculate overall
    total_tests = results['passed'] + results['failed'] + results['warnings']
    overall_score = (results['passed'] / total_tests * 100) if total_tests > 0 else 0

    return results, overall_score


def run_flixpatrol_merge_verification(df):
    """Verify FlixPatrol merge was successful."""
    print("\n" + "=" * 60)
    print("FLIXPATROL MERGE VERIFICATION")
    print("=" * 60)

    # Check H2 2024/2025 columns have FlixPatrol data
    sample_cols = [
        ('views_h2_2024_us', 'H2 2024 US'),
        ('views_h1_2025_us', 'H1 2025 US'),
        ('views_h2_2025_us', 'H2 2025 US'),
    ]

    for col, label in sample_cols:
        if col in df.columns:
            non_zero = (df[col] > 0).sum()
            print(f"  {label}: {non_zero:,} rows with data")

    # Check specific merged titles
    print("\n  Sample Merged Titles:")
    sample_titles = ['Squid Game', 'Stranger Things', 'Bridgerton']
    for title in sample_titles:
        rows = df[df['title'] == title]
        if len(rows) > 0:
            views = rows['views_computed'].sum()
            print(f"    {title}: {len(rows)} rows, {views:,.0f} total views_computed")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "-" * 60)
    print("LOADING DATABASE...")
    print("-" * 60)

    try:
        df = pd.read_parquet(str(bfd_path))
        print(f"Loaded: {len(df):,} rows x {len(df.columns)} columns")

        # Run V27.54 schema tests
        v27_results, v27_score = run_v27_schema_tests(df)

        # Run FlixPatrol merge verification
        run_flixpatrol_merge_verification(df)

        # Run common sense tests if available
        if COMMON_SENSE_AVAILABLE:
            print("\n" + "=" * 60)
            print("COMMON SENSE CREDIBILITY TESTS")
            print("=" * 60)
            suite = CommonSenseTestSuite()
            report = suite.run_all_tests(bfd_path)
            print_report_summary(report)
            common_sense_score = report.overall_score
        else:
            common_sense_score = 0
            report = None

        # Combined report
        print("\n" + "=" * 80)
        print("FINAL SUMMARY - BFD V27.54")
        print("=" * 80)
        print(f"  Database: {bfd_path.name}")
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        print(f"  V27.54 Schema Tests: {v27_results['passed']} passed, {v27_results['failed']} failed, {v27_results['warnings']} warnings")
        print(f"  V27.54 Schema Score: {v27_score:.1f}/100")
        if COMMON_SENSE_AVAILABLE:
            print(f"  Common Sense Score: {common_sense_score:.1f}/100")
            combined_score = (v27_score + common_sense_score) / 2
        else:
            combined_score = v27_score
        print(f"  COMBINED SCORE: {combined_score:.1f}/100")
        print("=" * 80)

        # Determine compliance status
        if v27_results['failed'] == 0 and v27_score >= 80:
            status = "V27.54 COMPLIANT"
        elif v27_results['failed'] == 0 and v27_score >= 60:
            status = "V27.54 PARTIAL"
        else:
            status = "V27.54 NEEDS REVIEW"
        print(f"  STATUS: {status}")
        print("=" * 80)

        # Save report
        output_file = Path(r"C:\Users\RoyT6\Downloads\Credibility\Engine") / f"test_report_{bfd_path.stem}.json"
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'database_file': bfd_path.name,
            'database_rows': len(df),
            'database_columns': len(df.columns),
            'v27_schema_results': v27_results,
            'v27_schema_score': v27_score,
            'common_sense_score': common_sense_score if COMMON_SENSE_AVAILABLE else None,
            'combined_score': combined_score,
            'compliance_status': status
        }

        with open(output_file, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        print(f"\nReport saved to: {output_file}")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
