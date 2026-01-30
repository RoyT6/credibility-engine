"""
Run credibility tests for BFD_V27.02 (Windows version)
=====================================================================

Tests BFD database after studio column population including:
- Standard credibility checks
- V26/V27 column validation
- Studio column verification
- Schema compliance checks

Created: 2026-01-24
"""
import sys
import os
sys.path.insert(0, r"C:\Users\RoyT6\Downloads\Credibility\Engine")

from pathlib import Path
from datetime import datetime
import json

print("=" * 80)
print("CREDIBILITY TEST SUITE - BFD V27.02")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 80)

# Target BFD file
base_path = Path(r"C:\Users\RoyT6\Downloads")
bfd_path = base_path / "BFD_V27.02.parquet"

if not bfd_path.exists():
    print(f"ERROR: {bfd_path} not found!")
    sys.exit(1)

print(f"\nTesting: {bfd_path.name}")
print(f"File size: {bfd_path.stat().st_size / (1024*1024):.1f} MB")

# Import test suite
try:
    from common_sense_test import CommonSenseTestSuite, print_report_summary
    COMMON_SENSE_AVAILABLE = True
except ImportError as e:
    print(f"WARNING: Could not import CommonSenseTestSuite: {e}")
    COMMON_SENSE_AVAILABLE = False

# Try GPU first, fallback to pandas
try:
    import cudf
    import cupy as cp
    GPU_ENABLED = True
    print("GPU: Enabled (cudf)")
except ImportError:
    import pandas as pd
    GPU_ENABLED = False
    print("GPU: Disabled (using pandas)")

# Also need polars for some checks
try:
    import polars as pl
    POLARS_AVAILABLE = True
except ImportError:
    POLARS_AVAILABLE = False

import numpy as np

# =============================================================================
# V27.02 SPECIFIC TESTS (Studio Column Focus)
# =============================================================================

def run_v27_schema_tests(df):
    """Run V27.02 specific schema validation tests."""
    results = {
        'tests': [],
        'passed': 0,
        'failed': 0,
        'warnings': 0
    }

    print("\n" + "=" * 60)
    print("V27.02 SCHEMA COMPLIANCE TESTS")
    print("=" * 60)

    # Test 1: Check for required columns
    required_cols = ['fc_uid', 'title', 'title_type', 'views_computed']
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

    # Test 2: Studio columns exist
    studio_cols = ['studio', 'production_country', 'studio_headquarters', 'studio_hits', 'production_companies']
    found_studio = [c for c in studio_cols if c in df.columns]
    studio_score = (len(found_studio) / len(studio_cols)) * 100
    test2_passed = len(found_studio) == len(studio_cols)
    results['tests'].append({
        'name': 'Studio Columns Present',
        'passed': test2_passed,
        'score': studio_score,
        'details': {'found': found_studio, 'missing': [c for c in studio_cols if c not in df.columns]}
    })
    print(f"  [{'PASS' if test2_passed else 'WARN'}] Studio Columns: {len(found_studio)}/{len(studio_cols)} ({studio_score:.0f}%)")
    results['passed' if test2_passed else 'warnings'] += 1

    # Test 3: Studio column population rates
    print("\n  Studio Column Population:")
    if GPU_ENABLED:
        total_rows = len(df)
        for col in studio_cols:
            if col in df.columns:
                non_null = df[col].notna().sum()
                if hasattr(non_null, 'item'):
                    non_null = non_null.item()
                pct = (non_null / total_rows) * 100
                print(f"    {col}: {non_null:,} ({pct:.1f}%)")
    else:
        total_rows = len(df)
        for col in studio_cols:
            if col in df.columns:
                non_null = df[col].notna().sum()
                non_empty = (df[col].notna() & (df[col] != '')).sum()
                pct = (non_empty / total_rows) * 100
                print(f"    {col}: {non_empty:,} ({pct:.1f}%)")

    # Test 4: Check for V26 Nielsen weekly columns
    nielsen_cols = [
        'nielsen_minutes_millions', 'avg_view_duration_min', 'streaming_platform_primary',
        'period_start', 'period_end', 'views_weekly_total', 'views_weekly_us', 'views_weekly_cn',
        'views_weekly_in', 'views_weekly_gb', 'views_weekly_br', 'views_weekly_de'
    ]
    found_nielsen = [c for c in nielsen_cols if c in df.columns]
    nielsen_score = (len(found_nielsen) / len(nielsen_cols)) * 100
    test4_passed = nielsen_score >= 50
    results['tests'].append({
        'name': 'Nielsen Weekly Columns',
        'passed': test4_passed,
        'score': nielsen_score,
        'details': {'found': len(found_nielsen), 'expected': len(nielsen_cols)}
    })
    status = 'PASS' if test4_passed else 'WARN'
    print(f"\n  [{status}] Nielsen Weekly Columns: {len(found_nielsen)}/{len(nielsen_cols)} ({nielsen_score:.0f}%)")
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
    expected_max = 2500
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
        if GPU_ENABLED:
            unique_types = df['title_type'].unique().to_pandas().tolist()
        else:
            unique_types = df['title_type'].unique().tolist()
        valid_types = ['film', 'tv_show']
        invalid_types = [t for t in unique_types if t not in valid_types and t is not None and str(t) != 'nan']
        test8_passed = len(invalid_types) == 0
        results['tests'].append({
            'name': 'Title Type Validation',
            'passed': test8_passed,
            'score': 100 if test8_passed else 50,
            'details': {'unique_types': unique_types, 'invalid': invalid_types}
        })
        print(f"  [{'PASS' if test8_passed else 'WARN'}] Title Type Validation: {len(unique_types)} types")
        results['passed' if test8_passed else 'warnings'] += 1

    # Test 9: fc_uid format validation
    if 'fc_uid' in df.columns:
        if GPU_ENABLED:
            sample_uids = df['fc_uid'].head(100).to_pandas().tolist()
        else:
            sample_uids = df['fc_uid'].head(100).tolist()
        valid_pattern = 0
        for uid in sample_uids:
            if uid and (str(uid).startswith('tt') or '_s' in str(uid)):
                valid_pattern += 1
        uid_score = (valid_pattern / len(sample_uids)) * 100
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
        if GPU_ENABLED:
            aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])]
            aberration_count = len(aberrations)
        else:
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

    # Calculate overall
    total_tests = results['passed'] + results['failed'] + results['warnings']
    overall_score = (results['passed'] / total_tests * 100) if total_tests > 0 else 0

    return results, overall_score

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "-" * 60)
    print("LOADING DATABASE...")
    print("-" * 60)

    try:
        if GPU_ENABLED:
            df = cudf.read_parquet(str(bfd_path))
            print(f"Loaded with GPU: {len(df):,} rows x {len(df.columns)} columns")
        else:
            df = pd.read_parquet(str(bfd_path))
            print(f"Loaded with CPU: {len(df):,} rows x {len(df.columns)} columns")

        # Run V27.02 schema tests
        v27_results, v27_score = run_v27_schema_tests(df)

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
        print("FINAL SUMMARY - BFD V27.02")
        print("=" * 80)
        print(f"  Database: {bfd_path.name}")
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        print(f"  V27.02 Schema Tests: {v27_results['passed']} passed, {v27_results['failed']} failed, {v27_results['warnings']} warnings")
        print(f"  V27.02 Schema Score: {v27_score:.1f}/100")
        if COMMON_SENSE_AVAILABLE:
            print(f"  Common Sense Score: {common_sense_score:.1f}/100")
            combined_score = (v27_score + common_sense_score) / 2
        else:
            combined_score = v27_score
        print(f"  COMBINED SCORE: {combined_score:.1f}/100")
        print("=" * 80)

        # Determine compliance status
        if v27_results['failed'] == 0 and v27_score >= 80:
            status = "V27.02 COMPLIANT"
        elif v27_results['failed'] == 0 and v27_score >= 60:
            status = "V27.02 PARTIAL"
        else:
            status = "V27.02 NEEDS REVIEW"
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

        # Cleanup GPU memory
        if GPU_ENABLED:
            del df
            cp.get_default_memory_pool().free_all_blocks()

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
