"""
Run credibility tests for SCHEMA V26.00 compliance (Windows version)
=====================================================================

Tests BFD database against V26.00 schema requirements including:
- Standard credibility checks
- V26.00 Nielsen weekly column validation
- Country allocation verification
- Schema compliance checks

Created: 2026-01-22
"""
import sys
import os
sys.path.insert(0, r"C:\Users\RoyT6\Downloads\Credibility\Engine")

from pathlib import Path
from datetime import datetime
import json

print("=" * 80)
print("CREDIBILITY TEST SUITE - SCHEMA V26.00 COMPLIANCE")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 80)

# Find latest BFD file
base_path = Path(r"C:\Users\RoyT6\Downloads")
bfd_candidates = [
    base_path / "BFD_V26.00.parquet",
    base_path / "BFD_V24.02.parquet",
    base_path / "BFD_V24.00.parquet",
    base_path / "BFD_V23.81.parquet",
    base_path / "BFD_V23.01.parquet",
]

bfd_path = None
for candidate in bfd_candidates:
    if candidate.exists():
        bfd_path = candidate
        break

if bfd_path is None:
    print("ERROR: No BFD database found!")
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

import numpy as np

# =============================================================================
# V26.00 SPECIFIC TESTS
# =============================================================================

def run_v26_schema_tests(df):
    """Run V26.00 specific schema validation tests."""
    results = {
        'tests': [],
        'passed': 0,
        'failed': 0,
        'warnings': 0
    }

    print("\n" + "=" * 60)
    print("V26.00 SCHEMA COMPLIANCE TESTS")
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

    # Test 2: Check for V26 Nielsen weekly columns
    nielsen_cols = [
        'nielsen_minutes_millions', 'avg_view_duration_min', 'streaming_platform_primary',
        'period_start', 'period_end', 'views_weekly_total', 'views_weekly_us', 'views_weekly_cn',
        'views_weekly_in', 'views_weekly_gb', 'views_weekly_br', 'views_weekly_de',
        'views_weekly_jp', 'views_weekly_fr', 'views_weekly_ca', 'views_weekly_mx',
        'views_weekly_au', 'views_weekly_es', 'views_weekly_it', 'views_weekly_kr', 'views_weekly_row'
    ]
    found_nielsen = [c for c in nielsen_cols if c in df.columns]
    nielsen_score = (len(found_nielsen) / len(nielsen_cols)) * 100
    test2_passed = nielsen_score >= 70  # At least 70% of Nielsen columns present
    results['tests'].append({
        'name': 'V26 Nielsen Weekly Columns',
        'passed': test2_passed,
        'score': nielsen_score,
        'details': {'found': len(found_nielsen), 'expected': len(nielsen_cols), 'missing': [c for c in nielsen_cols if c not in df.columns]}
    })
    status = 'PASS' if test2_passed else ('WARN' if nielsen_score > 0 else 'FAIL')
    print(f"  [{status}] V26 Nielsen Weekly Columns: {len(found_nielsen)}/{len(nielsen_cols)} ({nielsen_score:.0f}%)")
    if test2_passed:
        results['passed'] += 1
    elif nielsen_score > 0:
        results['warnings'] += 1
    else:
        results['failed'] += 1

    # Test 3: 22-country allocation columns check
    countries_22 = ['us', 'cn', 'in', 'gb', 'br', 'de', 'jp', 'fr', 'ca', 'mx', 'au', 'es', 'it', 'kr', 'ru', 'tr', 'nl', 'se', 'ie', 'sg', 'hk', 'row']
    # Check for views_h1_2024_{country} pattern
    country_cols_found = 0
    for country in countries_22:
        pattern_cols = [c for c in df.columns if f'_{country}' in c and c.startswith('views_')]
        if len(pattern_cols) > 0:
            country_cols_found += 1
    country_score = (country_cols_found / len(countries_22)) * 100
    test3_passed = country_score >= 80
    results['tests'].append({
        'name': '22-Country Allocation',
        'passed': test3_passed,
        'score': country_score,
        'details': {'countries_with_views': country_cols_found, 'expected': len(countries_22)}
    })
    print(f"  [{'PASS' if test3_passed else 'WARN'}] 22-Country Allocation: {country_cols_found}/{len(countries_22)} countries ({country_score:.0f}%)")
    results['passed' if test3_passed else 'warnings'] += 1

    # Test 4: Column count check (V26 expects ~1733 columns)
    col_count = len(df.columns)
    expected_min = 1700
    expected_max = 1800
    test4_passed = expected_min <= col_count <= expected_max
    results['tests'].append({
        'name': 'Column Count (V26.00)',
        'passed': test4_passed,
        'score': 100 if test4_passed else (80 if col_count > 1500 else 50),
        'details': {'actual': col_count, 'expected_range': f'{expected_min}-{expected_max}'}
    })
    print(f"  [{'PASS' if test4_passed else 'WARN'}] Column Count: {col_count} (expected {expected_min}-{expected_max})")
    results['passed' if test4_passed else 'warnings'] += 1

    # Test 5: Abstract signal columns
    abs_cols = [c for c in df.columns if c.startswith('abs_')]
    test5_passed = len(abs_cols) >= 20
    results['tests'].append({
        'name': 'Abstract Signal Columns',
        'passed': test5_passed,
        'score': min(100, len(abs_cols) * 5),
        'details': {'count': len(abs_cols)}
    })
    print(f"  [{'PASS' if test5_passed else 'WARN'}] Abstract Signals: {len(abs_cols)} columns")
    results['passed' if test5_passed else 'warnings'] += 1

    # Test 6: title_type validation (only film and tv_show)
    if 'title_type' in df.columns:
        if GPU_ENABLED:
            unique_types = df['title_type'].unique().to_pandas().tolist()
        else:
            unique_types = df['title_type'].unique().tolist()
        valid_types = ['film', 'tv_show']
        invalid_types = [t for t in unique_types if t not in valid_types and t is not None and str(t) != 'nan']
        test6_passed = len(invalid_types) == 0
        results['tests'].append({
            'name': 'Title Type Validation',
            'passed': test6_passed,
            'score': 100 if test6_passed else 50,
            'details': {'unique_types': unique_types, 'invalid': invalid_types}
        })
        print(f"  [{'PASS' if test6_passed else 'WARN'}] Title Type Validation: {len(unique_types)} types ({', '.join(str(t) for t in unique_types[:5])})")
        results['passed' if test6_passed else 'warnings'] += 1
    else:
        print("  [SKIP] Title Type Validation: Column not found")

    # Test 7: fc_uid format validation (sample)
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
        test7_passed = uid_score >= 90
        results['tests'].append({
            'name': 'fc_uid Format',
            'passed': test7_passed,
            'score': uid_score,
            'details': {'valid_sample': valid_pattern, 'sample_size': len(sample_uids)}
        })
        print(f"  [{'PASS' if test7_passed else 'WARN'}] fc_uid Format: {valid_pattern}/{len(sample_uids)} valid ({uid_score:.0f}%)")
        results['passed' if test7_passed else 'warnings'] += 1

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

        # Run V26 schema tests
        v26_results, v26_score = run_v26_schema_tests(df)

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
        print("FINAL SUMMARY - SCHEMA V26.00 COMPLIANCE")
        print("=" * 80)
        print(f"  Database: {bfd_path.name}")
        print(f"  Rows: {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        print(f"  V26 Schema Tests: {v26_results['passed']} passed, {v26_results['failed']} failed, {v26_results['warnings']} warnings")
        print(f"  V26 Schema Score: {v26_score:.1f}/100")
        if COMMON_SENSE_AVAILABLE:
            print(f"  Common Sense Score: {common_sense_score:.1f}/100")
            combined_score = (v26_score + common_sense_score) / 2
        else:
            combined_score = v26_score
        print(f"  COMBINED SCORE: {combined_score:.1f}/100")
        print("=" * 80)

        # Determine V26 compliance status
        if v26_results['failed'] == 0 and v26_score >= 80:
            status = "V26.00 COMPLIANT"
        elif v26_results['failed'] == 0 and v26_score >= 60:
            status = "V26.00 PARTIAL (upgradeable)"
        else:
            status = "V26.00 NOT COMPLIANT - UPGRADE NEEDED"
        print(f"  STATUS: {status}")
        print("=" * 80)

        # Save report
        output_file = Path(r"C:\Users\RoyT6\Downloads\Credibility\Engine") / f"test_report_{bfd_path.stem}_V26.json"
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'database_file': bfd_path.name,
            'database_rows': len(df),
            'database_columns': len(df.columns),
            'v26_schema_results': v26_results,
            'v26_schema_score': v26_score,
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
