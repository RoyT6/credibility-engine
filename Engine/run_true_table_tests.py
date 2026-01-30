"""
Comprehensive Credibility Tests for TRUE_TABLE_FULL_V23.50.parquet

This test suite is specifically designed for TRUE_TABLE format which contains:
- fc_uid: Content identifier
- country: Country code
- platform: Streaming platform
- views: View counts
- content_group: Content grouping

These tests are appropriate for a view aggregation table rather than
content metadata tables (which would have title, imdb_id, genres, etc.)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

def run_true_table_credibility_tests(parquet_path: Path):
    """Run comprehensive credibility tests for TRUE_TABLE format."""

    print('=' * 70)
    print('TRUE_TABLE_FULL_V23.50 - COMPREHENSIVE CREDIBILITY TESTS')
    print(f'Timestamp: {datetime.now().isoformat()}')
    print('=' * 70)

    df = pd.read_parquet(parquet_path)

    results = []
    total_score = 0
    total_weight = 0

    # ========================================================================
    # TEST 1: Data Completeness (15% weight)
    # ========================================================================
    print('\n[1/10] Test: Data Completeness...')
    completeness = {}
    for col in df.columns:
        non_null = df[col].notna().sum()
        completeness[col] = non_null / len(df)

    avg_completeness = sum(completeness.values()) / len(completeness)
    test1_passed = avg_completeness >= 0.99
    test1_score = avg_completeness * 100

    results.append({
        'test_name': 'Data Completeness',
        'passed': test1_passed,
        'score': round(test1_score, 2),
        'details': {
            'column_completeness': {k: round(v, 4) for k, v in completeness.items()},
            'average_completeness': round(avg_completeness, 4)
        }
    })
    total_score += test1_score * 0.15
    total_weight += 0.15
    status = "PASS" if test1_passed else "FAIL"
    print(f'       Score: {test1_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 2: Views Distribution Sanity (15% weight)
    # ========================================================================
    print('\n[2/10] Test: Views Distribution Sanity...')
    views = df['views']

    # Check for negative views
    negative_views = (views < 0).sum()
    # Check mean/median relationship (healthy data has mean > median for view counts - long tail)
    mean_views = views.mean()
    median_views = views.median()
    std_views = views.std()

    # Views should not have negative values
    # Distribution should be right-skewed (mean > median)
    no_negative = negative_views == 0
    right_skewed = mean_views > median_views

    test2_passed = no_negative and right_skewed
    test2_score = 100 if test2_passed else (50 if no_negative else 0)

    results.append({
        'test_name': 'Views Distribution Sanity',
        'passed': test2_passed,
        'score': round(test2_score, 2),
        'details': {
            'negative_views': int(negative_views),
            'mean_views': round(float(mean_views), 2),
            'median_views': round(float(median_views), 2),
            'std_views': round(float(std_views), 2),
            'min_views': round(float(views.min()), 2),
            'max_views': round(float(views.max()), 2),
            'right_skewed': bool(right_skewed)
        }
    })
    total_score += test2_score * 0.15
    total_weight += 0.15
    status = "PASS" if test2_passed else "FAIL"
    print(f'       Score: {test2_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 3: Country Coverage (10% weight)
    # ========================================================================
    print('\n[3/10] Test: Country Coverage...')
    countries = df['country'].unique()
    country_count = len(countries)

    # A good TRUE_TABLE should have multi-country coverage
    test3_passed = country_count >= 10
    test3_score = min(100, country_count * 5)  # 5 points per country up to 100

    results.append({
        'test_name': 'Country Coverage',
        'passed': test3_passed,
        'score': round(test3_score, 2),
        'details': {
            'unique_countries': int(country_count),
            'country_list': sorted(list(countries)[:50])  # First 50 for display
        }
    })
    total_score += test3_score * 0.10
    total_weight += 0.10
    status = "PASS" if test3_passed else "FAIL"
    print(f'       Score: {test3_score:.2f}/100 - {status} ({country_count} countries)')

    # ========================================================================
    # TEST 4: Platform Coverage (10% weight)
    # ========================================================================
    print('\n[4/10] Test: Platform Coverage...')
    platforms = df['platform'].unique()
    platform_count = len(platforms)

    # Good TRUE_TABLE should cover major streaming platforms
    expected_platforms = {'netflix', 'amazon', 'apple', 'disney', 'hbo', 'paramount', 'hulu'}
    found_platforms = set([str(p).lower() for p in platforms if p])
    coverage = len(expected_platforms.intersection(found_platforms)) / len(expected_platforms)

    test4_passed = coverage >= 0.5  # At least 50% of major platforms
    test4_score = max(coverage * 100, min(100, platform_count * 10))

    results.append({
        'test_name': 'Platform Coverage',
        'passed': test4_passed,
        'score': round(test4_score, 2),
        'details': {
            'unique_platforms': int(platform_count),
            'platform_list': sorted([str(p) for p in platforms]),
            'major_platform_coverage': round(coverage, 4),
            'expected_platforms': list(expected_platforms)
        }
    })
    total_score += test4_score * 0.10
    total_weight += 0.10
    status = "PASS" if test4_passed else "FAIL"
    print(f'       Score: {test4_score:.2f}/100 - {status} ({platform_count} platforms)')

    # ========================================================================
    # TEST 5: Content Group Validity (10% weight)
    # ========================================================================
    print('\n[5/10] Test: Content Group Validity...')
    content_groups = df['content_group'].unique()
    cg_count = len(content_groups)
    cg_values = sorted(content_groups.tolist())

    # Content groups should be positive integers
    valid_cg = all(cg >= 1 for cg in content_groups)
    test5_passed = valid_cg and cg_count <= 10  # Reasonable number of content groups

    test5_score = 100 if test5_passed else 50

    results.append({
        'test_name': 'Content Group Validity',
        'passed': test5_passed,
        'score': round(test5_score, 2),
        'details': {
            'unique_content_groups': int(cg_count),
            'content_group_values': cg_values,
            'all_positive': bool(valid_cg)
        }
    })
    total_score += test5_score * 0.10
    total_weight += 0.10
    status = "PASS" if test5_passed else "FAIL"
    print(f'       Score: {test5_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 6: FC_UID Format Check (10% weight)
    # ========================================================================
    print('\n[6/10] Test: FC_UID Format Check...')
    # Check for None/null values in fc_uid
    null_count = (df['fc_uid'] == 'None').sum() + df['fc_uid'].isna().sum()
    null_rate = null_count / len(df)

    test6_passed = null_rate < 0.5  # Less than 50% null is acceptable for aggregated data
    test6_score = max(0, (1 - null_rate) * 100)

    results.append({
        'test_name': 'FC_UID Format Check',
        'passed': test6_passed,
        'score': round(test6_score, 2),
        'details': {
            'null_rate': round(float(null_rate), 4),
            'total_records': len(df),
            'records_with_null_fcuid': int(null_count)
        }
    })
    total_score += test6_score * 0.10
    total_weight += 0.10
    status = "PASS" if test6_passed else "FAIL"
    print(f'       Score: {test6_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 7: Zero Views Check (5% weight)
    # ========================================================================
    print('\n[7/10] Test: Zero Views Check...')
    zero_views = (views == 0).sum()
    zero_rate = zero_views / len(df)

    # Some zero views is acceptable but not too many
    test7_passed = zero_rate < 0.1  # Less than 10% zero views
    test7_score = max(0, (1 - zero_rate * 5) * 100)  # Penalize heavily for many zeros

    results.append({
        'test_name': 'Zero Views Check',
        'passed': test7_passed,
        'score': round(test7_score, 2),
        'details': {
            'zero_view_count': int(zero_views),
            'zero_rate': round(float(zero_rate), 6)
        }
    })
    total_score += test7_score * 0.05
    total_weight += 0.05
    status = "PASS" if test7_passed else "FAIL"
    print(f'       Score: {test7_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 8: Statistical Outlier Detection (10% weight)
    # ========================================================================
    print('\n[8/10] Test: Statistical Outlier Detection...')
    # Use IQR method for outliers
    Q1 = views.quantile(0.25)
    Q3 = views.quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 3 * IQR  # 3x IQR is extreme outlier threshold

    extreme_outliers = (views > upper_bound).sum()
    outlier_rate = extreme_outliers / len(df)

    test8_passed = outlier_rate < 0.05  # Less than 5% extreme outliers
    test8_score = max(0, (1 - outlier_rate * 10) * 100)

    results.append({
        'test_name': 'Statistical Outlier Detection',
        'passed': test8_passed,
        'score': round(test8_score, 2),
        'details': {
            'Q1': round(float(Q1), 2),
            'Q3': round(float(Q3), 2),
            'IQR': round(float(IQR), 2),
            'upper_bound_3x_iqr': round(float(upper_bound), 2),
            'extreme_outlier_count': int(extreme_outliers),
            'extreme_outlier_rate': round(float(outlier_rate), 6)
        }
    })
    total_score += test8_score * 0.10
    total_weight += 0.10
    status = "PASS" if test8_passed else "FAIL"
    print(f'       Score: {test8_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 9: Duplicate Check (10% weight)
    # ========================================================================
    print('\n[9/10] Test: Duplicate Check...')
    # Check for exact duplicates on key columns
    dup_count = df.duplicated(subset=['fc_uid', 'country', 'platform']).sum()
    dup_rate = dup_count / len(df)

    test9_passed = dup_rate < 0.01  # Less than 1% duplicates
    test9_score = max(0, (1 - dup_rate * 100) * 100)

    results.append({
        'test_name': 'Duplicate Check',
        'passed': test9_passed,
        'score': round(test9_score, 2),
        'details': {
            'duplicate_count': int(dup_count),
            'duplicate_rate': round(float(dup_rate), 6)
        }
    })
    total_score += test9_score * 0.10
    total_weight += 0.10
    status = "PASS" if test9_passed else "FAIL"
    print(f'       Score: {test9_score:.2f}/100 - {status}')

    # ========================================================================
    # TEST 10: Data Type Consistency (5% weight)
    # ========================================================================
    print('\n[10/10] Test: Data Type Consistency...')
    type_issues = []

    # views should be numeric
    if not pd.api.types.is_numeric_dtype(df['views']):
        type_issues.append('views is not numeric')

    # content_group should be integer
    if not pd.api.types.is_integer_dtype(df['content_group']):
        type_issues.append('content_group is not integer')

    test10_passed = len(type_issues) == 0
    test10_score = 100 if test10_passed else max(0, 100 - len(type_issues) * 50)

    results.append({
        'test_name': 'Data Type Consistency',
        'passed': test10_passed,
        'score': round(test10_score, 2),
        'details': {
            'column_types': {col: str(df[col].dtype) for col in df.columns},
            'issues': type_issues
        }
    })
    total_score += test10_score * 0.05
    total_weight += 0.05
    status = "PASS" if test10_passed else "FAIL"
    print(f'       Score: {test10_score:.2f}/100 - {status}')

    # ========================================================================
    # FINAL REPORT
    # ========================================================================
    overall_score = total_score / total_weight if total_weight > 0 else 0
    tests_passed = sum(1 for r in results if r['passed'])
    tests_failed = len(results) - tests_passed

    # Determine summary
    if overall_score >= 90:
        summary = 'EXCELLENT: TRUE_TABLE passes all credibility tests with flying colors.'
    elif overall_score >= 75:
        summary = 'GOOD: TRUE_TABLE is generally reliable with minor issues.'
    elif overall_score >= 60:
        summary = 'FAIR: TRUE_TABLE has some noticeable issues to address.'
    else:
        summary = 'POOR: TRUE_TABLE has significant credibility issues.'

    report = {
        'timestamp': datetime.now().isoformat(),
        'database_file': str(parquet_path),
        'database_version': '23.50',
        'table_type': 'TRUE_TABLE_FULL',
        'total_records': len(df),
        'total_columns': len(df.columns),
        'tests_run': len(results),
        'tests_passed': tests_passed,
        'tests_failed': tests_failed,
        'overall_score': round(overall_score, 2),
        'summary': summary,
        'test_results': results
    }

    return report, df


def convert_to_serializable(obj):
    """Convert numpy/pandas types to JSON-serializable types."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(i) for i in obj]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


if __name__ == '__main__':
    parquet_path = Path(r'C:\Users\RoyT6\Downloads\Components\output\TRUE_TABLE_FULL_V23.50.parquet')

    report, df = run_true_table_credibility_tests(parquet_path)

    # Save report
    output_path = Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine\test_report_TRUE_TABLE_FULL_V23.50_comprehensive.json')
    serializable_report = convert_to_serializable(report)
    with open(output_path, 'w') as f:
        json.dump(serializable_report, f, indent=2)

    print('\n' + '=' * 70)
    print('COMPREHENSIVE CREDIBILITY TEST REPORT SUMMARY')
    print('=' * 70)
    print(f'Database: TRUE_TABLE_FULL_V23.50.parquet')
    print(f'Table Type: TRUE_TABLE_FULL (View Aggregation)')
    print(f'Total Records: {len(df):,}')
    print(f'Total Columns: {len(df.columns)}')
    print(f'Timestamp: {report["timestamp"]}')
    print()
    print(f'OVERALL SCORE: {report["overall_score"]:.2f}/100')
    print(f'Tests Passed: {report["tests_passed"]}/{report["tests_run"]}')
    print()
    print(f'Summary: {report["summary"]}')
    print()
    print('TEST RESULTS:')
    print('-' * 70)
    for r in report['test_results']:
        status = 'PASS' if r['passed'] else 'FAIL'
        print(f'  [{status}] {r["test_name"]}: {r["score"]}/100')
    print('=' * 70)
    print(f'\nReport saved to: {output_path}')
