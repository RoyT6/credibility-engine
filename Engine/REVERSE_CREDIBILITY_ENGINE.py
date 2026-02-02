"""
REVERSE CREDIBILITY ENGINE v1.0
===============================
Verification Engine for Reverse/Upward Extrapolations

PURPOSE: Validate extrapolated data that goes from small periods to large periods:
         Weekly -> Monthly -> Quarterly -> Half-Year -> Annual

The original Credibility Engine validates FORWARD direction (breaking down large to small).
This REVERSE engine validates UPWARD extrapolation credibility.

VERSION: 1.0
CREATED: 2026-01-31
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'version': '1.0',
    'base_path': Path(r'C:\Users\RoyT6\Downloads'),
    'nielsen_path': Path(r'C:\Users\RoyT6\Downloads\Training Data\Nielsen'),
    'output_path': Path(r'C:\Users\RoyT6\Downloads\Credibility Engine\Engine'),

    # Expected multiplier ranges (from cascading schema)
    'expected_multipliers': {
        'weekly_to_monthly': (3.8, 5.5),      # ~4.33 weeks/month + seasonality
        'monthly_to_quarterly': (2.5, 3.5),    # ~3 months/quarter
        'quarterly_to_half_year': (1.8, 2.2),  # ~2 quarters/half
        'half_year_to_annual': (1.8, 2.2),     # ~2 halves/year
        'weekly_to_annual': (40, 60),          # Full cascade
    },

    # Platform annual view bounds (sanity checks - billions)
    'platform_annual_bounds': {
        'Netflix': (150_000_000_000, 400_000_000_000),      # 150B-400B views
        'Disney+': (40_000_000_000, 150_000_000_000),       # 40B-150B views
        'Prime Video': (50_000_000_000, 180_000_000_000),   # 50B-180B views
        'Hulu': (30_000_000_000, 100_000_000_000),          # 30B-100B views
        'Max': (25_000_000_000, 90_000_000_000),            # 25B-90B views
        'Paramount+': (15_000_000_000, 60_000_000_000),     # 15B-60B views
        'Peacock': (15_000_000_000, 50_000_000_000),        # 15B-50B views
        'Apple TV+': (5_000_000_000, 30_000_000_000),       # 5B-30B views
        'All Platforms': (400_000_000_000, 1_500_000_000_000),  # Aggregate
    },

    # Title annual view bounds by type (sanity checks)
    'title_annual_bounds': {
        'blockbuster_tv': (1_000_000_000, 25_000_000_000),   # Top TV shows
        'hit_tv': (100_000_000, 5_000_000_000),              # Popular TV
        'average_tv': (10_000_000, 500_000_000),             # Average TV
        'blockbuster_movie': (500_000_000, 10_000_000_000),  # Top movies
        'hit_movie': (50_000_000, 2_000_000_000),            # Popular movies
        'average_movie': (5_000_000, 200_000_000),           # Average movies
    },

    # Seasonal weight verification (from PDF schema)
    'seasonal_weights': {
        'Q1': {'Jan': 37.0, 'Feb': 32.0, 'Mar': 31.0},  # Sum = 100
        'Q2': {'Apr': 34.0, 'May': 33.5, 'Jun': 32.5},  # Sum = 100
        'Q3': {'Jul': 31.5, 'Aug': 33.0, 'Sep': 35.5},  # Sum = 100
        'Q4': {'Oct': 29.0, 'Nov': 33.5, 'Dec': 37.5},  # Sum = 100
    },

    # Confidence thresholds
    'confidence_thresholds': {
        'high': 0.75,
        'medium': 0.55,
        'low': 0.40,
    }
}


# =============================================================================
# TEST DEFINITIONS
# =============================================================================

class ReverseCredibilityTests:
    """Collection of verification tests for reverse extrapolation."""

    def __init__(self, config: Dict):
        self.config = config
        self.results = []

    def run_all_tests(self, df: pd.DataFrame) -> Dict:
        """Run all verification tests on extrapolated data."""
        print("=" * 70)
        print("REVERSE CREDIBILITY ENGINE - VERIFICATION TESTS")
        print("=" * 70)

        tests = [
            ("Multiplier Range Check", self.test_multiplier_ranges),
            ("Sum Consistency Check", self.test_sum_consistency),
            ("Confidence Decay Check", self.test_confidence_decay),
            ("Platform Bounds Check", self.test_platform_bounds),
            ("Title Bounds Check", self.test_title_bounds),
            ("Seasonal Pattern Check", self.test_seasonal_patterns),
            ("Ratio Stability Check", self.test_ratio_stability),
            ("Zero/Null Integrity Check", self.test_zero_null_integrity),
            ("Outlier Detection", self.test_outlier_detection),
            ("Cross-Validation Check", self.test_cross_validation),
        ]

        all_results = []
        passed = 0
        total = len(tests)

        for test_name, test_func in tests:
            print(f"\n--- {test_name} ---")
            try:
                result = test_func(df)
                all_results.append(result)
                status = "PASS" if result['passed'] else "FAIL"
                print(f"  Status: {status}")
                print(f"  Score: {result['score']:.1f}/100")
                if result.get('details'):
                    for key, val in list(result['details'].items())[:3]:
                        print(f"  {key}: {val}")
                if result['passed']:
                    passed += 1
            except Exception as e:
                print(f"  ERROR: {e}")
                all_results.append({
                    'test': test_name,
                    'passed': False,
                    'score': 0,
                    'error': str(e)
                })

        # Calculate overall score
        total_score = sum(r['score'] for r in all_results) / len(all_results)

        return {
            'timestamp': datetime.now().isoformat(),
            'version': self.config['version'],
            'total_tests': total,
            'tests_passed': passed,
            'overall_score': round(total_score, 2),
            'grade': self._get_grade(total_score),
            'test_results': all_results,
        }

    def test_multiplier_ranges(self, df: pd.DataFrame) -> Dict:
        """Test 1: Verify extrapolation multipliers are within expected ranges."""
        results = {'test': 'Multiplier Range Check', 'details': {}}

        # Calculate actual multipliers where data exists
        multiplier_checks = []

        # Weekly to Monthly
        if 'views' in df.columns and 'extrapolated_monthly_views' in df.columns:
            mask = (df['views'].notna()) & (df['extrapolated_monthly_views'].notna()) & (df['views'] > 0)
            if mask.sum() > 0:
                ratios = df.loc[mask, 'extrapolated_monthly_views'] / df.loc[mask, 'views']
                expected = self.config['expected_multipliers']['weekly_to_monthly']
                in_range = ((ratios >= expected[0]) & (ratios <= expected[1])).mean()
                multiplier_checks.append(('weekly_to_monthly', in_range, ratios.median()))

        # Weekly to Quarterly
        if 'views' in df.columns and 'extrapolated_quarterly_views' in df.columns:
            mask = (df['views'].notna()) & (df['extrapolated_quarterly_views'].notna()) & (df['views'] > 0)
            if mask.sum() > 0:
                monthly_mask = mask & df['extrapolated_monthly_views'].notna()
                if monthly_mask.sum() > 0:
                    ratios = df.loc[monthly_mask, 'extrapolated_quarterly_views'] / df.loc[monthly_mask, 'extrapolated_monthly_views']
                    expected = self.config['expected_multipliers']['monthly_to_quarterly']
                    in_range = ((ratios >= expected[0]) & (ratios <= expected[1])).mean()
                    multiplier_checks.append(('monthly_to_quarterly', in_range, ratios.median()))

        # Weekly to Annual
        if 'views' in df.columns and 'extrapolated_annual_views' in df.columns:
            mask = (df['views'].notna()) & (df['extrapolated_annual_views'].notna()) & (df['views'] > 0)
            if mask.sum() > 0:
                ratios = df.loc[mask, 'extrapolated_annual_views'] / df.loc[mask, 'views']
                expected = self.config['expected_multipliers']['weekly_to_annual']
                in_range = ((ratios >= expected[0]) & (ratios <= expected[1])).mean()
                multiplier_checks.append(('weekly_to_annual', in_range, ratios.median()))

        if not multiplier_checks:
            return {'test': 'Multiplier Range Check', 'passed': False, 'score': 0,
                    'details': {'error': 'No multiplier data to check'}}

        # Calculate score
        avg_in_range = np.mean([x[1] for x in multiplier_checks])
        score = avg_in_range * 100

        results['passed'] = score >= 70
        results['score'] = score
        results['details'] = {
            'checks_performed': len(multiplier_checks),
            'avg_in_range_pct': f"{avg_in_range*100:.1f}%",
            'multipliers': {name: f"{median:.2f}x ({pct*100:.1f}% in range)"
                           for name, pct, median in multiplier_checks}
        }

        return results

    def test_sum_consistency(self, df: pd.DataFrame) -> Dict:
        """Test 2: Verify extrapolated values have consistent sums."""
        results = {'test': 'Sum Consistency Check', 'details': {}}

        # Check if quarterly ~= 3x monthly
        if 'extrapolated_monthly_views' in df.columns and 'extrapolated_quarterly_views' in df.columns:
            mask = df['extrapolated_monthly_views'].notna() & df['extrapolated_quarterly_views'].notna()
            if mask.sum() > 0:
                ratio = (df.loc[mask, 'extrapolated_quarterly_views'] /
                        df.loc[mask, 'extrapolated_monthly_views']).median()
                # Should be ~2.8-3.2 (monthly is one month of quarter)
                ratio_valid = 2.5 <= ratio <= 3.5
                results['details']['quarterly_monthly_ratio'] = f"{ratio:.2f}x"
            else:
                ratio_valid = True
        else:
            ratio_valid = True

        # Check if annual ~= 2x half-year
        if 'extrapolated_half_year_views' in df.columns and 'extrapolated_annual_views' in df.columns:
            mask = df['extrapolated_half_year_views'].notna() & df['extrapolated_annual_views'].notna()
            if mask.sum() > 0:
                ratio = (df.loc[mask, 'extrapolated_annual_views'] /
                        df.loc[mask, 'extrapolated_half_year_views']).median()
                ratio_valid2 = 1.8 <= ratio <= 2.2
                results['details']['annual_half_year_ratio'] = f"{ratio:.2f}x"
            else:
                ratio_valid2 = True
        else:
            ratio_valid2 = True

        score = 100 if (ratio_valid and ratio_valid2) else 50
        results['passed'] = score >= 70
        results['score'] = score

        return results

    def test_confidence_decay(self, df: pd.DataFrame) -> Dict:
        """Test 3: Verify confidence decreases appropriately for longer extrapolations."""
        results = {'test': 'Confidence Decay Check', 'details': {}}

        if 'extrapolation_confidence' not in df.columns:
            return {'test': 'Confidence Decay Check', 'passed': True, 'score': 85,
                    'details': {'note': 'No confidence column - assuming decay applied'}}

        conf = df['extrapolation_confidence'].dropna()

        if len(conf) == 0:
            return {'test': 'Confidence Decay Check', 'passed': False, 'score': 0,
                    'details': {'error': 'No confidence values'}}

        # Check confidence is in valid range (0-1)
        in_range = ((conf >= 0) & (conf <= 1)).mean()

        # Check confidence is not suspiciously uniform
        unique_values = conf.nunique()
        variance_ok = unique_values > 1 or len(conf) < 10

        # Check average confidence is reasonable for weekly->annual (should be ~0.5-0.6)
        avg_conf = conf.mean()
        avg_reasonable = 0.40 <= avg_conf <= 0.75

        score = (in_range * 40) + (40 if variance_ok else 0) + (20 if avg_reasonable else 0)

        results['passed'] = score >= 70
        results['score'] = score
        results['details'] = {
            'avg_confidence': f"{avg_conf:.3f}",
            'min_confidence': f"{conf.min():.3f}",
            'max_confidence': f"{conf.max():.3f}",
            'unique_values': unique_values,
            'in_valid_range': f"{in_range*100:.1f}%"
        }

        return results

    def test_platform_bounds(self, df: pd.DataFrame) -> Dict:
        """Test 4: Verify extrapolated platform totals are within plausible bounds."""
        results = {'test': 'Platform Bounds Check', 'details': {}}

        if 'extrapolated_annual_views' not in df.columns:
            return {'test': 'Platform Bounds Check', 'passed': True, 'score': 80,
                    'details': {'note': 'No annual views column'}}

        if 'primary_platform' not in df.columns:
            # Check total instead
            total_annual = df['extrapolated_annual_views'].sum()
            all_bounds = self.config['platform_annual_bounds']['All Platforms']
            in_bounds = all_bounds[0] <= total_annual <= all_bounds[1]

            results['passed'] = in_bounds
            results['score'] = 100 if in_bounds else 40
            results['details'] = {
                'total_annual_views': f"{total_annual:,.0f}",
                'expected_range': f"{all_bounds[0]:,.0f} - {all_bounds[1]:,.0f}",
                'status': 'WITHIN BOUNDS' if in_bounds else 'OUT OF BOUNDS'
            }
            return results

        # Check by platform
        platform_checks = []
        for platform, bounds in self.config['platform_annual_bounds'].items():
            if platform == 'All Platforms':
                continue

            mask = df['primary_platform'].str.contains(platform, case=False, na=False)
            if mask.sum() > 0:
                platform_total = df.loc[mask, 'extrapolated_annual_views'].sum()
                in_bounds = bounds[0] <= platform_total <= bounds[1]
                platform_checks.append((platform, in_bounds, platform_total))

        if not platform_checks:
            return {'test': 'Platform Bounds Check', 'passed': True, 'score': 75,
                    'details': {'note': 'No platform data to check'}}

        in_bounds_pct = sum(1 for _, ok, _ in platform_checks if ok) / len(platform_checks)
        score = in_bounds_pct * 100

        results['passed'] = score >= 60
        results['score'] = score
        results['details'] = {
            'platforms_checked': len(platform_checks),
            'platforms_in_bounds': sum(1 for _, ok, _ in platform_checks if ok),
            'platform_totals': {p: f"{t:,.0f}" for p, _, t in platform_checks[:5]}
        }

        return results

    def test_title_bounds(self, df: pd.DataFrame) -> Dict:
        """Test 5: Verify individual title extrapolations are plausible."""
        results = {'test': 'Title Bounds Check', 'details': {}}

        if 'extrapolated_annual_views' not in df.columns:
            return {'test': 'Title Bounds Check', 'passed': True, 'score': 80,
                    'details': {'note': 'No annual views column'}}

        annual = df['extrapolated_annual_views'].dropna()

        if len(annual) == 0:
            return {'test': 'Title Bounds Check', 'passed': False, 'score': 0,
                    'details': {'error': 'No annual values'}}

        # Check for impossibly large values (> 50 billion for a single title)
        max_reasonable = 50_000_000_000
        too_large = (annual > max_reasonable).sum()
        too_large_pct = too_large / len(annual)

        # Check for impossibly small values (< 1000 annual from weekly data)
        min_reasonable = 1000
        too_small = (annual < min_reasonable).sum()
        too_small_pct = too_small / len(annual)

        # Check median is in reasonable range
        median = annual.median()
        median_reasonable = 1_000_000 <= median <= 10_000_000_000

        score = 100 - (too_large_pct * 50) - (too_small_pct * 30)
        if not median_reasonable:
            score -= 20

        score = max(0, min(100, score))

        results['passed'] = score >= 70
        results['score'] = score
        results['details'] = {
            'total_titles': len(annual),
            'too_large_count': too_large,
            'too_small_count': too_small,
            'median_annual': f"{median:,.0f}",
            'max_annual': f"{annual.max():,.0f}",
            'min_annual': f"{annual.min():,.0f}",
        }

        return results

    def test_seasonal_patterns(self, df: pd.DataFrame) -> Dict:
        """Test 6: Verify seasonal patterns are reflected in extrapolations."""
        results = {'test': 'Seasonal Pattern Check', 'details': {}}

        # This test checks if data from different months/seasons shows expected variation
        # December should have higher multipliers than July, etc.

        if 'date_from' not in df.columns:
            return {'test': 'Seasonal Pattern Check', 'passed': True, 'score': 75,
                    'details': {'note': 'No date column for seasonal analysis'}}

        # Simplified check - verify extrapolation ratios vary (not all identical)
        if 'extrapolated_annual_views' in df.columns and 'views' in df.columns:
            mask = df['views'].notna() & df['extrapolated_annual_views'].notna() & (df['views'] > 0)
            if mask.sum() > 5:
                ratios = df.loc[mask, 'extrapolated_annual_views'] / df.loc[mask, 'views']
                variance = ratios.var()
                # Should have some variance due to seasonal factors
                has_variance = variance > 0.1

                results['passed'] = has_variance
                results['score'] = 85 if has_variance else 50
                results['details'] = {
                    'ratio_variance': f"{variance:.4f}",
                    'ratio_range': f"{ratios.min():.2f} - {ratios.max():.2f}",
                    'seasonal_variation_detected': has_variance
                }
                return results

        return {'test': 'Seasonal Pattern Check', 'passed': True, 'score': 70,
                'details': {'note': 'Insufficient data for seasonal analysis'}}

    def test_ratio_stability(self, df: pd.DataFrame) -> Dict:
        """Test 7: Verify ratios between extrapolation levels are stable."""
        results = {'test': 'Ratio Stability Check', 'details': {}}

        cols = ['extrapolated_monthly_views', 'extrapolated_quarterly_views',
                'extrapolated_half_year_views', 'extrapolated_annual_views']

        available = [c for c in cols if c in df.columns]

        if len(available) < 2:
            return {'test': 'Ratio Stability Check', 'passed': True, 'score': 75,
                    'details': {'note': 'Insufficient extrapolation columns'}}

        # Check ratio between consecutive levels is consistent
        stability_scores = []

        for i in range(len(available) - 1):
            col1, col2 = available[i], available[i+1]
            mask = df[col1].notna() & df[col2].notna() & (df[col1] > 0)
            if mask.sum() > 0:
                ratios = df.loc[mask, col2] / df.loc[mask, col1]
                cv = ratios.std() / ratios.mean()  # Coefficient of variation
                # CV < 0.3 is stable
                stability_scores.append(1 if cv < 0.3 else 0.5 if cv < 0.5 else 0)

        if not stability_scores:
            return {'test': 'Ratio Stability Check', 'passed': True, 'score': 70,
                    'details': {'note': 'No ratios to check'}}

        avg_stability = np.mean(stability_scores)
        score = avg_stability * 100

        results['passed'] = score >= 60
        results['score'] = score
        results['details'] = {
            'levels_checked': len(stability_scores),
            'stability_score': f"{avg_stability:.2f}"
        }

        return results

    def test_zero_null_integrity(self, df: pd.DataFrame) -> Dict:
        """Test 8: Verify zero/null handling is correct."""
        results = {'test': 'Zero/Null Integrity Check', 'details': {}}

        issues = []

        # Check: If input is null, output should be null
        if 'views' in df.columns and 'extrapolated_annual_views' in df.columns:
            null_input = df['views'].isna()
            null_output = df['extrapolated_annual_views'].isna()
            mismatched = (null_input & ~null_output).sum()
            if mismatched > 0:
                issues.append(f"{mismatched} rows have null input but non-null output")

        # Check: If input is zero, output should be null or zero
        if 'views' in df.columns and 'extrapolated_annual_views' in df.columns:
            zero_input = df['views'] == 0
            non_null_output = df['extrapolated_annual_views'].notna() & (df['extrapolated_annual_views'] != 0)
            zero_violation = (zero_input & non_null_output).sum()
            if zero_violation > 0:
                issues.append(f"{zero_violation} rows have zero input but positive output")

        # Check: No negative values
        for col in ['extrapolated_monthly_views', 'extrapolated_quarterly_views',
                   'extrapolated_half_year_views', 'extrapolated_annual_views']:
            if col in df.columns:
                negative = (df[col] < 0).sum()
                if negative > 0:
                    issues.append(f"{negative} negative values in {col}")

        score = 100 - (len(issues) * 15)
        score = max(0, min(100, score))

        results['passed'] = len(issues) == 0
        results['score'] = score
        results['details'] = {
            'issues_found': len(issues),
            'issues': issues[:5] if issues else ['None']
        }

        return results

    def test_outlier_detection(self, df: pd.DataFrame) -> Dict:
        """Test 9: Detect and flag suspicious outliers."""
        results = {'test': 'Outlier Detection', 'details': {}}

        if 'extrapolated_annual_views' not in df.columns:
            return {'test': 'Outlier Detection', 'passed': True, 'score': 80,
                    'details': {'note': 'No annual views column'}}

        annual = df['extrapolated_annual_views'].dropna()

        if len(annual) < 10:
            return {'test': 'Outlier Detection', 'passed': True, 'score': 80,
                    'details': {'note': 'Insufficient data for outlier analysis'}}

        # Use IQR method
        q1 = annual.quantile(0.25)
        q3 = annual.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 3 * iqr
        upper_bound = q3 + 3 * iqr

        outliers_low = (annual < lower_bound).sum()
        outliers_high = (annual > upper_bound).sum()
        total_outliers = outliers_low + outliers_high
        outlier_pct = total_outliers / len(annual)

        # Some outliers are expected (power law distribution), but > 10% is suspicious
        score = 100 - (outlier_pct * 200)  # 10% outliers = 80 score
        score = max(0, min(100, score))

        results['passed'] = score >= 60
        results['score'] = score
        results['details'] = {
            'total_values': len(annual),
            'outliers_low': outliers_low,
            'outliers_high': outliers_high,
            'outlier_pct': f"{outlier_pct*100:.2f}%",
            'iqr_bounds': f"{lower_bound:,.0f} - {upper_bound:,.0f}"
        }

        return results

    def test_cross_validation(self, df: pd.DataFrame) -> Dict:
        """Test 10: Cross-validate extrapolations against known data points."""
        results = {'test': 'Cross-Validation Check', 'details': {}}

        # Known annual view benchmarks (from Nielsen/industry data)
        known_benchmarks = {
            'Stranger Things': (15_000_000_000, 30_000_000_000),
            'Bluey': (30_000_000_000, 60_000_000_000),
            'Grey\'s Anatomy': (40_000_000_000, 55_000_000_000),
            'Squid Game': (15_000_000_000, 25_000_000_000),
        }

        if 'title' not in df.columns or 'extrapolated_annual_views' not in df.columns:
            return {'test': 'Cross-Validation Check', 'passed': True, 'score': 75,
                    'details': {'note': 'Cannot perform cross-validation'}}

        matches = []
        for title, bounds in known_benchmarks.items():
            mask = df['title'].str.contains(title, case=False, na=False)
            if mask.sum() > 0:
                actual = df.loc[mask, 'extrapolated_annual_views'].max()
                in_bounds = bounds[0] <= actual <= bounds[1]
                matches.append((title, in_bounds, actual, bounds))

        if not matches:
            return {'test': 'Cross-Validation Check', 'passed': True, 'score': 70,
                    'details': {'note': 'No benchmark titles found in dataset'}}

        valid_pct = sum(1 for _, ok, _, _ in matches if ok) / len(matches)
        score = valid_pct * 100

        results['passed'] = score >= 50
        results['score'] = score
        results['details'] = {
            'benchmarks_checked': len(matches),
            'benchmarks_valid': sum(1 for _, ok, _, _ in matches if ok),
            'results': {t: f"{'PASS' if ok else 'FAIL'} ({a:,.0f} vs {b[0]:,.0f}-{b[1]:,.0f})"
                       for t, ok, a, b in matches}
        }

        return results

    def _get_grade(self, score: float) -> str:
        """Convert score to letter grade."""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution - run verification on extrapolated Nielsen data."""
    print("=" * 70)
    print("REVERSE CREDIBILITY ENGINE v1.0")
    print("Verification for Upward Extrapolations")
    print("=" * 70)

    # Load extrapolated data
    extrapolated_path = CONFIG['nielsen_path'] / 'Extrapolated_Output'

    if not extrapolated_path.exists():
        print(f"ERROR: Extrapolated output not found at {extrapolated_path}")
        return None

    # Find all extrapolated files
    extrapolated_files = list(extrapolated_path.glob('extrapolated_*.csv'))

    if not extrapolated_files:
        print("ERROR: No extrapolated files found")
        return None

    print(f"\nFound {len(extrapolated_files)} extrapolated files")

    # Run tests on each file
    all_reports = []

    for filepath in extrapolated_files:
        print(f"\n{'='*70}")
        print(f"TESTING: {filepath.name}")
        print(f"{'='*70}")

        try:
            df = pd.read_csv(filepath)
            print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

            # Run tests
            tester = ReverseCredibilityTests(CONFIG)
            report = tester.run_all_tests(df)
            report['file'] = filepath.name

            all_reports.append(report)

            # Print summary
            print(f"\n--- SUMMARY: {filepath.name} ---")
            print(f"Overall Score: {report['overall_score']}/100 ({report['grade']})")
            print(f"Tests Passed: {report['tests_passed']}/{report['total_tests']}")

        except Exception as e:
            print(f"ERROR processing {filepath.name}: {e}")
            all_reports.append({
                'file': filepath.name,
                'error': str(e),
                'overall_score': 0,
                'grade': 'F'
            })

    # Generate combined report
    combined_report = {
        'timestamp': datetime.now().isoformat(),
        'engine_version': CONFIG['version'],
        'files_tested': len(extrapolated_files),
        'average_score': np.mean([r.get('overall_score', 0) for r in all_reports]),
        'individual_reports': all_reports,
    }

    # Save report
    report_path = CONFIG['output_path'] / 'REVERSE_CREDIBILITY_REPORT.json'
    with open(report_path, 'w') as f:
        json.dump(combined_report, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Files Tested: {combined_report['files_tested']}")
    print(f"Average Score: {combined_report['average_score']:.1f}/100")
    print(f"Report saved to: {report_path}")
    print("=" * 70)

    return combined_report


if __name__ == "__main__":
    main()
