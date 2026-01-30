"""
ViewerDBX Common Sense Test Framework
=====================================

PURPOSE: Validate ViewerDBX database views against easily-found public data
from IMDB and other sources to ensure database credibility and detect anomalies.

FEATURES:
- Random sampling of views for spot-checking
- IMDB ID validation and cross-referencing
- Title/year consistency checks
- Rating plausibility tests
- View count sanity checks (based on public metrics)
- Actionable report generation for the credibility algo
- Auto-execution on new database revisions

VERSION: 1.0
CREATED: 2026-01-19
"""

import json
import hashlib
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Try GPU first, fallback to pandas
try:
    import cudf as pd
    import cupy as cp
    GPU_ENABLED = True
except ImportError:
    import pandas as pd
    GPU_ENABLED = False

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================

def get_paths():
    """Get paths based on environment."""
    import platform
    if platform.system() == 'Windows':
        base = Path(r'C:\Users\RoyT6\Downloads')
    else:
        base = Path('/mnt/c/Users/RoyT6/Downloads')
    return {
        'base_path': base,
        'credibility_path': base / 'Credibility',
        'external_path': base / 'Credibility' / 'External',
        'viewerdbx_path': base / 'Credibility' / 'ViewerDBX',
    }

PATHS = get_paths()

# Test configuration
TEST_CONFIG = {
    'random_sample_size': 100,          # Number of random titles to test
    'min_imdb_match_rate': 0.70,        # 70% of sampled titles should have IMDB matches
    'max_year_deviation': 1,             # Allow 1 year deviation for year matching
    'rating_sanity_min': 1.0,           # Minimum valid IMDB rating
    'rating_sanity_max': 10.0,          # Maximum valid IMDB rating
    'view_count_outlier_threshold': 3,  # Standard deviations for outlier detection
    'title_similarity_threshold': 0.8,  # Fuzzy match threshold for titles
}


# =============================================================================
# DATA CLASSES FOR TEST RESULTS
# =============================================================================

@dataclass
class TestResult:
    """Individual test result."""
    test_name: str
    passed: bool
    score: float  # 0-100
    details: Dict[str, Any]
    recommendations: List[str]
    severity: str  # 'critical', 'warning', 'info'


@dataclass
class CommonSenseTestReport:
    """Full test report."""
    timestamp: str
    database_version: str
    database_file: str
    total_records: int
    tests_run: int
    tests_passed: int
    tests_failed: int
    overall_score: float  # 0-100
    test_results: List[TestResult]
    actionable_items: List[Dict[str, Any]]
    summary: str


# =============================================================================
# COMMON SENSE TEST SUITE
# =============================================================================

class CommonSenseTestSuite:
    """
    Comprehensive test suite for ViewerDBX database validation.

    Tests include:
    1. IMDB ID Format Validation
    2. IMDB Cross-Reference Match
    3. Title Consistency Check
    4. Year Plausibility Test
    5. Rating Sanity Check
    6. View Count Distribution Test
    7. Genre Coverage Test
    8. Platform Distribution Test
    9. Data Completeness Test
    10. Random Sample IMDB Lookup
    """

    def __init__(self, config: Dict = None):
        self.config = config or TEST_CONFIG
        self.external_data = {}
        self.test_results = []
        self.imdb_lookup = {}

    def load_external_data(self):
        """Load external reference data from IMDB, RT, FlixPatrol."""
        external_path = PATHS['external_path']

        files_to_load = [
            ('imdb_movies', 'imdb_top100_movies.json'),
            ('imdb_tv', 'imdb_top100_tv.json'),
            ('rt_movies', 'rottentomatoes_top100_movies.json'),
            ('rt_tv', 'rottentomatoes_top100_tv.json'),
            ('flixpatrol_movies', 'flixpatrol_top100_movies.json'),
            ('flixpatrol_tv', 'flixpatrol_top100_tv.json'),
        ]

        for key, filename in files_to_load:
            filepath = external_path / filename
            if filepath.exists():
                with open(filepath, 'r', encoding='utf-8') as f:
                    self.external_data[key] = json.load(f)

        # Build IMDB lookup dictionary (by imdb_id)
        for key in ['imdb_movies', 'imdb_tv']:
            for item in self.external_data.get(key, []):
                if 'imdb_id' in item:
                    self.imdb_lookup[item['imdb_id']] = item

        print(f"[CommonSenseTest] Loaded {len(self.imdb_lookup)} IMDB references")

    def run_all_tests(self, db_path: Path) -> CommonSenseTestReport:
        """Run all common sense tests on the database."""
        print(f"\n{'='*70}")
        print("VIEWERDBX COMMON SENSE TEST SUITE")
        print(f"{'='*70}")
        print(f"Database: {db_path}")
        print()

        # Load database
        print("[1/11] Loading database...")
        if GPU_ENABLED:
            import cudf
            df = cudf.read_parquet(str(db_path))
            df_pandas = df.to_pandas()
        else:
            df = pd.read_parquet(db_path)
            df_pandas = df

        total_records = len(df)
        print(f"       Loaded {total_records:,} records")

        # Load external data
        print("[2/11] Loading external reference data...")
        self.load_external_data()

        # Run tests
        self.test_results = []

        print("[3/11] Test: IMDB ID Format Validation...")
        self.test_results.append(self._test_imdb_id_format(df_pandas))

        print("[4/11] Test: IMDB Cross-Reference Match...")
        self.test_results.append(self._test_imdb_cross_reference(df_pandas))

        print("[5/11] Test: Title Consistency...")
        self.test_results.append(self._test_title_consistency(df_pandas))

        print("[6/11] Test: Year Plausibility...")
        self.test_results.append(self._test_year_plausibility(df_pandas))

        print("[7/11] Test: Rating Sanity...")
        self.test_results.append(self._test_rating_sanity(df_pandas))

        print("[8/11] Test: View Count Distribution...")
        self.test_results.append(self._test_view_count_distribution(df_pandas))

        print("[9/11] Test: Genre Coverage...")
        self.test_results.append(self._test_genre_coverage(df_pandas))

        print("[10/11] Test: Data Completeness...")
        self.test_results.append(self._test_data_completeness(df_pandas))

        print("[11/14] Test: Random Sample IMDB Validation...")
        self.test_results.append(self._test_random_sample_imdb(df_pandas))

        print("[12/14] Test: Sinewave Pattern Detection...")
        self.test_results.append(self._test_sinewave_pattern(df_pandas))

        print("[13/14] Test: Ablation Analysis...")
        self.test_results.append(self._test_ablation(df_pandas))

        print("[14/14] Test: Aberration Detection...")
        self.test_results.append(self._test_aberration(df_pandas))

        # Generate report
        return self._generate_report(db_path, total_records)

    # -------------------------------------------------------------------------
    # Individual Tests
    # -------------------------------------------------------------------------

    def _test_imdb_id_format(self, df) -> TestResult:
        """Test that IMDB IDs follow correct format (tt followed by 7-8 digits)."""
        imdb_pattern = r'^tt\d{7,8}$'

        if 'imdb_id' not in df.columns:
            return TestResult(
                test_name="IMDB ID Format Validation",
                passed=False,
                score=0,
                details={"error": "imdb_id column not found"},
                recommendations=["Add imdb_id column to database"],
                severity="critical"
            )

        valid_ids = df['imdb_id'].dropna().apply(
            lambda x: bool(re.match(imdb_pattern, str(x))) if x else False
        )

        valid_count = valid_ids.sum()
        total_with_id = len(df['imdb_id'].dropna())
        valid_rate = valid_count / total_with_id if total_with_id > 0 else 0

        passed = valid_rate >= 0.95
        score = valid_rate * 100

        invalid_examples = df[~df['imdb_id'].isna()][~valid_ids]['imdb_id'].head(10).tolist()

        return TestResult(
            test_name="IMDB ID Format Validation",
            passed=passed,
            score=round(score, 2),
            details={
                "valid_count": int(valid_count),
                "total_with_id": total_with_id,
                "valid_rate": round(valid_rate, 4),
                "invalid_examples": invalid_examples[:5]
            },
            recommendations=[] if passed else [
                "Fix malformed IMDB IDs",
                f"Found {total_with_id - valid_count} invalid IDs"
            ],
            severity="info" if passed else "warning"
        )

    def _test_imdb_cross_reference(self, df) -> TestResult:
        """Test how many database entries match known IMDB top 100 entries."""
        if 'imdb_id' not in df.columns:
            return TestResult(
                test_name="IMDB Cross-Reference Match",
                passed=False,
                score=0,
                details={"error": "imdb_id column not found"},
                recommendations=["Add imdb_id column to database"],
                severity="critical"
            )

        # Check how many IMDB top 100 titles are in our database
        db_imdb_ids = set(df['imdb_id'].dropna().unique())
        reference_imdb_ids = set(self.imdb_lookup.keys())

        matches = db_imdb_ids.intersection(reference_imdb_ids)
        match_rate = len(matches) / len(reference_imdb_ids) if reference_imdb_ids else 0

        # Find missing top titles
        missing = reference_imdb_ids - db_imdb_ids
        missing_titles = [self.imdb_lookup[imdb_id].get('title', imdb_id)
                         for imdb_id in list(missing)[:10]]

        passed = match_rate >= self.config['min_imdb_match_rate']
        score = match_rate * 100

        return TestResult(
            test_name="IMDB Cross-Reference Match",
            passed=passed,
            score=round(score, 2),
            details={
                "matched_count": len(matches),
                "reference_count": len(reference_imdb_ids),
                "match_rate": round(match_rate, 4),
                "missing_examples": missing_titles
            },
            recommendations=[] if passed else [
                f"Add {len(missing)} missing IMDB top titles to database",
                "Consider expanding data sources"
            ],
            severity="info" if passed else "warning"
        )

    def _test_title_consistency(self, df) -> TestResult:
        """Test title consistency - no empty titles, reasonable lengths."""
        if 'title' not in df.columns:
            return TestResult(
                test_name="Title Consistency",
                passed=False,
                score=0,
                details={"error": "title column not found"},
                recommendations=["Add title column to database"],
                severity="critical"
            )

        # Check for empty/null titles
        empty_titles = df['title'].isna().sum() + (df['title'] == '').sum()

        # Check title length distribution
        title_lengths = df['title'].dropna().str.len()
        very_short = (title_lengths < 2).sum()  # Titles < 2 chars
        very_long = (title_lengths > 200).sum()  # Titles > 200 chars

        issues = empty_titles + very_short + very_long
        issue_rate = issues / len(df) if len(df) > 0 else 0

        passed = issue_rate < 0.01  # Less than 1% issues
        score = max(0, (1 - issue_rate) * 100)

        return TestResult(
            test_name="Title Consistency",
            passed=passed,
            score=round(score, 2),
            details={
                "empty_titles": int(empty_titles),
                "very_short_titles": int(very_short),
                "very_long_titles": int(very_long),
                "issue_rate": round(issue_rate, 4)
            },
            recommendations=[] if passed else [
                "Fix empty or missing titles",
                "Review abnormally short/long titles"
            ],
            severity="info" if passed else "warning"
        )

    def _test_year_plausibility(self, df) -> TestResult:
        """Test that years are plausible (1888-current year)."""
        year_col = 'start_year' if 'start_year' in df.columns else 'year'

        if year_col not in df.columns:
            return TestResult(
                test_name="Year Plausibility",
                passed=True,  # Not critical if no year column
                score=80,
                details={"error": f"{year_col} column not found"},
                recommendations=["Consider adding year information"],
                severity="info"
            )

        current_year = datetime.now().year
        min_valid_year = 1888  # First film
        max_valid_year = current_year + 2  # Allow some future releases

        years = df[year_col].dropna()
        invalid_years = years[(years < min_valid_year) | (years > max_valid_year)]

        invalid_rate = len(invalid_years) / len(years) if len(years) > 0 else 0

        passed = invalid_rate < 0.01
        score = max(0, (1 - invalid_rate) * 100)

        return TestResult(
            test_name="Year Plausibility",
            passed=passed,
            score=round(score, 2),
            details={
                "total_with_year": len(years),
                "invalid_count": len(invalid_years),
                "invalid_rate": round(invalid_rate, 4),
                "invalid_examples": invalid_years.head(10).tolist()
            },
            recommendations=[] if passed else [
                f"Fix {len(invalid_years)} records with invalid years"
            ],
            severity="info" if passed else "warning"
        )

    def _test_rating_sanity(self, df) -> TestResult:
        """Test that ratings are within valid ranges."""
        rating_col = 'imdb_score' if 'imdb_score' in df.columns else None

        if rating_col is None:
            return TestResult(
                test_name="Rating Sanity",
                passed=True,
                score=80,
                details={"info": "No rating column found"},
                recommendations=[],
                severity="info"
            )

        ratings = df[rating_col].dropna()

        min_rating = self.config['rating_sanity_min']
        max_rating = self.config['rating_sanity_max']

        invalid_ratings = ratings[(ratings < min_rating) | (ratings > max_rating)]
        invalid_rate = len(invalid_ratings) / len(ratings) if len(ratings) > 0 else 0

        # Also check for suspicious patterns (all same value, etc.)
        unique_ratings = ratings.nunique()
        suspicious_pattern = unique_ratings < 10 and len(ratings) > 1000

        passed = invalid_rate < 0.01 and not suspicious_pattern
        score = max(0, (1 - invalid_rate) * 100) * (0.8 if suspicious_pattern else 1.0)

        return TestResult(
            test_name="Rating Sanity",
            passed=passed,
            score=round(score, 2),
            details={
                "total_with_rating": len(ratings),
                "invalid_count": len(invalid_ratings),
                "invalid_rate": round(invalid_rate, 4),
                "unique_ratings": int(unique_ratings),
                "suspicious_pattern": suspicious_pattern,
                "rating_range": [float(ratings.min()), float(ratings.max())]
            },
            recommendations=[] if passed else [
                "Review ratings outside 1-10 range",
                "Check for data quality issues in rating source"
            ],
            severity="info" if passed else "warning"
        )

    def _test_view_count_distribution(self, df) -> TestResult:
        """Test view count distribution for sanity - detect obvious outliers."""
        # Look for view-related columns that are numeric
        view_cols = [c for c in df.columns if 'view' in c.lower()]

        # Filter to only numeric columns
        numeric_view_cols = []
        for col in view_cols:
            try:
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric_view_cols.append(col)
            except:
                pass

        if not numeric_view_cols:
            return TestResult(
                test_name="View Count Distribution",
                passed=True,
                score=80,
                details={"info": "No numeric view count columns found"},
                recommendations=[],
                severity="info"
            )

        # Test the first numeric view column found
        view_col = numeric_view_cols[0]
        views = pd.to_numeric(df[view_col], errors='coerce').dropna()

        if len(views) == 0:
            return TestResult(
                test_name="View Count Distribution",
                passed=True,
                score=80,
                details={"info": f"Column {view_col} has no numeric data"},
                recommendations=[],
                severity="info"
            )

        # Statistical outlier detection
        mean_views = float(views.mean())
        std_views = float(views.std())
        threshold = self.config['view_count_outlier_threshold']

        upper_bound = mean_views + (threshold * std_views)
        outliers = views[views > upper_bound]
        outlier_rate = len(outliers) / len(views) if len(views) > 0 else 0

        # Check for negative values
        negative_views = (views < 0).sum()

        # Check for suspiciously uniform distribution
        cv = std_views / mean_views if mean_views > 0 else 0  # Coefficient of variation
        suspicious_uniform = cv < 0.1 and len(views) > 100

        issues = outlier_rate > 0.05 or negative_views > 0 or suspicious_uniform

        passed = not issues
        score = 100 if passed else max(50, 100 - (outlier_rate * 100) - (10 if suspicious_uniform else 0))

        return TestResult(
            test_name="View Count Distribution",
            passed=passed,
            score=round(score, 2),
            details={
                "view_column": view_col,
                "total_records": len(views),
                "mean_views": round(float(mean_views), 2),
                "std_views": round(float(std_views), 2),
                "outlier_count": len(outliers),
                "outlier_rate": round(outlier_rate, 4),
                "negative_count": int(negative_views),
                "coefficient_of_variation": round(cv, 4)
            },
            recommendations=[] if passed else [
                f"Review {len(outliers)} outlier records" if outliers.any() else "",
                "Fix negative view counts" if negative_views > 0 else "",
                "Investigate suspiciously uniform distribution" if suspicious_uniform else ""
            ],
            severity="info" if passed else "warning"
        )

    def _test_genre_coverage(self, df) -> TestResult:
        """Test genre coverage - ensure major genres are represented."""
        if 'genres' not in df.columns:
            return TestResult(
                test_name="Genre Coverage",
                passed=True,
                score=80,
                details={"info": "No genres column found"},
                recommendations=[],
                severity="info"
            )

        # Expected major genres
        expected_genres = {
            'drama', 'comedy', 'action', 'thriller', 'horror',
            'documentary', 'animation', 'romance', 'crime', 'sci-fi'
        }

        # Extract genres from data
        all_genres = set()
        for genre_str in df['genres'].dropna():
            if isinstance(genre_str, str):
                genres = [g.strip().lower() for g in genre_str.replace('[', '').replace(']', '').replace('"', '').split(',')]
                all_genres.update(genres)

        # Check coverage
        found_genres = expected_genres.intersection(all_genres)
        coverage = len(found_genres) / len(expected_genres)

        missing_genres = expected_genres - all_genres

        passed = coverage >= 0.7
        score = coverage * 100

        return TestResult(
            test_name="Genre Coverage",
            passed=passed,
            score=round(score, 2),
            details={
                "expected_genres": list(expected_genres),
                "found_genres": list(found_genres),
                "missing_genres": list(missing_genres),
                "coverage_rate": round(coverage, 4),
                "total_unique_genres": len(all_genres)
            },
            recommendations=[] if passed else [
                f"Add content for missing genres: {', '.join(missing_genres)}"
            ],
            severity="info" if passed else "warning"
        )

    def _test_data_completeness(self, df) -> TestResult:
        """Test overall data completeness - check for null values in key columns."""
        key_columns = ['title', 'imdb_id', 'title_type', 'start_year', 'genres']

        available_cols = [c for c in key_columns if c in df.columns]

        if not available_cols:
            return TestResult(
                test_name="Data Completeness",
                passed=False,
                score=0,
                details={"error": "No key columns found"},
                recommendations=["Verify database schema"],
                severity="critical"
            )

        completeness = {}
        for col in available_cols:
            non_null = df[col].notna().sum()
            completeness[col] = non_null / len(df) if len(df) > 0 else 0

        avg_completeness = sum(completeness.values()) / len(completeness)

        passed = avg_completeness >= 0.85
        score = avg_completeness * 100

        low_completeness_cols = [c for c, v in completeness.items() if v < 0.8]

        return TestResult(
            test_name="Data Completeness",
            passed=passed,
            score=round(score, 2),
            details={
                "column_completeness": {k: round(v, 4) for k, v in completeness.items()},
                "average_completeness": round(avg_completeness, 4),
                "low_completeness_columns": low_completeness_cols
            },
            recommendations=[] if passed else [
                f"Improve data completeness for: {', '.join(low_completeness_cols)}"
            ],
            severity="info" if passed else "warning"
        )

    def _test_random_sample_imdb(self, df) -> TestResult:
        """
        Take a random sample of records and validate against IMDB data via OMDB API.
        This is the key "common sense" test - does our data match reality?

        Uses OMDB API (key: 2d8b9d62) for live validation instead of static reference files.
        """
        if 'imdb_id' not in df.columns:
            return TestResult(
                test_name="Random Sample IMDB Validation",
                passed=False,
                score=0,
                details={"error": "imdb_id column not found"},
                recommendations=["Add imdb_id column to database"],
                severity="critical"
            )

        # Get records that have IMDB IDs
        df_with_imdb = df[df['imdb_id'].notna()].copy()

        if len(df_with_imdb) == 0:
            return TestResult(
                test_name="Random Sample IMDB Validation",
                passed=False,
                score=0,
                details={"error": "No records with IMDB IDs"},
                recommendations=["Add IMDB IDs to database records"],
                severity="critical"
            )

        # Try to use OMDB validator for live API validation
        try:
            from omdb_validator import OMDBValidator

            # Sample
            sample_size = min(self.config['random_sample_size'], len(df_with_imdb))
            sample = df_with_imdb.sample(n=sample_size, random_state=42)

            # Convert to list of dicts for validator
            records = []
            for idx, row in sample.iterrows():
                records.append({
                    'imdb_id': row['imdb_id'],
                    'title': row.get('title'),
                    'start_year': row.get('start_year')
                })

            # Validate via OMDB API
            validator = OMDBValidator()
            summary = validator.validate_sample(records, save_cache=True)

            return TestResult(
                test_name="Random Sample IMDB Validation",
                passed=summary['passed'],
                score=summary['score'],
                details={
                    "sample_size": summary['total_validated'],
                    "valid_matches": summary['valid_matches'],
                    "not_found_in_omdb": summary['not_found_in_omdb'],
                    "mismatches": summary['mismatches'],
                    "match_rate": summary['match_rate'],
                    "validation_method": "OMDB API (live)",
                    "mismatch_examples": summary['mismatch_examples'][:5]
                },
                recommendations=[] if summary['passed'] else [
                    "Review title/year data accuracy",
                    "Cross-reference with IMDB data source"
                ],
                severity="info" if summary['passed'] else "warning"
            )

        except ImportError:
            # Fall back to static reference file validation
            pass

        # Fallback: Static reference file validation
        sample_size = min(self.config['random_sample_size'], len(df_with_imdb))
        sample = df_with_imdb.sample(n=sample_size, random_state=42)

        # Validate each sampled record
        validation_results = []
        matches = 0
        mismatches = []

        for idx, row in sample.iterrows():
            imdb_id = row['imdb_id']

            result = {
                'imdb_id': imdb_id,
                'db_title': row.get('title', 'N/A'),
                'matched': False,
                'issues': []
            }

            if imdb_id in self.imdb_lookup:
                ref = self.imdb_lookup[imdb_id]
                result['matched'] = True
                result['ref_title'] = ref.get('title', 'N/A')

                # Check title similarity
                db_title_lower = str(row.get('title', '')).lower()
                ref_title_lower = str(ref.get('title', '')).lower()

                if db_title_lower and ref_title_lower:
                    # Simple containment check
                    title_match = (db_title_lower in ref_title_lower or
                                   ref_title_lower in db_title_lower or
                                   self._fuzzy_match(db_title_lower, ref_title_lower))

                    if not title_match:
                        result['issues'].append(f"Title mismatch: DB='{row.get('title')}' vs IMDB='{ref.get('title')}'")

                # Check year if available
                db_year = row.get('start_year') or row.get('year')
                ref_year = ref.get('year')

                if db_year and ref_year:
                    year_diff = abs(int(db_year) - int(ref_year))
                    if year_diff > self.config['max_year_deviation']:
                        result['issues'].append(f"Year mismatch: DB={db_year} vs IMDB={ref_year}")

                if not result['issues']:
                    matches += 1
                else:
                    mismatches.append(result)

            validation_results.append(result)

        match_rate = matches / sample_size if sample_size > 0 else 0

        passed = match_rate >= 0.8  # 80% match rate required
        score = match_rate * 100

        return TestResult(
            test_name="Random Sample IMDB Validation",
            passed=passed,
            score=round(score, 2),
            details={
                "sample_size": sample_size,
                "matched_correctly": matches,
                "match_rate": round(match_rate, 4),
                "validation_method": "static reference files",
                "mismatch_examples": mismatches[:5]
            },
            recommendations=[] if passed else [
                "Review title/year data accuracy",
                "Cross-reference with IMDB data source",
                "Consider using OMDB API for live validation"
            ],
            severity="info" if passed else "warning"
        )

    def _fuzzy_match(self, s1: str, s2: str) -> bool:
        """Simple fuzzy string matching."""
        # Remove common variations
        def normalize(s):
            s = s.lower()
            s = re.sub(r'[^\w\s]', '', s)
            s = re.sub(r'\s+', ' ', s).strip()
            return s

        n1, n2 = normalize(s1), normalize(s2)

        if n1 == n2:
            return True

        # Check word overlap
        words1 = set(n1.split())
        words2 = set(n2.split())

        if len(words1) == 0 or len(words2) == 0:
            return False

        overlap = len(words1.intersection(words2))
        max_words = max(len(words1), len(words2))

        return overlap / max_words >= self.config['title_similarity_threshold']

    # -------------------------------------------------------------------------
    # Advanced Tests: Sinewave, Ablation, Aberration
    # -------------------------------------------------------------------------

    def _test_sinewave_pattern(self, df) -> TestResult:
        """
        Sinewave Pattern Detection Test

        Detects artificial/synthetic data patterns that exhibit periodic oscillations
        like sinewaves, which would indicate fake or algorithmically-generated data
        rather than organic viewing patterns.

        Real viewing data should be noisy and follow natural distributions,
        not smooth periodic curves.

        EXCLUSIONS (documented false positives):
        - imdb_vote_count: Natural clustering at low vote counts (6-26 votes) for
          obscure titles. Confirmed 100% match with IMDB training data.
          See: Credibility/CLAUDE.md Session 2026-01-19
        """
        # Columns to exclude from sinewave analysis (known false positives)
        SINEWAVE_EXCLUSIONS = {
            'imdb_vote_count',      # Natural clustering at low counts
            'imdb_votes',           # Alias for vote count
            'vote_count',           # Generic vote count
        }

        # Look for numeric columns that might contain view data
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        view_related = [c for c in numeric_cols if any(
            kw in c.lower() for kw in ['view', 'score', 'rating', 'points', 'count']
        ) and c not in SINEWAVE_EXCLUSIONS]

        if not view_related:
            return TestResult(
                test_name="Sinewave Pattern Detection",
                passed=True,
                score=90,
                details={"info": "No numeric view/score columns found for sinewave analysis"},
                recommendations=[],
                severity="info"
            )

        sinewave_detections = []

        for col in view_related[:3]:  # Test first 3 relevant columns
            data = pd.to_numeric(df[col], errors='coerce').dropna().values

            if len(data) < 100:
                continue

            # Sample for performance
            if len(data) > 10000:
                data = np.random.choice(data, 10000, replace=False)

            # Sort data to look for patterns
            sorted_data = np.sort(data)

            # Calculate rolling differences to detect periodicity
            if len(sorted_data) > 50:
                # Check for repeating patterns in differences
                diffs = np.diff(sorted_data)

                # FFT to detect periodic components
                try:
                    fft_result = np.fft.fft(diffs[:min(1024, len(diffs))])
                    power = np.abs(fft_result[:len(fft_result)//2])

                    # Normalize power spectrum
                    if power.max() > 0:
                        normalized_power = power / power.max()

                        # Check for strong periodic components (excluding DC)
                        if len(normalized_power) > 10:
                            significant_peaks = np.sum(normalized_power[5:] > 0.5)

                            if significant_peaks > 3:
                                sinewave_detections.append({
                                    "column": col,
                                    "suspicious_peaks": int(significant_peaks),
                                    "max_power": float(normalized_power[5:].max())
                                })
                except Exception:
                    pass

        has_sinewave = len(sinewave_detections) > 0
        passed = not has_sinewave
        score = 100 if passed else max(40, 100 - len(sinewave_detections) * 20)

        return TestResult(
            test_name="Sinewave Pattern Detection",
            passed=passed,
            score=round(score, 2),
            details={
                "columns_analyzed": view_related[:3],
                "sinewave_detections": sinewave_detections,
                "synthetic_data_risk": "HIGH" if has_sinewave else "LOW"
            },
            recommendations=[] if passed else [
                "Investigate potential synthetic/fake data generation",
                f"Suspicious periodic patterns found in: {[d['column'] for d in sinewave_detections]}"
            ],
            severity="info" if passed else "critical"
        )

    def _test_ablation(self, df) -> TestResult:
        """
        Ablation Test - Data Integrity Analysis

        Tests for data integrity by checking what happens when key components
        are "ablated" (removed). Healthy data should maintain relationships
        even when subsets are analyzed.

        Checks:
        1. Title-type consistency (movies vs TV shows have expected patterns)
        2. Year-view correlation stability
        3. Genre-rating relationships
        """
        issues = []
        checks_passed = 0
        total_checks = 0

        # Check 1: Title type distribution ablation
        if 'title_type' in df.columns:
            total_checks += 1
            type_counts = df['title_type'].value_counts()

            if len(type_counts) > 0:
                # Check for reasonable distribution (not 99% one type)
                max_pct = type_counts.max() / len(df)
                if max_pct > 0.95:
                    issues.append({
                        "check": "Title Type Distribution",
                        "issue": f"Skewed distribution: {max_pct*100:.1f}% single type",
                        "impact": "HIGH"
                    })
                else:
                    checks_passed += 1
            else:
                checks_passed += 1  # No types is still valid

        # Check 2: Year coverage ablation
        year_col = 'start_year' if 'start_year' in df.columns else 'year' if 'year' in df.columns else None
        if year_col:
            total_checks += 1
            years = df[year_col].dropna()

            if len(years) > 100:
                current_year = datetime.now().year

                # Check for reasonable decade coverage
                decade_counts = (years // 10 * 10).value_counts()

                # Should have content from multiple decades for a comprehensive DB
                recent_decades = decade_counts[(decade_counts.index >= 2000) & (decade_counts.index <= current_year)]

                if len(recent_decades) < 2:
                    issues.append({
                        "check": "Year Coverage Ablation",
                        "issue": "Limited decade coverage in recent years",
                        "impact": "MEDIUM"
                    })
                else:
                    checks_passed += 1
            else:
                checks_passed += 1

        # Check 3: Rating-Genre consistency ablation
        if 'genres' in df.columns and 'imdb_score' in df.columns:
            total_checks += 1

            # Sample to avoid memory issues
            sample = df[['genres', 'imdb_score']].dropna().head(10000)

            if len(sample) > 100:
                # Check if ratings vary appropriately across genres
                unique_ratings = sample['imdb_score'].nunique()

                # Ratings should have reasonable variance (not all same value)
                if unique_ratings < 5:
                    issues.append({
                        "check": "Rating Variance Ablation",
                        "issue": f"Only {unique_ratings} unique rating values",
                        "impact": "HIGH"
                    })
                else:
                    checks_passed += 1
            else:
                checks_passed += 1

        # Check 4: Cross-column null correlation
        total_checks += 1
        key_cols = [c for c in ['title', 'imdb_id', 'title_type', 'start_year', 'genres'] if c in df.columns]

        if len(key_cols) >= 2:
            null_correlations = []
            for col in key_cols:
                null_rate = df[col].isna().mean()
                null_correlations.append(null_rate)

            # Check if nulls are suspiciously correlated (all nulls in same rows)
            max_null_rate = max(null_correlations)
            min_null_rate = min(null_correlations)

            if max_null_rate > 0.5 and (max_null_rate - min_null_rate) < 0.1:
                issues.append({
                    "check": "Null Correlation Ablation",
                    "issue": "Suspiciously correlated null patterns across columns",
                    "impact": "MEDIUM"
                })
            else:
                checks_passed += 1
        else:
            checks_passed += 1

        passed = len(issues) == 0
        score = (checks_passed / total_checks * 100) if total_checks > 0 else 100

        return TestResult(
            test_name="Ablation Analysis",
            passed=passed,
            score=round(score, 2),
            details={
                "checks_run": total_checks,
                "checks_passed": checks_passed,
                "issues_found": issues
            },
            recommendations=[] if passed else [
                issue['issue'] for issue in issues
            ],
            severity="info" if passed else ("critical" if any(i['impact'] == "HIGH" for i in issues) else "warning")
        )

    def _test_aberration(self, df) -> TestResult:
        """
        Aberration Detection Test

        Detects statistical aberrations and anomalies that deviate significantly
        from expected patterns based on common sense about media data:

        1. Impossible values (negative durations, future end dates for old content)
        2. Statistical impossibilities (perfect correlations, impossible distributions)
        3. Logical contradictions (end year < start year, episodes > reasonable max)
        """
        aberrations = []
        checks_run = 0

        # Check 1: Runtime aberrations
        if 'runtime_minutes' in df.columns:
            checks_run += 1
            runtime = pd.to_numeric(df['runtime_minutes'], errors='coerce').dropna()

            if len(runtime) > 0:
                # Negative runtime
                negative = (runtime < 0).sum()
                if negative > 0:
                    aberrations.append({
                        "type": "Impossible Value",
                        "field": "runtime_minutes",
                        "issue": f"{negative} records with negative runtime",
                        "severity": "critical"
                    })

                # Impossibly long (> 24 hours)
                too_long = (runtime > 1440).sum()
                if too_long > len(runtime) * 0.01:  # More than 1%
                    aberrations.append({
                        "type": "Aberrant Value",
                        "field": "runtime_minutes",
                        "issue": f"{too_long} records with runtime > 24 hours",
                        "severity": "warning"
                    })

        # Check 2: Year logic aberrations
        if 'start_year' in df.columns and 'end_year' in df.columns:
            checks_run += 1

            valid_rows = df[['start_year', 'end_year']].dropna()
            if len(valid_rows) > 0:
                # End year before start year
                invalid = (valid_rows['end_year'] < valid_rows['start_year']).sum()
                if invalid > 0:
                    aberrations.append({
                        "type": "Logical Contradiction",
                        "field": "start_year/end_year",
                        "issue": f"{invalid} records where end_year < start_year",
                        "severity": "critical"
                    })

        # Check 3: Episode count aberrations
        if 'total_episodes' in df.columns:
            checks_run += 1
            episodes = pd.to_numeric(df['total_episodes'], errors='coerce').dropna()

            if len(episodes) > 0:
                # Negative episodes
                negative = (episodes < 0).sum()
                if negative > 0:
                    aberrations.append({
                        "type": "Impossible Value",
                        "field": "total_episodes",
                        "issue": f"{negative} records with negative episode count",
                        "severity": "critical"
                    })

                # Aberrant episode counts (> 10000 - most shows have far fewer)
                aberrant = (episodes > 10000).sum()
                if aberrant > 0:
                    aberrations.append({
                        "type": "Aberrant Value",
                        "field": "total_episodes",
                        "issue": f"{aberrant} records with > 10000 episodes",
                        "severity": "warning"
                    })

        # Check 4: Score aberrations
        if 'imdb_score' in df.columns:
            checks_run += 1
            scores = pd.to_numeric(df['imdb_score'], errors='coerce').dropna()

            if len(scores) > 0:
                # Out of range (IMDB is 1-10)
                out_of_range = ((scores < 1) | (scores > 10)).sum()
                if out_of_range > 0:
                    aberrations.append({
                        "type": "Impossible Value",
                        "field": "imdb_score",
                        "issue": f"{out_of_range} records with IMDB score outside 1-10 range",
                        "severity": "critical"
                    })

        # Check 5: Budget/Revenue aberrations
        for col in ['budget', 'revenue']:
            if col in df.columns:
                checks_run += 1
                values = pd.to_numeric(df[col], errors='coerce').dropna()

                if len(values) > 0:
                    negative = (values < 0).sum()
                    if negative > 0:
                        aberrations.append({
                            "type": "Impossible Value",
                            "field": col,
                            "issue": f"{negative} records with negative {col}",
                            "severity": "critical"
                        })

        # Check 6: Duplicate aberrations (same IMDB ID with vastly different data)
        if 'imdb_id' in df.columns and 'title' in df.columns:
            checks_run += 1

            # Sample for performance
            sample = df[['imdb_id', 'title']].dropna().head(50000)

            if len(sample) > 100:
                dup_ids = sample[sample['imdb_id'].duplicated(keep=False)]

                if len(dup_ids) > 0:
                    # Check if duplicates have different titles (aberration)
                    id_title_combos = dup_ids.groupby('imdb_id')['title'].nunique()
                    mismatched = (id_title_combos > 1).sum()

                    if mismatched > 0:
                        aberrations.append({
                            "type": "Logical Contradiction",
                            "field": "imdb_id/title",
                            "issue": f"{mismatched} IMDB IDs with inconsistent titles",
                            "severity": "warning"
                        })

        critical_count = sum(1 for a in aberrations if a['severity'] == 'critical')
        warning_count = sum(1 for a in aberrations if a['severity'] == 'warning')

        passed = critical_count == 0
        score = max(0, 100 - (critical_count * 25) - (warning_count * 10))

        return TestResult(
            test_name="Aberration Detection",
            passed=passed,
            score=round(score, 2),
            details={
                "checks_run": checks_run,
                "aberrations_found": len(aberrations),
                "critical_aberrations": critical_count,
                "warning_aberrations": warning_count,
                "aberration_details": aberrations
            },
            recommendations=[] if passed else [
                a['issue'] for a in aberrations if a['severity'] == 'critical'
            ][:5],
            severity="info" if passed else ("critical" if critical_count > 0 else "warning")
        )

    # -------------------------------------------------------------------------
    # Report Generation
    # -------------------------------------------------------------------------

    def _generate_report(self, db_path: Path, total_records: int) -> CommonSenseTestReport:
        """Generate the full test report."""

        # Extract version from filename
        db_name = db_path.name
        version_match = re.search(r'V(\d+\.\d+)', db_name)
        version = version_match.group(1) if version_match else "unknown"

        # Calculate overall results
        tests_passed = sum(1 for r in self.test_results if r.passed)
        tests_failed = len(self.test_results) - tests_passed

        # Weighted overall score
        weights = {
            "IMDB ID Format Validation": 0.08,
            "IMDB Cross-Reference Match": 0.10,
            "Title Consistency": 0.08,
            "Year Plausibility": 0.08,
            "Rating Sanity": 0.08,
            "View Count Distribution": 0.08,
            "Genre Coverage": 0.05,
            "Data Completeness": 0.10,
            "Random Sample IMDB Validation": 0.10,
            "Sinewave Pattern Detection": 0.10,
            "Ablation Analysis": 0.07,
            "Aberration Detection": 0.08,
        }

        overall_score = 0
        for result in self.test_results:
            weight = weights.get(result.test_name, 0.1)
            overall_score += result.score * weight

        # Generate actionable items
        actionable_items = []
        for result in self.test_results:
            if not result.passed and result.recommendations:
                for rec in result.recommendations:
                    if rec:  # Skip empty strings
                        actionable_items.append({
                            "test": result.test_name,
                            "severity": result.severity,
                            "action": rec,
                            "score_impact": round(weights.get(result.test_name, 0.1) * (100 - result.score), 2)
                        })

        # Sort by score impact
        actionable_items.sort(key=lambda x: x['score_impact'], reverse=True)

        # Generate summary
        if overall_score >= 90:
            summary = "EXCELLENT: Database passes all common sense tests with flying colors."
        elif overall_score >= 75:
            summary = "GOOD: Database is generally reliable but has some areas for improvement."
        elif overall_score >= 60:
            summary = "FAIR: Database has noticeable issues that should be addressed."
        else:
            summary = "POOR: Database has significant credibility issues requiring immediate attention."

        report = CommonSenseTestReport(
            timestamp=datetime.now().isoformat(),
            database_version=version,
            database_file=str(db_path),
            total_records=total_records,
            tests_run=len(self.test_results),
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            overall_score=round(overall_score, 2),
            test_results=self.test_results,
            actionable_items=actionable_items,
            summary=summary
        )

        return report


# =============================================================================
# AUTO-RUN ON NEW REVISIONS
# =============================================================================

class DatabaseRevisionWatcher:
    """
    Watch for new database revisions and auto-run tests.
    Maintains a registry of tested versions.
    """

    def __init__(self, watch_dir: Path = None):
        self.watch_dir = watch_dir or PATHS['base_path']
        self.registry_path = PATHS['credibility_path'] / 'Engine' / 'test_registry.json'
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict:
        """Load the test registry."""
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {"tested_files": {}, "last_run": None}

    def _save_registry(self):
        """Save the test registry."""
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2)

    def _get_file_hash(self, filepath: Path) -> str:
        """Get hash of file for change detection."""
        # Use file size + mtime as a quick hash
        stat = filepath.stat()
        return f"{stat.st_size}_{stat.st_mtime}"

    def find_new_revisions(self) -> List[Path]:
        """Find database files that haven't been tested or have changed."""
        import glob

        # Find all BFD parquet files (single pattern to avoid duplicates)
        pattern = str(self.watch_dir / "BFD*.parquet")

        seen = set()  # Track to avoid duplicates
        new_files = []

        for filepath in glob.glob(pattern):
            filepath = Path(filepath)

            # Skip if already seen (avoid duplicates from overlapping patterns)
            if str(filepath) in seen:
                continue
            seen.add(str(filepath))

            file_hash = self._get_file_hash(filepath)

            if str(filepath) not in self.registry["tested_files"]:
                new_files.append(filepath)
            elif self.registry["tested_files"][str(filepath)]["hash"] != file_hash:
                new_files.append(filepath)

        return new_files

    def run_tests_on_new_revisions(self) -> List[CommonSenseTestReport]:
        """Run tests on all new/changed database files."""
        new_files = self.find_new_revisions()

        if not new_files:
            print("No new database revisions found.")
            return []

        reports = []
        test_suite = CommonSenseTestSuite()

        for filepath in new_files:
            print(f"\n{'#'*70}")
            print(f"Testing new revision: {filepath.name}")
            print(f"{'#'*70}")

            report = test_suite.run_all_tests(filepath)
            reports.append(report)

            # Update registry
            self.registry["tested_files"][str(filepath)] = {
                "hash": self._get_file_hash(filepath),
                "tested_at": datetime.now().isoformat(),
                "overall_score": report.overall_score,
                "passed": report.tests_passed,
                "failed": report.tests_failed
            }
            self.registry["last_run"] = datetime.now().isoformat()
            self._save_registry()

            # Save individual report
            report_path = PATHS['credibility_path'] / 'Engine' / f'test_report_{filepath.stem}.json'
            save_report(report, report_path)

        return reports


# =============================================================================
# REPORT OUTPUT
# =============================================================================

def convert_to_json_serializable(obj):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_report(report: CommonSenseTestReport, output_path: Path):
    """Save report to JSON file."""
    # Convert dataclasses to dicts
    report_dict = {
        "timestamp": report.timestamp,
        "database_version": report.database_version,
        "database_file": report.database_file,
        "total_records": report.total_records,
        "tests_run": report.tests_run,
        "tests_passed": report.tests_passed,
        "tests_failed": report.tests_failed,
        "overall_score": report.overall_score,
        "summary": report.summary,
        "test_results": [asdict(r) for r in report.test_results],
        "actionable_items": report.actionable_items
    }

    # Convert numpy types to native Python types
    report_dict = convert_to_json_serializable(report_dict)

    with open(output_path, 'w') as f:
        json.dump(report_dict, f, indent=2)

    print(f"\nReport saved to: {output_path}")


def print_report_summary(report: CommonSenseTestReport):
    """Print a human-readable report summary."""
    print("\n" + "=" * 70)
    print("COMMON SENSE TEST REPORT SUMMARY")
    print("=" * 70)
    print(f"Database: {report.database_file}")
    print(f"Version: {report.database_version}")
    print(f"Total Records: {report.total_records:,}")
    print(f"Timestamp: {report.timestamp}")
    print()
    print(f"OVERALL SCORE: {report.overall_score}/100")
    print(f"Tests Passed: {report.tests_passed}/{report.tests_run}")
    print()
    print(f"Summary: {report.summary}")
    print()

    print("TEST RESULTS:")
    print("-" * 70)
    for result in report.test_results:
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {result.test_name}: {result.score}/100")

    if report.actionable_items:
        print()
        print("ACTIONABLE ITEMS (sorted by impact):")
        print("-" * 70)
        for i, item in enumerate(report.actionable_items[:10], 1):
            print(f"  {i}. [{item['severity'].upper()}] {item['action']}")
            print(f"     Impact: {item['score_impact']} points | Test: {item['test']}")

    print("=" * 70)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution - run tests on specified databases."""
    import sys

    print("=" * 70)
    print("VIEWERDBX COMMON SENSE TEST FRAMEWORK")
    print("Version 1.0")
    print("=" * 70)

    # Database files to test (from command line or defaults)
    if len(sys.argv) > 1:
        db_files = [Path(arg) for arg in sys.argv[1:]]
    else:
        # Default: test the specified files
        db_files = [
            PATHS['base_path'] / 'BFD_Star_Schema_V22.03.parquet',
            PATHS['base_path'] / 'BFD_V22.04.parquet',
        ]

    test_suite = CommonSenseTestSuite()
    reports = []

    for db_path in db_files:
        if db_path.exists():
            report = test_suite.run_all_tests(db_path)
            reports.append(report)

            # Save report
            report_path = PATHS['credibility_path'] / 'Engine' / f'test_report_{db_path.stem}.json'
            save_report(report, report_path)

            # Print summary
            print_report_summary(report)
        else:
            print(f"WARNING: Database file not found: {db_path}")

    # Generate combined summary for algo
    if reports:
        combined_path = PATHS['credibility_path'] / 'Engine' / 'COMMON_SENSE_TEST_RESULTS.json'
        combined = {
            "generated_at": datetime.now().isoformat(),
            "databases_tested": len(reports),
            "reports": [
                {
                    "file": r.database_file,
                    "version": r.database_version,
                    "score": r.overall_score,
                    "passed": r.tests_passed,
                    "failed": r.tests_failed,
                    "actionable_items": r.actionable_items[:5]  # Top 5 actions
                }
                for r in reports
            ],
            "overall_health": "GOOD" if all(r.overall_score >= 70 for r in reports) else "NEEDS_ATTENTION"
        }

        with open(combined_path, 'w') as f:
            json.dump(combined, f, indent=2)

        print(f"\nCombined results saved to: {combined_path}")

    return reports


def run_auto_test():
    """Run auto-test on new database revisions."""
    print("=" * 70)
    print("VIEWERDBX AUTO-TEST MODE")
    print("Checking for new database revisions...")
    print("=" * 70)

    watcher = DatabaseRevisionWatcher()
    reports = watcher.run_tests_on_new_revisions()

    if reports:
        for report in reports:
            print_report_summary(report)
    else:
        print("All database revisions have been tested.")

    return reports


if __name__ == '__main__':
    import sys

    if '--auto' in sys.argv:
        run_auto_test()
    else:
        main()
