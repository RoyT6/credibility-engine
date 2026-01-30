"""
OMDB API Validator for Credibility Tests
=========================================

Uses OMDB API to validate random samples against live IMDB data.
API Key: 2d8b9d62 (Professional tier)

Created: 2026-01-25
"""

import json
import time
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# OMDB API Configuration
OMDB_API_KEY = "2d8b9d62"
OMDB_BASE_URL = "http://www.omdbapi.com/"

# Rate limiting
REQUESTS_PER_SECOND = 10  # Professional tier allows higher rate
REQUEST_DELAY = 0.1  # 100ms between requests


class OMDBValidator:
    """
    Validates BFD records against OMDB API (IMDB data source).
    """

    def __init__(self, api_key: str = OMDB_API_KEY):
        self.api_key = api_key
        self.cache = {}
        self.cache_file = Path(__file__).parent / "omdb_cache.json"
        self._load_cache()

    def _load_cache(self):
        """Load cached responses to reduce API calls."""
        if self.cache_file.exists():
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                self.cache = json.load(f)

    def _save_cache(self):
        """Save cache to disk."""
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.cache, f, indent=2)

    def lookup_imdb_id(self, imdb_id: str) -> Optional[Dict]:
        """
        Look up IMDB ID via OMDB API.

        Returns dict with title, year, type, rating or None if not found.
        """
        if not imdb_id or not imdb_id.startswith('tt'):
            return None

        # Check cache first
        if imdb_id in self.cache:
            return self.cache[imdb_id]

        # Make API request
        try:
            params = {
                'apikey': self.api_key,
                'i': imdb_id,
                'plot': 'short'
            }

            response = requests.get(OMDB_BASE_URL, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if data.get('Response') == 'True':
                result = {
                    'imdb_id': imdb_id,
                    'title': data.get('Title'),
                    'year': data.get('Year'),
                    'type': data.get('Type'),
                    'rating': data.get('imdbRating'),
                    'votes': data.get('imdbVotes'),
                    'genre': data.get('Genre'),
                    'runtime': data.get('Runtime'),
                    'cached_at': datetime.now().isoformat()
                }
                self.cache[imdb_id] = result
                return result
            else:
                # Not found - cache negative result
                self.cache[imdb_id] = None
                return None

        except Exception as e:
            print(f"  OMDB API error for {imdb_id}: {e}")
            return None
        finally:
            time.sleep(REQUEST_DELAY)

    def validate_record(self, db_record: Dict) -> Dict:
        """
        Validate a database record against OMDB.

        Args:
            db_record: Dict with 'imdb_id', 'title', 'start_year' (or 'year')

        Returns:
            Dict with validation results
        """
        imdb_id = db_record.get('imdb_id')
        db_title = db_record.get('title', '')
        db_year = db_record.get('start_year') or db_record.get('year')

        result = {
            'imdb_id': imdb_id,
            'db_title': db_title,
            'db_year': db_year,
            'valid': False,
            'issues': [],
            'omdb_data': None
        }

        if not imdb_id:
            result['issues'].append("No IMDB ID")
            return result

        omdb = self.lookup_imdb_id(imdb_id)

        if not omdb:
            result['issues'].append("Not found in OMDB")
            return result

        result['omdb_data'] = omdb
        result['valid'] = True

        # Check title similarity
        if db_title and omdb.get('title'):
            db_title_lower = str(db_title).lower().strip()
            omdb_title_lower = str(omdb['title']).lower().strip()

            # Check for exact match or containment
            title_match = (
                db_title_lower == omdb_title_lower or
                db_title_lower in omdb_title_lower or
                omdb_title_lower in db_title_lower or
                self._fuzzy_match(db_title_lower, omdb_title_lower)
            )

            if not title_match:
                result['issues'].append(f"Title mismatch: '{db_title}' vs '{omdb['title']}'")

        # Check year (allow 1 year deviation)
        if db_year and omdb.get('year'):
            try:
                # Handle year ranges like "2016-2025"
                omdb_year_str = str(omdb['year'])
                if '-' in omdb_year_str:
                    omdb_year = int(omdb_year_str.split('-')[0])
                else:
                    omdb_year = int(omdb_year_str.replace('–', '-').split('-')[0])

                db_year_int = int(db_year)

                if abs(db_year_int - omdb_year) > 1:
                    result['issues'].append(f"Year mismatch: {db_year} vs {omdb['year']}")
            except (ValueError, TypeError):
                pass

        return result

    def _fuzzy_match(self, s1: str, s2: str, threshold: float = 0.8) -> bool:
        """Simple word overlap fuzzy matching."""
        import re

        def normalize(s):
            s = s.lower()
            s = re.sub(r'[^\w\s]', '', s)
            s = re.sub(r'\s+', ' ', s).strip()
            return s

        n1, n2 = normalize(s1), normalize(s2)

        if n1 == n2:
            return True

        words1 = set(n1.split())
        words2 = set(n2.split())

        if len(words1) == 0 or len(words2) == 0:
            return False

        overlap = len(words1.intersection(words2))
        max_words = max(len(words1), len(words2))

        return overlap / max_words >= threshold

    def validate_sample(self, records: List[Dict], save_cache: bool = True) -> Dict:
        """
        Validate a sample of records.

        Args:
            records: List of dicts with imdb_id, title, start_year
            save_cache: Whether to save cache after validation

        Returns:
            Summary dict with validation stats
        """
        print(f"\nValidating {len(records)} records against OMDB API...")

        results = []
        valid_count = 0
        not_found = 0
        mismatches = []

        for i, record in enumerate(records):
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{len(records)}")

            result = self.validate_record(record)
            results.append(result)

            if result['omdb_data'] is None:
                not_found += 1
            elif not result['issues']:
                valid_count += 1
            else:
                mismatches.append(result)

        if save_cache:
            self._save_cache()

        match_rate = valid_count / len(records) if records else 0

        summary = {
            'total_validated': len(records),
            'valid_matches': valid_count,
            'not_found_in_omdb': not_found,
            'mismatches': len(mismatches),
            'match_rate': round(match_rate, 4),
            'score': round(match_rate * 100, 2),
            'passed': match_rate >= 0.8,
            'mismatch_examples': mismatches[:5],
            'timestamp': datetime.now().isoformat()
        }

        print(f"\nValidation Results:")
        print(f"  Valid matches: {valid_count}/{len(records)} ({match_rate*100:.1f}%)")
        print(f"  Not found in OMDB: {not_found}")
        print(f"  Title/Year mismatches: {len(mismatches)}")
        print(f"  Score: {summary['score']}/100")
        print(f"  Status: {'PASS' if summary['passed'] else 'FAIL'}")

        return summary


def build_expanded_reference(sample_size: int = 500) -> Dict:
    """
    Build expanded IMDB reference file using OMDB API.
    Fetches top titles from BFD database.
    """
    import pandas as pd

    base_path = Path(r'C:\Users\RoyT6\Downloads')
    bfd_path = base_path / 'BFD_V27.54.parquet'

    print(f"Loading BFD from {bfd_path}...")
    df = pd.read_parquet(bfd_path)

    # Get titles with highest views_computed (most popular)
    if 'views_computed' in df.columns:
        df_with_views = df[df['views_computed'] > 0].copy()
        df_sorted = df_with_views.nlargest(sample_size, 'views_computed')
    else:
        df_sorted = df.head(sample_size)

    print(f"Fetching OMDB data for top {len(df_sorted)} titles...")

    validator = OMDBValidator()

    movies = []
    tv_shows = []

    for idx, row in df_sorted.iterrows():
        imdb_id = row.get('imdb_id')
        if not imdb_id or pd.isna(imdb_id):
            continue

        # Strip season suffix for lookup (tt1234567_s1 -> tt1234567)
        base_imdb_id = str(imdb_id).split('_')[0] if '_' in str(imdb_id) else str(imdb_id)

        omdb = validator.lookup_imdb_id(base_imdb_id)
        if omdb:
            entry = {
                'imdb_id': base_imdb_id,
                'title': omdb.get('title'),
                'year': omdb.get('year'),
                'rating': omdb.get('rating')
            }

            if omdb.get('type') == 'series':
                tv_shows.append(entry)
            else:
                movies.append(entry)

    # Save expanded reference files
    external_path = Path(__file__).parent.parent / 'External'

    movies_file = external_path / 'imdb_expanded_movies.json'
    tv_file = external_path / 'imdb_expanded_tv.json'

    with open(movies_file, 'w', encoding='utf-8') as f:
        json.dump(movies, f, indent=2)
    print(f"Saved {len(movies)} movies to {movies_file}")

    with open(tv_file, 'w', encoding='utf-8') as f:
        json.dump(tv_shows, f, indent=2)
    print(f"Saved {len(tv_shows)} TV shows to {tv_file}")

    validator._save_cache()

    return {
        'movies': len(movies),
        'tv_shows': len(tv_shows),
        'total': len(movies) + len(tv_shows)
    }


if __name__ == '__main__':
    import pandas as pd

    # Test validation on random sample from BFD
    base_path = Path(r'C:\Users\RoyT6\Downloads')
    bfd_path = base_path / 'BFD_V27.54.parquet'

    print("=" * 70)
    print("OMDB API VALIDATION TEST")
    print("=" * 70)

    print(f"\nLoading BFD from {bfd_path}...")
    df = pd.read_parquet(bfd_path)

    # Get random sample with IMDB IDs
    df_with_imdb = df[df['imdb_id'].notna()].copy()
    sample = df_with_imdb.sample(n=100, random_state=42)

    # Convert to list of dicts
    records = []
    for idx, row in sample.iterrows():
        records.append({
            'imdb_id': row['imdb_id'],
            'title': row.get('title'),
            'start_year': row.get('start_year')
        })

    # Validate
    validator = OMDBValidator()
    summary = validator.validate_sample(records)

    # Save results
    output_path = Path(__file__).parent / 'omdb_validation_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")
