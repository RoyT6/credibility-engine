"""
Split Database Adapter for Credibility Engine
==============================================

Provides compatibility layer to use existing tests with the new V27.72
split database schema. Merges tables as needed for tests that require
combined data.

VERSION: V27.72
CREATED: 2026-01-27
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Union
from dataclasses import dataclass

from db_config import (
    DATABASE_FILES, CURRENT_VERSION, BASE_PATH,
    validate_database_files, is_split_schema
)


@dataclass
class SplitDatabase:
    """Container for split database tables."""
    meta: pd.DataFrame
    ml: pd.DataFrame
    views: pd.DataFrame
    talent: pd.DataFrame
    seasons: pd.DataFrame
    version: str


class SplitDatabaseLoader:
    """Loads and manages split database tables."""

    def __init__(self):
        self.tables: Dict[str, pd.DataFrame] = {}
        self._merged_cache: Optional[pd.DataFrame] = None

    def load_all(self) -> SplitDatabase:
        """Load all database tables."""
        print("Loading split database tables...")

        self.tables['meta'] = pd.read_parquet(DATABASE_FILES['meta'])
        print(f"  META:    {len(self.tables['meta']):,} rows x {len(self.tables['meta'].columns)} cols")

        self.tables['ml'] = pd.read_parquet(DATABASE_FILES['ml'])
        print(f"  ML:      {len(self.tables['ml']):,} rows x {len(self.tables['ml'].columns)} cols")

        self.tables['views'] = pd.read_parquet(DATABASE_FILES['views'])
        print(f"  VIEWS:   {len(self.tables['views']):,} rows x {len(self.tables['views'].columns)} cols")

        self.tables['talent'] = pd.read_parquet(DATABASE_FILES['talent'])
        print(f"  TALENT:  {len(self.tables['talent']):,} rows x {len(self.tables['talent'].columns)} cols")

        self.tables['seasons'] = pd.read_parquet(DATABASE_FILES['seasons'])
        print(f"  SEASONS: {len(self.tables['seasons']):,} rows x {len(self.tables['seasons'].columns)} cols")

        return SplitDatabase(
            meta=self.tables['meta'],
            ml=self.tables['ml'],
            views=self.tables['views'],
            talent=self.tables['talent'],
            seasons=self.tables['seasons'],
            version=CURRENT_VERSION
        )

    def load_table(self, table_name: str) -> pd.DataFrame:
        """Load a single table."""
        if table_name in self.tables:
            return self.tables[table_name]

        if table_name not in DATABASE_FILES:
            raise ValueError(f"Unknown table: {table_name}")

        self.tables[table_name] = pd.read_parquet(DATABASE_FILES[table_name])
        return self.tables[table_name]

    def get_merged(self, tables: List[str] = None, columns: List[str] = None) -> pd.DataFrame:
        """
        Get merged view of specified tables.

        Args:
            tables: List of table names to merge ['meta', 'ml', 'views']
                   If None, merges meta + views (most common use case)
            columns: Specific columns to include (optional, for memory efficiency)

        Returns:
            Merged DataFrame
        """
        if tables is None:
            tables = ['meta', 'views']

        # Ensure tables are loaded
        for t in tables:
            if t not in self.tables:
                self.load_table(t)

        # Start with first table
        result = self.tables[tables[0]]

        # Merge remaining tables
        for t in tables[1:]:
            if t in ['talent', 'seasons']:
                # These have different row counts - skip for standard merge
                continue

            # Only keep columns not already in result (except fc_uid)
            other = self.tables[t]
            new_cols = [c for c in other.columns if c not in result.columns or c == 'fc_uid']
            result = result.merge(other[new_cols], on='fc_uid', how='left')

        # Filter columns if specified
        if columns:
            available = [c for c in columns if c in result.columns]
            result = result[available]

        return result

    def get_for_legacy_tests(self) -> pd.DataFrame:
        """
        Get a merged DataFrame compatible with legacy monolithic tests.
        Merges META + VIEWS tables which contain most test-relevant columns.
        """
        if self._merged_cache is not None:
            return self._merged_cache

        print("Creating merged view for legacy test compatibility...")
        self._merged_cache = self.get_merged(['meta', 'views'])
        print(f"  Merged: {len(self._merged_cache):,} rows x {len(self._merged_cache.columns)} cols")
        return self._merged_cache


def create_virtual_parquet_path() -> Path:
    """
    Create a 'virtual' path that the test suite can use.
    The actual data will be loaded via the adapter.
    """
    return Path(f"VIRTUAL_BFD_V{CURRENT_VERSION}_SPLIT")


class LegacyCompatibilityWrapper:
    """
    Wrapper that makes split database look like a single parquet file
    for legacy test code.
    """

    def __init__(self):
        self.loader = SplitDatabaseLoader()
        self._db: Optional[SplitDatabase] = None
        self._merged: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        """Load and return merged DataFrame for legacy compatibility."""
        if self._db is None:
            self._db = self.loader.load_all()
        if self._merged is None:
            self._merged = self.loader.get_for_legacy_tests()
        return self._merged

    @property
    def meta(self) -> pd.DataFrame:
        if self._db is None:
            self._db = self.loader.load_all()
        return self._db.meta

    @property
    def views(self) -> pd.DataFrame:
        if self._db is None:
            self._db = self.loader.load_all()
        return self._db.views

    @property
    def ml(self) -> pd.DataFrame:
        if self._db is None:
            self._db = self.loader.load_all()
        return self._db.ml

    @property
    def talent(self) -> pd.DataFrame:
        if self._db is None:
            self._db = self.loader.load_all()
        return self._db.talent

    @property
    def seasons(self) -> pd.DataFrame:
        if self._db is None:
            self._db = self.loader.load_all()
        return self._db.seasons


# Monkey-patch pandas.read_parquet for legacy code
_original_read_parquet = pd.read_parquet
_adapter_instance: Optional[LegacyCompatibilityWrapper] = None


def patched_read_parquet(path, *args, **kwargs):
    """
    Patched read_parquet that intercepts calls to virtual split database
    and returns merged data.
    """
    global _adapter_instance

    path_str = str(path)

    # Check if this is a request for the virtual split database
    if 'VIRTUAL_BFD' in path_str and 'SPLIT' in path_str:
        if _adapter_instance is None:
            _adapter_instance = LegacyCompatibilityWrapper()
        return _adapter_instance.load()

    # Check if this looks like a V27.72+ split database request
    if 'BFD_V27.7' in path_str and not any(x in path_str for x in ['META', 'ML', 'VIEWS']):
        print(f"WARNING: Detected request for monolithic V27.7x database.")
        print(f"         The database is now split. Using merged adapter.")
        if _adapter_instance is None:
            _adapter_instance = LegacyCompatibilityWrapper()
        return _adapter_instance.load()

    # Otherwise, use original function
    return _original_read_parquet(path, *args, **kwargs)


def enable_legacy_compatibility():
    """Enable legacy compatibility mode by patching pandas.read_parquet."""
    pd.read_parquet = patched_read_parquet
    print("[SplitDBAdapter] Legacy compatibility mode enabled")


def disable_legacy_compatibility():
    """Restore original pandas.read_parquet."""
    pd.read_parquet = _original_read_parquet
    print("[SplitDBAdapter] Legacy compatibility mode disabled")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_columns_for_test(test_name: str) -> List[str]:
    """Get the columns needed for a specific test."""
    column_requirements = {
        'imdb_id_format': ['imdb_id'],
        'title_consistency': ['title', 'original_title'],
        'year_plausibility': ['start_year', 'end_year'],
        'date_aberration': ['start_year', 'end_year'],
        'genre_coverage': ['genres'],
        'title_type_validation': ['title_type'],
        'fc_uid_format': ['fc_uid'],
        'views_distribution': ['views_estimated', 'flixpatrol_points', 'netflix_views'],
        'rating_sanity': ['imdb_rating', 'tmdb_rating'],
        'imdb_cross_reference': ['imdb_id', 'title', 'start_year'],
    }
    return column_requirements.get(test_name, [])


def get_table_for_test(test_name: str) -> str:
    """Get the primary table needed for a specific test."""
    table_mapping = {
        'imdb_id_format': 'meta',
        'title_consistency': 'meta',
        'year_plausibility': 'meta',
        'date_aberration': 'meta',
        'genre_coverage': 'meta',
        'title_type_validation': 'meta',
        'fc_uid_format': 'meta',
        'views_distribution': 'views',
        'temporal_columns': 'views',
        'country_allocation': 'views',
        'rating_sanity': 'meta',
        'ml_features': 'ml',
    }
    return table_mapping.get(test_name, 'meta')


# =============================================================================
# MAIN - TEST THE ADAPTER
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("SPLIT DATABASE ADAPTER TEST")
    print("=" * 60)

    # Test loading
    loader = SplitDatabaseLoader()
    db = loader.load_all()

    print("\n" + "-" * 40)
    print("Testing merged view...")
    merged = loader.get_for_legacy_tests()
    print(f"Merged columns: {len(merged.columns)}")
    print(f"Sample columns: {list(merged.columns[:10])}")

    print("\n" + "-" * 40)
    print("Testing legacy wrapper...")
    wrapper = LegacyCompatibilityWrapper()
    df = wrapper.load()
    print(f"Wrapper loaded: {len(df):,} rows")

    print("\n" + "=" * 60)
    print("ADAPTER TEST COMPLETE")
    print("=" * 60)
