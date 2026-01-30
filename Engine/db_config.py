"""
Database Configuration for Credibility Engine
==============================================

Centralized configuration for all BFD database paths.
Supports both monolithic (pre-V27.72) and split (V27.72+) schemas.

VERSION: V27.72
UPDATED: 2026-01-27
"""

from pathlib import Path
import platform

# =============================================================================
# BASE PATHS
# =============================================================================

def get_base_path() -> Path:
    """Get base path based on platform."""
    if platform.system() == 'Windows':
        return Path(r'C:\Users\RoyT6\Downloads')
    else:
        return Path('/mnt/c/Users/RoyT6/Downloads')

BASE_PATH = get_base_path()
CREDIBILITY_PATH = BASE_PATH / 'Credibility'
ENGINE_PATH = CREDIBILITY_PATH / 'Engine'
EXTERNAL_PATH = CREDIBILITY_PATH / 'External'
VIEWERDBX_PATH = CREDIBILITY_PATH / 'ViewerDBX'

# =============================================================================
# DATABASE VERSION
# =============================================================================

CURRENT_VERSION = "27.73"
CURRENT_VERSION_META = "27.73"  # META updated with film end_year fix
CURRENT_VERSION_ML = "27.72"   # ML remains at 27.72
CURRENT_VERSION_TALENT = "27.66"

# =============================================================================
# V27.73 SPLIT DATABASE SCHEMA (Updated with Netflix Views)
# =============================================================================

# The database is now split into 5 files for efficiency:
# - META: Core metadata (title, imdb_id, genres, etc.) - V27.72
# - ML: Machine learning features (lag/roll features) - V27.72
# - VIEWS: Engagement data (views by country/period) - V27.73 (Netflix updated)
# - CREATIVE_TALENT: Cast and crew - V27.66
# - SEASON_AGGREGATES: Season-level data - V27.66

DATABASE_FILES = {
    # Primary tables
    'meta': BASE_PATH / f'BFD_META_V{CURRENT_VERSION_META}.parquet',
    'ml': BASE_PATH / f'BFD_ML_V{CURRENT_VERSION_ML}.parquet',
    'views': BASE_PATH / f'BFD_VIEWS_V{CURRENT_VERSION}.parquet',

    # Supporting tables (V27.66)
    'talent': BASE_PATH / f'CREATIVE_TALENT_V{CURRENT_VERSION_TALENT}.parquet',
    'seasons': BASE_PATH / f'SEASON_AGGREGATES_V{CURRENT_VERSION_TALENT}.parquet',
}

# Join keys for merging tables
JOIN_KEYS = {
    'primary': 'fc_uid',          # Primary key across META, ML, VIEWS
    'seasons': 'fc_uid',          # Links to main tables
    'talent': 'fc_uid',           # Links to main tables
}

# =============================================================================
# COLUMN MAPPINGS BY TABLE
# =============================================================================

# Which columns are in which table (for test routing)
TABLE_COLUMNS = {
    'meta': [
        'fc_uid', 'tmdb_id', 'imdb_id', 'thetvdb_id', 'trakt_id',
        'title', 'original_title', 'title_type', 'season_number', 'max_seasons',
        'season_episodes', 'total_episodes', 'start_year', 'end_year',
        'premiere_date', 'finale_date', 'runtime_minutes', 'genres',
        'is_adult', 'status', 'overview', 'tagline', 'keywords',
        'production_companies', 'production_countries', 'spoken_languages',
        'budget', 'revenue', 'homepage', 'poster_path', 'backdrop_path',
    ],
    'ml': [
        'fc_uid',
        # Lag features (tmdb_id, thetvdb_id, trakt_id, etc.)
        # Roll features
        # Derived ML features
    ],
    'views': [
        'fc_uid', 'flixpatrol_id', 'netflix_hours_viewed', 'netflix_views',
        'nielsen_viewers_millions', 'flixpatrol_points', 'parrot_demand_expressions',
        'views_estimated',
        # Country-specific: views_h1_2023_us, views_h2_2024_gb, etc.
    ],
    'talent': ['fc_uid', 'title', 'role', 'name', 'billing_order', 'credit_type', 'source'],
    'seasons': ['show_imdb_id', 'season_number', 'season_premiere_year', 'fc_uid'],
}

# =============================================================================
# TEST REQUIREMENTS BY TABLE
# =============================================================================

# Which tests apply to which tables
TEST_TABLE_MAPPING = {
    # Tests that use META table
    'imdb_id_format': 'meta',
    'title_consistency': 'meta',
    'year_plausibility': 'meta',
    'genre_coverage': 'meta',
    'title_type_validation': 'meta',
    'fc_uid_format': 'meta',
    'date_aberration': 'meta',

    # Tests that use VIEWS table
    'views_distribution': 'views',
    'temporal_columns': 'views',
    'country_allocation': 'views',
    'flixpatrol_merge': 'views',

    # Tests that use ML table
    'ml_features': 'ml',

    # Tests that require merged data
    'imdb_cross_reference': ['meta', 'views'],  # Need title + views
    'rating_sanity': 'meta',
    'data_completeness': 'all',
    'row_count': 'meta',  # Use meta as reference
}

# =============================================================================
# LEGACY SUPPORT
# =============================================================================

# For backwards compatibility with monolithic databases
LEGACY_DATABASE_PATH = BASE_PATH / 'BFD_V27.54.parquet'

def is_split_schema() -> bool:
    """Check if we're using split schema (V27.72+) or monolithic."""
    return DATABASE_FILES['meta'].exists()

def get_legacy_path(version: str = None) -> Path:
    """Get path to legacy monolithic database."""
    if version:
        return BASE_PATH / f'BFD_V{version}.parquet'
    return LEGACY_DATABASE_PATH

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_all_paths() -> dict:
    """Return all configured paths."""
    return {
        'base': BASE_PATH,
        'credibility': CREDIBILITY_PATH,
        'engine': ENGINE_PATH,
        'external': EXTERNAL_PATH,
        'viewerdbx': VIEWERDBX_PATH,
        'databases': DATABASE_FILES,
    }

def validate_database_files() -> dict:
    """Check which database files exist."""
    status = {}
    for name, path in DATABASE_FILES.items():
        status[name] = {
            'path': str(path),
            'exists': path.exists(),
            'size_mb': path.stat().st_size / (1024**2) if path.exists() else 0,
        }
    return status

def get_total_database_size() -> float:
    """Get total size of all database files in MB."""
    total = 0
    for path in DATABASE_FILES.values():
        if path.exists():
            total += path.stat().st_size / (1024**2)
    return total

# =============================================================================
# PRINT CONFIG (for debugging)
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("CREDIBILITY ENGINE - DATABASE CONFIGURATION")
    print("=" * 60)
    print(f"\nVersion: V{CURRENT_VERSION}")
    print(f"Schema: {'Split (V27.72+)' if is_split_schema() else 'Monolithic (Legacy)'}")
    print(f"\nBase Path: {BASE_PATH}")

    print("\n" + "-" * 40)
    print("DATABASE FILES:")
    print("-" * 40)

    status = validate_database_files()
    for name, info in status.items():
        exists = "OK" if info['exists'] else "MISSING"
        size = f"{info['size_mb']:.1f} MB" if info['exists'] else "N/A"
        print(f"  {name.upper():12} [{exists}] {size:>10}")

    print(f"\nTotal Size: {get_total_database_size():.1f} MB")
    print("=" * 60)
