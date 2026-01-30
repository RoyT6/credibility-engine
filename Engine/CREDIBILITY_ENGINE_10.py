"""
CREDIBILITY ENGINE 10 (CE-10)
MAPIE Signal Engine for External Popularity Validation

This engine creates an external popularity signal that adjusts ViewerDBX
rankings to align with industry-standard sources (IMDB, RT, FlixPatrol).

VERSION: 10.0
CREATED: 2026-01-17
PURPOSE: Fix credibility gap - ViewerDBX vs Industry Sources
"""

import json
import hashlib
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Try GPU first, fallback to pandas
# CRITICAL: CuPy must be initialized BEFORE cuDF (per PERFECT_GPU_TEMPLATE)
try:
    import os
    os.environ['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
    os.environ['NUMBA_CUDA_USE_NVIDIA_BINDING'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['CUDF_SPILL'] = 'on'

    # Initialize CuPy FIRST (THE KEY FIX from PERFECT_GPU_TEMPLATE)
    import cupy as cp
    _ = cp.cuda.Device(0).compute_capability  # Force GPU context

    import cudf as pd
    GPU_ENABLED = True
    print(f"[GPU] CuPy {cp.__version__}, cuDF {pd.__version__}")
except ImportError:
    import pandas as pd
    GPU_ENABLED = False
    print("[CPU] Using pandas (GPU not available)")

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================

def get_paths():
    """Get paths based on environment (Windows vs WSL)."""
    import platform
    if platform.system() == 'Windows':
        base = Path(r'C:\Users\RoyT6\Downloads')
    else:
        base = Path('/mnt/c/Users/RoyT6/Downloads')
    return {
        'base_path': base,
        'credibility_path': base / 'Credibility',
        'mapie_path': base / 'MAPIE',
        'bfd_path': base / 'BFD_V22.03.parquet',
    }

_paths = get_paths()

CONFIG = {
    'version': '10.0',
    'base_path': _paths['base_path'],
    'credibility_path': _paths['credibility_path'],
    'mapie_path': _paths['mapie_path'],
    'bfd_path': _paths['bfd_path'],

    # Weighting for external sources
    'source_weights': {
        'imdb_rating': 0.30,      # IMDB user ratings
        'imdb_popularity': 0.20,  # IMDB page views (inferred from rank)
        'rt_tomatometer': 0.15,   # Rotten Tomatoes critic score
        'rt_audience': 0.15,      # Rotten Tomatoes audience score
        'flixpatrol': 0.20,       # FlixPatrol streaming points
    },

    # Credibility thresholds
    'thresholds': {
        'critical_gap': 0.70,     # > 70% gap = critical
        'warning_gap': 0.40,      # > 40% gap = warning
        'acceptable_gap': 0.20,   # > 20% gap = needs attention
    },

    # Genre correction factors (based on observed bias)
    'genre_corrections': {
        'anime': 0.65,            # Reduce anime by 35%
        'animation': 0.75,        # Reduce animation by 25%
        'korean_drama': 0.80,     # Reduce K-drama by 20%
        'prestige_drama': 1.40,   # Boost prestige by 40%
        'reality': 1.10,          # Boost reality by 10%
        'documentary': 1.15,      # Boost documentary by 15%
    }
}


# =============================================================================
# EXTERNAL DATA LOADERS
# =============================================================================

class ExternalDataLoader:
    """Load and normalize external ranking data."""

    def __init__(self, credibility_path: Path):
        self.path = credibility_path / 'External'
        self.data = {}

    def load_all(self) -> Dict:
        """Load all external data sources."""
        self.data['imdb_tv'] = self._load_json('imdb_top100_tv.json')
        self.data['imdb_movies'] = self._load_json('imdb_top100_movies.json')
        self.data['rt_tv'] = self._load_json('rottentomatoes_top100_tv.json')
        self.data['rt_movies'] = self._load_json('rottentomatoes_top100_movies.json')
        self.data['flixpatrol_tv'] = self._load_json('flixpatrol_top100_tv.json')
        self.data['flixpatrol_movies'] = self._load_json('flixpatrol_top100_movies.json')
        return self.data

    def _load_json(self, filename: str) -> List[Dict]:
        """Load JSON file."""
        filepath = self.path / filename
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def get_title_lookup(self) -> Dict[str, Dict]:
        """Create title-based lookup for all external sources."""
        lookup = {}

        # IMDB TV
        for item in self.data.get('imdb_tv', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['imdb'] = {
                'rank': item['rank'],
                'rating': item.get('rating'),
                'type': 'tv'
            }

        # IMDB Movies
        for item in self.data.get('imdb_movies', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['imdb'] = {
                'rank': item['rank'],
                'rating': item.get('rating'),
                'type': 'movie'
            }

        # RT TV
        for item in self.data.get('rt_tv', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['rt'] = {
                'rank': item['rank'],
                'tomatometer': item.get('tomatometer'),
                'audience': item.get('audience'),
                'type': 'tv'
            }

        # RT Movies
        for item in self.data.get('rt_movies', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['rt'] = {
                'rank': item['rank'],
                'tomatometer': item.get('tomatometer'),
                'audience': item.get('audience'),
                'type': 'movie'
            }

        # FlixPatrol
        for item in self.data.get('flixpatrol_tv', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['flixpatrol'] = {
                'rank': item['rank'],
                'points': item.get('points'),
                'platform': item.get('platform'),
                'type': 'tv'
            }

        for item in self.data.get('flixpatrol_movies', []):
            title_key = self._normalize_title(item['title'])
            if title_key not in lookup:
                lookup[title_key] = {'sources': {}}
            lookup[title_key]['sources']['flixpatrol'] = {
                'rank': item['rank'],
                'points': item.get('points'),
                'platform': item.get('platform'),
                'type': 'movie'
            }

        return lookup

    @staticmethod
    def _normalize_title(title: str) -> str:
        """Normalize title for matching."""
        if not title:
            return ''
        # Remove common suffixes, lowercase, strip punctuation
        title = title.lower()
        title = title.replace("'", "").replace(":", "").replace("-", " ")
        title = title.replace("season", "").replace("s1", "").replace("s2", "")
        title = ' '.join(title.split())
        return title.strip()


# =============================================================================
# CREDIBILITY SIGNAL CALCULATOR
# =============================================================================

class CredibilitySignalEngine:
    """Calculate credibility signals for ViewerDBX titles."""

    def __init__(self, config: Dict):
        self.config = config
        self.external_loader = ExternalDataLoader(config['credibility_path'])
        self.external_data = None
        self.title_lookup = None
        self.signals = {}

    def initialize(self):
        """Load all required data."""
        print("Loading external data sources...")
        self.external_data = self.external_loader.load_all()
        self.title_lookup = self.external_loader.get_title_lookup()
        print(f"  Loaded {len(self.title_lookup)} unique titles from external sources")

    def calculate_credibility_signal(self, title: str, title_type: str,
                                      imdb_score: float = None,
                                      viewerdbx_rank: int = None) -> Dict:
        """
        Calculate credibility signal for a single title.

        Returns:
            Dict with:
            - external_score: 0-100 score based on external presence
            - credibility_multiplier: multiplier to apply to views
            - gap_flag: 'critical', 'warning', 'acceptable', 'good'
            - sources_found: list of sources where title appears
        """
        title_key = ExternalDataLoader._normalize_title(title)

        result = {
            'title': title,
            'external_score': 0,
            'credibility_multiplier': 1.0,
            'gap_flag': 'unknown',
            'sources_found': [],
            'details': {}
        }

        if title_key not in self.title_lookup:
            # Title not found in any external source
            # Apply genre-based correction
            result['gap_flag'] = 'warning'
            result['credibility_multiplier'] = self._get_genre_correction(title)
            return result

        external = self.title_lookup[title_key]
        sources = external.get('sources', {})

        score = 0
        weights = self.config['source_weights']

        # IMDB presence and rating
        if 'imdb' in sources:
            result['sources_found'].append('imdb')
            imdb_data = sources['imdb']

            # Rating score (0-100)
            if imdb_data.get('rating'):
                rating_score = (imdb_data['rating'] / 10) * 100
                score += rating_score * weights['imdb_rating']
                result['details']['imdb_rating'] = imdb_data['rating']

            # Popularity score (inverse rank)
            rank = imdb_data.get('rank', 100)
            popularity_score = max(0, 100 - rank)
            score += popularity_score * weights['imdb_popularity']
            result['details']['imdb_rank'] = rank

        # Rotten Tomatoes
        if 'rt' in sources:
            result['sources_found'].append('rt')
            rt_data = sources['rt']

            if rt_data.get('tomatometer'):
                score += rt_data['tomatometer'] * weights['rt_tomatometer']
                result['details']['rt_tomatometer'] = rt_data['tomatometer']

            if rt_data.get('audience'):
                score += rt_data['audience'] * weights['rt_audience']
                result['details']['rt_audience'] = rt_data['audience']

        # FlixPatrol
        if 'flixpatrol' in sources:
            result['sources_found'].append('flixpatrol')
            fp_data = sources['flixpatrol']

            rank = fp_data.get('rank', 100)
            fp_score = max(0, 100 - rank)
            score += fp_score * weights['flixpatrol']
            result['details']['flixpatrol_rank'] = rank

        result['external_score'] = round(score, 2)

        # Calculate credibility multiplier
        # High external score = boost, low = reduce
        if score >= 70:
            result['credibility_multiplier'] = 1.0 + (score - 70) / 100
            result['gap_flag'] = 'good'
        elif score >= 50:
            result['credibility_multiplier'] = 1.0
            result['gap_flag'] = 'acceptable'
        elif score >= 30:
            result['credibility_multiplier'] = 0.85
            result['gap_flag'] = 'warning'
        else:
            result['credibility_multiplier'] = 0.70
            result['gap_flag'] = 'critical'

        return result

    def _get_genre_correction(self, title: str) -> float:
        """Get genre-based correction factor for titles not in external sources."""
        title_lower = title.lower()

        # Check for anime indicators
        anime_indicators = ['leveling', 'demon slayer', 'jujutsu', 'hero academia',
                          'attack on titan', 'one piece', 'chainsaw', 'kaiju',
                          'dandadan', 'frieren', 'vinland', 'spy x family']
        if any(ind in title_lower for ind in anime_indicators):
            return self.config['genre_corrections']['anime']

        # Check for animation
        animation_indicators = ['animated', 'x-men', 'marvel', 'dc', 'pixar',
                               'dreamworks', 'solar opposites', 'big mouth']
        if any(ind in title_lower for ind in animation_indicators):
            return self.config['genre_corrections']['animation']

        # Korean content
        korean_indicators = ['korean', 'k-drama', 'squid', 'all of us are dead']
        if any(ind in title_lower for ind in korean_indicators):
            return self.config['genre_corrections']['korean_drama']

        return 1.0  # Default: no correction

    def process_viewerdbx_rankings(self, bfd_path: Path) -> pd.DataFrame:
        """Process ViewerDBX BFD and add credibility signals."""
        print(f"\nLoading BFD from {bfd_path}...")

        if GPU_ENABLED:
            import cudf
            bfd = cudf.read_parquet(str(bfd_path))
        else:
            bfd = pd.read_parquet(bfd_path)

        print(f"  Loaded {len(bfd):,} rows")

        # Calculate credibility for each title
        print("Calculating credibility signals...")

        credibility_scores = []
        credibility_multipliers = []
        gap_flags = []
        sources_found = []

        # Process in batches for speed
        titles = bfd['title'].to_pandas() if GPU_ENABLED else bfd['title']
        title_types = bfd['title_type'].to_pandas() if GPU_ENABLED else bfd['title_type']

        for i, (title, ttype) in enumerate(zip(titles, title_types)):
            if i % 50000 == 0:
                print(f"  Processing row {i:,}...")

            signal = self.calculate_credibility_signal(title, ttype)
            credibility_scores.append(signal['external_score'])
            credibility_multipliers.append(signal['credibility_multiplier'])
            gap_flags.append(signal['gap_flag'])
            sources_found.append(','.join(signal['sources_found']))

        # Add columns to BFD
        bfd['credibility_score'] = credibility_scores
        bfd['credibility_multiplier'] = credibility_multipliers
        bfd['credibility_gap_flag'] = gap_flags
        bfd['credibility_sources'] = sources_found

        return bfd

    def generate_report(self, bfd: pd.DataFrame) -> Dict:
        """Generate credibility analysis report."""
        print("\nGenerating credibility report...")

        if GPU_ENABLED:
            gap_counts = bfd['credibility_gap_flag'].value_counts().to_pandas().to_dict()
            avg_score = float(bfd['credibility_score'].mean())
            avg_multiplier = float(bfd['credibility_multiplier'].mean())
        else:
            gap_counts = bfd['credibility_gap_flag'].value_counts().to_dict()
            avg_score = bfd['credibility_score'].mean()
            avg_multiplier = bfd['credibility_multiplier'].mean()

        report = {
            'timestamp': datetime.now().isoformat(),
            'version': self.config['version'],
            'total_titles': len(bfd),
            'average_credibility_score': round(avg_score, 2),
            'average_multiplier': round(avg_multiplier, 4),
            'gap_distribution': gap_counts,
            'critical_count': gap_counts.get('critical', 0),
            'warning_count': gap_counts.get('warning', 0),
            'external_sources_loaded': {
                'imdb_tv': len(self.external_data.get('imdb_tv', [])),
                'imdb_movies': len(self.external_data.get('imdb_movies', [])),
                'rt_tv': len(self.external_data.get('rt_tv', [])),
                'rt_movies': len(self.external_data.get('rt_movies', [])),
                'flixpatrol_tv': len(self.external_data.get('flixpatrol_tv', [])),
                'flixpatrol_movies': len(self.external_data.get('flixpatrol_movies', [])),
            }
        }

        # Calculate credibility health score (0-100)
        good_pct = gap_counts.get('good', 0) / len(bfd) * 100
        acceptable_pct = gap_counts.get('acceptable', 0) / len(bfd) * 100
        warning_pct = gap_counts.get('warning', 0) / len(bfd) * 100
        critical_pct = gap_counts.get('critical', 0) / len(bfd) * 100

        health_score = good_pct * 1.0 + acceptable_pct * 0.7 + warning_pct * 0.3 + critical_pct * 0.0
        report['credibility_health_score'] = round(health_score, 2)

        return report


# =============================================================================
# MAPIE INTEGRATION
# =============================================================================

def create_mapie_signal(credibility_engine: CredibilitySignalEngine) -> Dict:
    """Create MAPIE-compatible signal output."""

    signal = {
        'signal_name': 'CREDIBILITY_EXTERNAL_10',
        'signal_type': 'adjustment_multiplier',
        'version': '10.0',
        'created': datetime.now().isoformat(),
        'description': 'External popularity validation signal for MAPIE',

        # Signal weights for MAPIE integration
        'mapie_weights': {
            'imdb_weight': 0.50,
            'rt_weight': 0.30,
            'flixpatrol_weight': 0.20,
        },

        # Genre correction factors for MAPIE
        'genre_corrections': CONFIG['genre_corrections'],

        # Integration instructions
        'integration': {
            'phase': 'PHASE_5.5',  # After prediction, before country allocation
            'operation': 'multiply',
            'column': 'views_y',
            'output_column': 'views_y_credibility_adjusted',
        }
    }

    return signal


def save_mapie_signal(signal: Dict, mapie_path: Path):
    """Save MAPIE signal configuration."""
    output_path = mapie_path / 'CREDIBILITY_SIGNAL_10.json'
    with open(output_path, 'w') as f:
        json.dump(signal, f, indent=2)
    print(f"MAPIE signal saved to: {output_path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function."""
    print("=" * 70)
    print("CREDIBILITY ENGINE 10 (CE-10)")
    print("MAPIE Signal Engine for External Popularity Validation")
    print("=" * 70)
    print()

    # Initialize engine
    engine = CredibilitySignalEngine(CONFIG)
    engine.initialize()

    # Process BFD
    bfd = engine.process_viewerdbx_rankings(CONFIG['bfd_path'])

    # Generate report
    report = engine.generate_report(bfd)

    # Save report
    report_path = CONFIG['credibility_path'] / 'Engine' / 'CREDIBILITY_REPORT.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")

    # Create and save MAPIE signal
    mapie_signal = create_mapie_signal(engine)
    save_mapie_signal(mapie_signal, CONFIG['mapie_path'])

    # Print summary
    print("\n" + "=" * 70)
    print("CREDIBILITY ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"Total Titles Analyzed: {report['total_titles']:,}")
    print(f"Average Credibility Score: {report['average_credibility_score']}")
    print(f"Average Multiplier: {report['average_multiplier']}")
    print(f"Credibility Health Score: {report['credibility_health_score']}/100")
    print()
    print("Gap Distribution:")
    for flag, count in report['gap_distribution'].items():
        pct = count / report['total_titles'] * 100
        print(f"  {flag}: {count:,} ({pct:.1f}%)")
    print()
    print("MAPIE Integration Ready: CREDIBILITY_SIGNAL_10.json")
    print("=" * 70)

    return report


if __name__ == '__main__':
    main()
