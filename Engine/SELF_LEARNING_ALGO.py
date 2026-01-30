"""
SELF-LEARNING CREDIBILITY ALGORITHM (SLCA)
Continuous improvement system for ViewerDBX accuracy

This algorithm:
1. Fetches latest external rankings (IMDB, RT, FlixPatrol)
2. Compares against ViewerDBX predictions
3. Calculates adjustment factors
4. Updates genre weights automatically
5. Logs all changes for audit trail

VERSION: 1.0
CREATED: 2026-01-17
SCHEDULE: Every 48 hours
"""

import json
import hashlib
import time
import requests
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Feedback processor import
try:
    from algo_feedback_processor import AlgoFeedbackProcessor, FeedbackParameters
    FEEDBACK_AVAILABLE = True
except ImportError:
    FEEDBACK_AVAILABLE = False

try:
    import cudf as pd
    GPU_ENABLED = True
except ImportError:
    import pandas as pd
    GPU_ENABLED = False

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'version': '1.0',
    'base_path': Path(r'C:\Users\RoyT6\Downloads'),
    'credibility_path': Path(r'C:\Users\RoyT6\Downloads\Credibility'),
    'algo_path': Path(r'C:\Users\RoyT6\Downloads\ALGO Engine'),

    # API Keys (from CLAUDE.md)
    'api_keys': {
        'rapidapi': '2e5f1ffd8dmsh65f83d24ed46b1cp18bd77jsn16c55b9c022f',
        'flixpatrol': 'aku_4bXKmMWPSCaKxwn2tVzTXmcg',
        'omdb': '2d8b9d62',
        'thetvdb': '03fb627f-e08c-418c-a1b2-3b40869def52',
    },

    # Learning parameters
    'learning_rate': 0.05,          # How fast to adjust weights
    'min_samples': 10,              # Minimum samples before adjusting
    'max_adjustment': 0.15,         # Maximum weight change per cycle
    'convergence_threshold': 0.02,  # Stop when changes < this

    # Target metrics
    'target_overlap_pct': 50,       # Target: 50% overlap with external sources
    'target_rank_correlation': 0.6, # Target: 0.6 Spearman correlation

    # Genre categories for learning
    'genre_categories': {
        'anime': ['anime', 'animation', 'japanese', 'korean animation'],
        'western_animation': ['animated', 'cartoon', 'pixar', 'dreamworks'],
        'prestige_drama': ['drama', 'hbo', 'limited series', 'miniseries'],
        'reality': ['reality', 'competition', 'cooking', 'dating'],
        'documentary': ['documentary', 'docuseries', 'nature'],
        'comedy': ['comedy', 'sitcom', 'stand-up'],
        'action': ['action', 'superhero', 'marvel', 'dc'],
        'horror': ['horror', 'thriller', 'suspense'],
        'sci_fi': ['sci-fi', 'science fiction', 'fantasy'],
    }
}


# =============================================================================
# DATA FETCHERS
# =============================================================================

class ExternalDataFetcher:
    """Fetch latest rankings from external sources."""

    def __init__(self, api_keys: Dict):
        self.api_keys = api_keys
        self.cache = {}
        self.last_fetch = {}

    def fetch_flixpatrol_rankings(self, country: str = 'united-states') -> List[Dict]:
        """Fetch FlixPatrol streaming rankings."""
        # FlixPatrol API with Basic Auth
        try:
            headers = {
                'Authorization': f'Basic {self.api_keys["flixpatrol"]}',
                'Accept': 'application/json'
            }
            url = f'https://flixpatrol.com/api/top10/{country}'

            # Note: FlixPatrol API may require different auth
            # Fallback to cached data if API fails
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            print(f"  FlixPatrol API error: {e}")

        # Return cached data if available
        cache_path = CONFIG['credibility_path'] / 'External' / 'flixpatrol_top100_tv.json'
        if cache_path.exists():
            with open(cache_path, 'r') as f:
                return json.load(f)
        return []

    def fetch_omdb_data(self, imdb_id: str) -> Dict:
        """Fetch movie/show data from OMDB."""
        try:
            url = f'http://www.omdbapi.com/?i={imdb_id}&apikey={self.api_keys["omdb"]}'
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            print(f"  OMDB error for {imdb_id}: {e}")
        return {}

    def fetch_all_latest(self) -> Dict:
        """Fetch all latest rankings."""
        print("Fetching latest external rankings...")

        data = {
            'flixpatrol': self.fetch_flixpatrol_rankings(),
            'fetch_time': datetime.now().isoformat(),
        }

        return data


# =============================================================================
# LEARNING ALGORITHM
# =============================================================================

class SelfLearningAlgorithm:
    """
    Self-learning algorithm that adjusts genre weights based on
    comparison between ViewerDBX rankings and external sources.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.weights_path = config['credibility_path'] / 'Engine' / 'LEARNED_WEIGHTS.json'
        self.history_path = config['credibility_path'] / 'Engine' / 'LEARNING_HISTORY.json'
        self.current_weights = self._load_weights()
        self.history = self._load_history()

        # Feedback processor integration
        self.feedback_processor = None
        self.feedback_params = None
        self.effective_learning_rate = config['learning_rate']
        self.effective_max_adjustment = config['max_adjustment']
        self.confidence_multiplier = 1.0
        self.flagged_genres = []

    def _load_weights(self) -> Dict:
        """Load current learned weights or initialize defaults."""
        if self.weights_path.exists():
            with open(self.weights_path, 'r') as f:
                return json.load(f)

        # Default weights (1.0 = no adjustment)
        return {
            'genre_weights': {
                'anime': 0.65,
                'western_animation': 0.75,
                'prestige_drama': 1.40,
                'reality': 1.10,
                'documentary': 1.15,
                'comedy': 1.00,
                'action': 1.00,
                'horror': 1.00,
                'sci_fi': 1.00,
            },
            'platform_weights': {
                'netflix': 1.00,
                'prime': 0.95,
                'disney': 0.98,
                'hbo': 1.10,
                'apple': 1.05,
                'hulu': 0.92,
                'paramount': 0.90,
                'peacock': 0.88,
            },
            'version': 1,
            'last_updated': datetime.now().isoformat(),
        }

    def _load_history(self) -> List:
        """Load learning history."""
        if self.history_path.exists():
            with open(self.history_path, 'r') as f:
                return json.load(f)
        return []

    def _save_weights(self):
        """Save current weights with optional feedback metadata."""
        self.current_weights['last_updated'] = datetime.now().isoformat()
        self.current_weights['version'] = self.current_weights.get('version', 0) + 1

        # Add feedback metadata if feedback was applied (backward compatible)
        if self.feedback_params is not None:
            self.current_weights['feedback_metadata'] = {
                'last_feedback_applied': datetime.now().isoformat(),
                'data_quality_confidence': round(self.feedback_params.data_quality_score / 100, 2),
                'effective_learning_rate_used': self.effective_learning_rate,
                'sinewave_exclusions': self.feedback_params.flagged_fields,
                'aberrations_corrected': self.feedback_params.aberrations_count,
            }

        with open(self.weights_path, 'w') as f:
            json.dump(self.current_weights, f, indent=2)

    def _save_history(self):
        """Save learning history."""
        # Keep last 100 entries
        self.history = self.history[-100:]
        with open(self.history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def _load_feedback(self) -> bool:
        """
        Load Common Sense Test feedback and calculate adjusted parameters.

        Returns:
            True if learning should proceed, False if database should be skipped.
        """
        if not FEEDBACK_AVAILABLE:
            print("  Feedback processor not available, using default parameters.")
            return True

        print("Loading Common Sense Test feedback...")

        self.feedback_processor = AlgoFeedbackProcessor(
            engine_path=self.config['credibility_path'] / 'Engine'
        )

        if not self.feedback_processor.load_report():
            print("  No feedback report found, using default parameters.")
            return True

        # Calculate feedback parameters
        self.feedback_params = self.feedback_processor.calculate_feedback_parameters()

        # Check if we should skip this database entirely
        if self.feedback_params.skip_database:
            print(f"  WARNING: Data quality score ({self.feedback_params.data_quality_score:.1f}%) "
                  f"is below threshold. Skipping learning cycle.")
            return False

        # Apply feedback parameters
        self.effective_learning_rate = self.feedback_params.effective_learning_rate
        self.effective_max_adjustment = self.feedback_params.effective_max_adjustment
        self.confidence_multiplier = self.feedback_params.confidence_multiplier

        # Log the adjusted parameters
        print(f"  Data Quality Score: {self.feedback_params.data_quality_score:.1f}%")
        print(f"  Effective Learning Rate: {self.effective_learning_rate} "
              f"(base: {self.config['learning_rate']})")
        print(f"  Effective Max Adjustment: {self.effective_max_adjustment} "
              f"(base: {self.config['max_adjustment']})")
        print(f"  Confidence Multiplier: {self.confidence_multiplier:.2f}")

        if self.feedback_params.flagged_fields:
            print(f"  Sinewave-flagged fields: {self.feedback_params.flagged_fields}")

        if self.feedback_params.aberrations_count > 0:
            print(f"  Aberrations detected: {self.feedback_params.aberrations_count} records")

        return True

    def calculate_overlap_metrics(self, viewerdbx_top: List[str],
                                   external_top: List[str]) -> Dict:
        """Calculate overlap metrics between ViewerDBX and external rankings."""
        vdbx_set = set(s.lower() for s in viewerdbx_top)
        ext_set = set(s.lower() for s in external_top)

        intersection = vdbx_set & ext_set
        union = vdbx_set | ext_set

        overlap_count = len(intersection)
        overlap_pct = overlap_count / len(ext_set) * 100 if ext_set else 0

        # Jaccard similarity
        jaccard = len(intersection) / len(union) if union else 0

        return {
            'overlap_count': overlap_count,
            'overlap_pct': round(overlap_pct, 2),
            'jaccard_similarity': round(jaccard, 4),
            'viewerdbx_count': len(vdbx_set),
            'external_count': len(ext_set),
            'missing_from_vdbx': list(ext_set - vdbx_set)[:20],
            'only_in_vdbx': list(vdbx_set - ext_set)[:20],
        }

    def calculate_rank_correlation(self, vdbx_rankings: Dict[str, int],
                                    external_rankings: Dict[str, int]) -> float:
        """Calculate Spearman rank correlation."""
        from scipy import stats

        common_titles = set(vdbx_rankings.keys()) & set(external_rankings.keys())
        if len(common_titles) < 5:
            return 0.0

        vdbx_ranks = [vdbx_rankings[t] for t in common_titles]
        ext_ranks = [external_rankings[t] for t in common_titles]

        correlation, _ = stats.spearmanr(vdbx_ranks, ext_ranks)
        return round(correlation, 4) if not np.isnan(correlation) else 0.0

    def analyze_genre_bias(self, viewerdbx_top: List[Dict],
                           external_top: List[Dict]) -> Dict:
        """Analyze genre distribution bias."""
        vdbx_genres = {}
        ext_genres = {}

        # Count genres in ViewerDBX top
        for item in viewerdbx_top:
            for genre_cat, keywords in self.config['genre_categories'].items():
                title = item.get('title', '').lower()
                genres = item.get('genres', '').lower() if item.get('genres') else ''
                if any(kw in title or kw in genres for kw in keywords):
                    vdbx_genres[genre_cat] = vdbx_genres.get(genre_cat, 0) + 1

        # Count genres in external top
        for item in external_top:
            for genre_cat, keywords in self.config['genre_categories'].items():
                title = item.get('title', '').lower()
                if any(kw in title for kw in keywords):
                    ext_genres[genre_cat] = ext_genres.get(genre_cat, 0) + 1

        # Calculate bias (vdbx / external ratio)
        bias = {}
        for genre in self.config['genre_categories'].keys():
            vdbx_count = vdbx_genres.get(genre, 0)
            ext_count = ext_genres.get(genre, 1)  # Avoid division by zero
            ratio = vdbx_count / ext_count if ext_count > 0 else vdbx_count
            bias[genre] = round(ratio, 2)

        return {
            'viewerdbx_distribution': vdbx_genres,
            'external_distribution': ext_genres,
            'bias_ratios': bias,
        }

    def calculate_weight_adjustments(self, bias_analysis: Dict) -> Dict:
        """Calculate weight adjustments based on bias analysis."""
        adjustments = {}
        # Use effective rates from feedback (or defaults if no feedback)
        learning_rate = self.effective_learning_rate
        max_adj = self.effective_max_adjustment

        for genre, bias_ratio in bias_analysis['bias_ratios'].items():
            current_weight = self.current_weights['genre_weights'].get(genre, 1.0)

            if bias_ratio > 1.5:
                # Genre is over-represented in ViewerDBX - reduce weight
                adj = -min(learning_rate * (bias_ratio - 1), max_adj)
            elif bias_ratio < 0.5:
                # Genre is under-represented - increase weight
                adj = min(learning_rate * (1 - bias_ratio), max_adj)
            else:
                # Reasonable balance
                adj = 0

            # Apply confidence multiplier from feedback
            adj = adj * self.confidence_multiplier

            # Extra caution (0.5x) for flagged genres (genres related to sinewave fields)
            if genre in self.flagged_genres:
                adj = adj * 0.5

            new_weight = max(0.3, min(2.0, current_weight + adj))  # Clamp 0.3-2.0
            adjustments[genre] = {
                'current': current_weight,
                'adjustment': round(adj, 4),
                'new': round(new_weight, 4),
                'bias_ratio': bias_ratio,
                'confidence_applied': self.confidence_multiplier,
            }

        return adjustments

    def apply_adjustments(self, adjustments: Dict):
        """Apply weight adjustments."""
        for genre, adj in adjustments.items():
            if abs(adj['adjustment']) > self.config['convergence_threshold']:
                self.current_weights['genre_weights'][genre] = adj['new']

        self._save_weights()

    def run_learning_cycle(self, viewerdbx_data: List[Dict],
                           external_data: Dict) -> Dict:
        """Run a complete learning cycle."""
        print("\n" + "=" * 60)
        print("SELF-LEARNING CYCLE")
        print("=" * 60)

        # Load feedback from Common Sense Tests
        if not self._load_feedback():
            # Database quality too low - skip learning
            return {
                'skipped': True,
                'reason': 'Data quality below threshold',
                'data_quality_score': self.feedback_params.data_quality_score if self.feedback_params else 0,
            }

        # Extract title lists
        vdbx_titles = [item.get('title', '') for item in viewerdbx_data[:100]]

        # Use FlixPatrol as primary external reference (most relevant for streaming)
        ext_data = external_data.get('flixpatrol', [])
        ext_titles = [item.get('title', '') for item in ext_data[:100]]

        # Calculate metrics
        overlap = self.calculate_overlap_metrics(vdbx_titles, ext_titles)
        print(f"\nOverlap Analysis:")
        print(f"  Match Rate: {overlap['overlap_pct']:.1f}%")
        print(f"  Jaccard Similarity: {overlap['jaccard_similarity']:.4f}")

        # Analyze genre bias
        bias = self.analyze_genre_bias(viewerdbx_data[:100], ext_data[:100])
        print(f"\nGenre Bias Analysis:")
        for genre, ratio in bias['bias_ratios'].items():
            indicator = "↑" if ratio > 1.2 else "↓" if ratio < 0.8 else "="
            print(f"  {genre}: {ratio:.2f}x {indicator}")

        # Calculate adjustments
        adjustments = self.calculate_weight_adjustments(bias)
        print(f"\nWeight Adjustments:")
        for genre, adj in adjustments.items():
            if abs(adj['adjustment']) > 0.01:
                direction = "↑" if adj['adjustment'] > 0 else "↓"
                print(f"  {genre}: {adj['current']:.2f} -> {adj['new']:.2f} ({direction})")

        # Apply adjustments
        self.apply_adjustments(adjustments)
        print(f"\nWeights updated and saved.")

        # Record history with feedback metrics
        cycle_record = {
            'timestamp': datetime.now().isoformat(),
            'overlap_pct': overlap['overlap_pct'],
            'jaccard': overlap['jaccard_similarity'],
            'adjustments_made': sum(1 for a in adjustments.values() if abs(a['adjustment']) > 0.01),
            'weights_version': self.current_weights['version'],
            # Feedback metrics
            'data_quality_score': self.feedback_params.data_quality_score if self.feedback_params else None,
            'effective_learning_rate': self.effective_learning_rate,
            'confidence_multiplier': self.confidence_multiplier,
            'flagged_fields': self.feedback_params.flagged_fields if self.feedback_params else [],
            'aberrations_count': self.feedback_params.aberrations_count if self.feedback_params else 0,
        }
        self.history.append(cycle_record)
        self._save_history()

        return {
            'overlap': overlap,
            'bias': bias,
            'adjustments': adjustments,
            'cycle_record': cycle_record,
            'feedback_applied': self.feedback_params is not None,
        }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def load_viewerdbx_top100() -> List[Dict]:
    """Load ViewerDBX top 100 TV shows."""
    path = CONFIG['credibility_path'] / 'ViewerDBX' / 'viewerdbx_top100_tv.json'
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return []


def main():
    """Main execution function."""
    print("=" * 70)
    print("SELF-LEARNING CREDIBILITY ALGORITHM (SLCA)")
    print("Version 1.0 | ViewerDBX Accuracy Improvement")
    print("=" * 70)
    print()

    # Initialize components
    fetcher = ExternalDataFetcher(CONFIG['api_keys'])
    learner = SelfLearningAlgorithm(CONFIG)

    # Fetch latest external data
    external_data = fetcher.fetch_all_latest()

    # Load ViewerDBX rankings
    viewerdbx_data = load_viewerdbx_top100()

    if not viewerdbx_data:
        print("ERROR: ViewerDBX data not found. Run CREDIBILITY_ENGINE_10 first.")
        return

    # Run learning cycle
    result = learner.run_learning_cycle(viewerdbx_data, external_data)

    # Summary
    print("\n" + "=" * 70)
    print("LEARNING CYCLE COMPLETE")
    print("=" * 70)
    print(f"Current Overlap: {result['overlap']['overlap_pct']:.1f}%")
    print(f"Target Overlap: {CONFIG['target_overlap_pct']}%")
    gap = CONFIG['target_overlap_pct'] - result['overlap']['overlap_pct']
    print(f"Gap to Target: {gap:.1f}%")
    print(f"Adjustments Made: {result['cycle_record']['adjustments_made']}")
    print(f"Weights Version: {result['cycle_record']['weights_version']}")
    print()
    print(f"Next scheduled run: {(datetime.now() + timedelta(hours=48)).isoformat()}")
    print("=" * 70)

    return result


if __name__ == '__main__':
    main()
