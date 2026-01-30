"""
ALGO FEEDBACK PROCESSOR
Bridges Common Sense Tests with Self-Learning Algorithm

This module:
1. Loads ALGO_ACTION_REPORT.json from Common Sense Tests
2. Calculates adjusted learning parameters based on data quality
3. Provides feedback to SELF_LEARNING_ALGO.py

VERSION: 1.0
CREATED: 2026-01-19
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class FeedbackParameters:
    """Parameters calculated from test feedback for learning algorithm."""
    effective_learning_rate: float = 0.05      # 0.02-0.05 based on health
    effective_max_adjustment: float = 0.15     # 0.05-0.15 based on health
    confidence_multiplier: float = 1.0         # 0.5-1.0 based on critical issues
    flagged_fields: List[str] = field(default_factory=list)   # Fields with sinewave patterns
    flagged_genres: List[str] = field(default_factory=list)   # Genres in critical actions
    skip_database: bool = False                # True if health < 40
    data_quality_score: float = 100.0          # Weighted average health score
    critical_issue_count: int = 0              # Number of critical issues
    aberrations_count: int = 0                 # Records with aberrations


class AlgoFeedbackProcessor:
    """
    Processes Common Sense Test results and generates feedback parameters
    for the Self-Learning Algorithm.
    """

    def __init__(self, engine_path: Optional[Path] = None):
        if engine_path is None:
            engine_path = Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine')
        self.engine_path = engine_path
        self.report_path = engine_path / 'ALGO_ACTION_REPORT.json'
        self.report_data: Optional[Dict] = None

    def load_report(self) -> bool:
        """
        Load the ALGO_ACTION_REPORT.json file.

        Returns:
            True if report loaded successfully, False otherwise.
        """
        if not self.report_path.exists():
            print(f"  Warning: ALGO_ACTION_REPORT.json not found at {self.report_path}")
            return False

        try:
            with open(self.report_path, 'r') as f:
                self.report_data = json.load(f)
            return True
        except json.JSONDecodeError as e:
            print(f"  Error parsing ALGO_ACTION_REPORT.json: {e}")
            return False
        except Exception as e:
            print(f"  Error loading report: {e}")
            return False

    def _calculate_weighted_health(self) -> float:
        """Calculate weighted average health score from all databases."""
        if not self.report_data or 'scores' not in self.report_data:
            return 100.0

        scores = self.report_data['scores']
        if not scores:
            return 100.0

        # Weight newer databases more heavily (assume V22.04 > V22.03)
        weights = {}
        for db_name in scores.keys():
            if 'V22.04' in db_name:
                weights[db_name] = 2.0  # Primary database
            elif 'Star_Schema' in db_name:
                weights[db_name] = 0.5  # Schema database (less critical for learning)
            else:
                weights[db_name] = 1.0

        weighted_sum = sum(scores[db] * weights[db] for db in scores.keys())
        total_weight = sum(weights.values())

        return weighted_sum / total_weight if total_weight > 0 else 100.0

    def _count_critical_issues(self) -> int:
        """Count critical severity issues from actionable items."""
        if not self.report_data or 'actionable_items' not in self.report_data:
            return 0

        return sum(
            1 for item in self.report_data['actionable_items']
            if item.get('severity') == 'critical'
        )

    def get_sinewave_fields(self) -> List[str]:
        """
        Extract fields flagged for sinewave patterns.

        Returns:
            List of field names with detected sinewave patterns.
        """
        if not self.report_data or 'actionable_items' not in self.report_data:
            return []

        flagged = []
        for item in self.report_data['actionable_items']:
            if item.get('test') == 'Sinewave Pattern Detection':
                action = item.get('action', '')
                # Parse fields from action string like "Suspicious periodic patterns found in: ['imdb_vote_count']"
                if 'patterns found in:' in action:
                    try:
                        # Extract the list portion
                        start = action.find('[')
                        end = action.find(']') + 1
                        if start != -1 and end > start:
                            fields_str = action[start:end]
                            fields = eval(fields_str)  # Safe: we control the report format
                            flagged.extend(fields)
                    except:
                        pass

        return list(set(flagged))

    def get_aberration_corrections(self) -> List[Dict]:
        """
        Get aberration details for logging and correction tracking.

        Returns:
            List of aberration records with details.
        """
        if not self.report_data or 'actionable_items' not in self.report_data:
            return []

        aberrations = []
        for item in self.report_data['actionable_items']:
            if item.get('test') == 'Aberration Detection':
                action = item.get('action', '')
                # Parse count from action like "1769 records where end_year < start_year"
                count = 0
                if 'records where' in action:
                    try:
                        count = int(action.split()[0])
                    except:
                        pass

                aberrations.append({
                    'database': item.get('database', 'unknown'),
                    'count': count,
                    'description': action,
                    'severity': item.get('severity', 'unknown'),
                })

        return aberrations

    def calculate_feedback_parameters(self) -> FeedbackParameters:
        """
        Calculate feedback parameters based on test results.

        Parameter Rules:
        - Health >= 80: learning_rate = 0.05 (normal)
        - Health 60-80: learning_rate = 0.03 (cautious)
        - Health 40-60: learning_rate = 0.02 (conservative)
        - Health < 40: skip_database = True (don't learn from bad data)
        - Each critical action: confidence -= 0.1

        Returns:
            FeedbackParameters with calculated values.
        """
        params = FeedbackParameters()

        if not self.report_data:
            # No report available - use defaults
            return params

        # Calculate weighted health score
        health = self._calculate_weighted_health()
        params.data_quality_score = round(health, 2)

        # Determine learning rate based on health
        if health >= 80:
            params.effective_learning_rate = 0.05
            params.effective_max_adjustment = 0.15
        elif health >= 60:
            params.effective_learning_rate = 0.03
            params.effective_max_adjustment = 0.10
        elif health >= 40:
            params.effective_learning_rate = 0.02
            params.effective_max_adjustment = 0.05
        else:
            params.skip_database = True
            params.effective_learning_rate = 0.0
            params.effective_max_adjustment = 0.0

        # Count critical issues and adjust confidence
        critical_count = self._count_critical_issues()
        params.critical_issue_count = critical_count

        # Each critical issue reduces confidence by 0.1, minimum 0.5
        confidence_reduction = min(critical_count * 0.1, 0.5)
        params.confidence_multiplier = max(0.5, 1.0 - confidence_reduction)

        # Get flagged fields (sinewave patterns)
        params.flagged_fields = self.get_sinewave_fields()

        # Get aberration count
        aberrations = self.get_aberration_corrections()
        params.aberrations_count = sum(a.get('count', 0) for a in aberrations)

        return params

    def get_feedback_summary(self) -> Dict:
        """
        Get a summary of feedback for logging purposes.

        Returns:
            Dictionary with feedback summary information.
        """
        params = self.calculate_feedback_parameters()

        return {
            'timestamp': datetime.now().isoformat(),
            'report_loaded': self.report_data is not None,
            'data_quality_score': params.data_quality_score,
            'effective_learning_rate': params.effective_learning_rate,
            'effective_max_adjustment': params.effective_max_adjustment,
            'confidence_multiplier': params.confidence_multiplier,
            'skip_database': params.skip_database,
            'flagged_fields': params.flagged_fields,
            'critical_issues': params.critical_issue_count,
            'aberrations_count': params.aberrations_count,
            'overall_health': self.report_data.get('overall_health', 'UNKNOWN') if self.report_data else 'NO_DATA',
        }


def main():
    """Standalone testing of feedback processor."""
    print("=" * 60)
    print("ALGO FEEDBACK PROCESSOR - TEST RUN")
    print("=" * 60)

    processor = AlgoFeedbackProcessor()

    if processor.load_report():
        print("\nReport loaded successfully.")

        params = processor.calculate_feedback_parameters()
        print(f"\nFeedback Parameters:")
        print(f"  Data Quality Score: {params.data_quality_score:.1f}%")
        print(f"  Effective Learning Rate: {params.effective_learning_rate}")
        print(f"  Effective Max Adjustment: {params.effective_max_adjustment}")
        print(f"  Confidence Multiplier: {params.confidence_multiplier}")
        print(f"  Skip Database: {params.skip_database}")
        print(f"  Flagged Fields: {params.flagged_fields}")
        print(f"  Critical Issues: {params.critical_issue_count}")
        print(f"  Aberrations Count: {params.aberrations_count}")

        print(f"\nSinewave Fields: {processor.get_sinewave_fields()}")
        print(f"Aberrations: {processor.get_aberration_corrections()}")
    else:
        print("\nFailed to load report.")


if __name__ == '__main__':
    main()
