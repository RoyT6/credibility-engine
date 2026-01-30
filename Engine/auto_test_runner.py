"""
ViewerDBX Auto-Test Runner
==========================

Automatically detects new database revisions and runs Common Sense Tests.

This script can be:
1. Run manually to check for new revisions
2. Set up as a scheduled task (Windows Task Scheduler)
3. Integrated with CI/CD pipelines
4. Called by other processes when new databases are created

USAGE:
    python auto_test_runner.py           # Check and test new revisions
    python auto_test_runner.py --watch   # Continuous watch mode (polls every 5 min)
    python auto_test_runner.py --force   # Re-test all databases regardless of cache

VERSION: 1.0
CREATED: 2026-01-19
"""

import sys
import time
import json
import hashlib
from datetime import datetime
from pathlib import Path

# Import the test suite
from common_sense_test import (
    CommonSenseTestSuite,
    DatabaseRevisionWatcher,
    save_report,
    print_report_summary,
    PATHS
)


def check_for_new_revisions():
    """Check for new database revisions and test them."""
    print("=" * 70)
    print("VIEWERDBX AUTO-TEST RUNNER")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)
    print()

    watcher = DatabaseRevisionWatcher()
    new_files = watcher.find_new_revisions()

    if not new_files:
        print("No new database revisions detected.")
        print("All databases are up-to-date with testing.")
        return []

    print(f"Found {len(new_files)} new/changed database(s) to test:")
    for f in new_files:
        print(f"  - {f.name}")
    print()

    reports = watcher.run_tests_on_new_revisions()

    if reports:
        print("\n" + "=" * 70)
        print("AUTO-TEST SUMMARY")
        print("=" * 70)
        for report in reports:
            status = "PASS" if report.overall_score >= 70 else "NEEDS_WORK"
            print(f"  [{status}] {Path(report.database_file).name}: {report.overall_score}/100")

        # Generate alert if any database fails
        failed = [r for r in reports if r.overall_score < 70]
        if failed:
            print()
            print("ALERT: The following databases need attention:")
            for r in failed:
                print(f"  - {Path(r.database_file).name} (Score: {r.overall_score}/100)")
                for item in r.actionable_items[:3]:
                    print(f"    * [{item['severity'].upper()}] {item['action']}")

    return reports


def watch_mode(interval_minutes=5):
    """Continuous watch mode - polls for new revisions."""
    print("=" * 70)
    print("VIEWERDBX AUTO-TEST RUNNER - WATCH MODE")
    print(f"Polling interval: {interval_minutes} minutes")
    print("Press Ctrl+C to stop")
    print("=" * 70)
    print()

    try:
        while True:
            check_for_new_revisions()
            print(f"\nNext check in {interval_minutes} minutes...")
            print("-" * 70)
            time.sleep(interval_minutes * 60)
    except KeyboardInterrupt:
        print("\nWatch mode stopped.")


def force_test_all():
    """Force re-test all databases regardless of cache."""
    print("=" * 70)
    print("VIEWERDBX AUTO-TEST RUNNER - FORCE MODE")
    print("Re-testing all databases regardless of cache...")
    print("=" * 70)
    print()

    return check_for_new_revisions()


def run_test_for_algo():
    """
    Run test and generate actionable report for the algo.

    This function is designed to be called by the CREDIBILITY_ENGINE
    or other algo components after a new database revision is created.

    Returns:
        dict: A dictionary containing:
            - success (bool): Whether tests ran successfully
            - databases_tested (int): Number of databases tested
            - overall_health (str): GOOD or NEEDS_ATTENTION
            - actionable_items (list): Top actionable items for algo to address
    """
    reports = check_for_new_revisions()

    if not reports:
        return {
            "success": True,
            "databases_tested": 0,
            "overall_health": "NO_NEW_DATA",
            "actionable_items": [],
            "message": "No new databases to test"
        }

    # Aggregate results
    all_actionable = []
    for report in reports:
        for item in report.actionable_items:
            item['database'] = Path(report.database_file).name
            all_actionable.append(item)

    # Sort by impact
    all_actionable.sort(key=lambda x: x.get('score_impact', 0), reverse=True)

    overall_health = "GOOD" if all(r.overall_score >= 70 for r in reports) else "NEEDS_ATTENTION"

    result = {
        "success": True,
        "databases_tested": len(reports),
        "overall_health": overall_health,
        "scores": {Path(r.database_file).name: r.overall_score for r in reports},
        "actionable_items": all_actionable[:10],  # Top 10 actions
        "generated_at": datetime.now().isoformat()
    }

    # Save the algo report
    algo_report_path = PATHS['credibility_path'] / 'Engine' / 'ALGO_ACTION_REPORT.json'
    with open(algo_report_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nAlgo action report saved to: {algo_report_path}")

    return result


def main():
    """Main entry point."""
    args = sys.argv[1:]

    if '--watch' in args:
        interval = 5  # default 5 minutes
        for arg in args:
            if arg.startswith('--interval='):
                interval = int(arg.split('=')[1])
        watch_mode(interval)

    elif '--force' in args:
        # Force clear the registry first
        registry_path = PATHS['credibility_path'] / 'Engine' / 'test_registry.json'
        if registry_path.exists():
            registry_path.unlink()
            print("Cleared test registry cache.")

        # Then run in algo mode or regular mode
        if '--algo' in args:
            result = run_test_for_algo()
            print(f"\nAlgo Integration Result: {result['overall_health']}")
        else:
            check_for_new_revisions()

    elif '--algo' in args:
        # Special mode for algo integration
        result = run_test_for_algo()
        print(f"\nAlgo Integration Result: {result['overall_health']}")

    else:
        check_for_new_revisions()


if __name__ == '__main__':
    main()
