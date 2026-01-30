"""
FULL VIEWERDBX PIPELINE WITH FEEDBACK INTEGRATION
Runs the complete pipeline from tests to database generation.

Usage:
    python run_full_pipeline.py           # Run full pipeline
    python run_full_pipeline.py --dry-run # Show what would run without executing
    python run_full_pipeline.py --skip-viewerdbx  # Run feedback loop only

VERSION: 1.0
CREATED: 2026-01-19
"""

import sys
import subprocess
import json
from datetime import datetime
from pathlib import Path

# Paths
ENGINE_PATH = Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine')
VIEWERDBX_PATH = Path(r'C:\Users\RoyT6\Downloads\ViewerDBX')
PYTHON_EXE = sys.executable


def run_step(name: str, script: Path, args: list = None, timeout: int = 600, cwd: Path = None) -> bool:
    """Run a pipeline step."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")

    if not script.exists():
        print(f"WARNING: Script not found: {script}")
        return False

    cmd = [PYTHON_EXE, str(script)]
    if args:
        cmd.extend(args)

    working_dir = str(cwd) if cwd else str(script.parent)

    try:
        result = subprocess.run(
            cmd,
            timeout=timeout,
            cwd=working_dir
        )
        success = result.returncode == 0
        print(f"Result: {'SUCCESS' if success else 'FAILED'}")
        return success
    except subprocess.TimeoutExpired:
        print(f"Result: TIMEOUT after {timeout}s")
        return False
    except Exception as e:
        print(f"Result: ERROR - {e}")
        return False


def check_feedback_health() -> dict:
    """Check if feedback says we should proceed."""
    report_path = ENGINE_PATH / 'ALGO_ACTION_REPORT.json'
    if report_path.exists():
        try:
            with open(report_path, 'r') as f:
                report = json.load(f)

            # Calculate weighted health
            scores = report.get('scores', {})
            if scores:
                weighted_sum = 0
                total_weight = 0
                for db_name, score in scores.items():
                    weight = 2.0 if 'V22.04' in db_name else 0.5 if 'Star_Schema' in db_name else 1.0
                    weighted_sum += score * weight
                    total_weight += weight
                health = weighted_sum / total_weight if total_weight > 0 else 0

                return {
                    'health': round(health, 1),
                    'should_proceed': health >= 40,
                    'overall_status': report.get('overall_health', 'UNKNOWN'),
                    'critical_issues': len([a for a in report.get('actionable_items', [])
                                           if a.get('severity') == 'critical'])
                }
        except Exception as e:
            print(f"Error reading feedback: {e}")

    return {'health': None, 'should_proceed': True, 'overall_status': 'NO_DATA', 'critical_issues': 0}


def check_learned_weights() -> dict:
    """Check the learned weights file."""
    weights_path = ENGINE_PATH / 'LEARNED_WEIGHTS.json'
    if weights_path.exists():
        try:
            with open(weights_path, 'r') as f:
                weights = json.load(f)
            return {
                'version': weights.get('version', 'unknown'),
                'last_updated': weights.get('last_updated', 'unknown'),
                'has_feedback_metadata': 'feedback_metadata' in weights,
                'feedback_metadata': weights.get('feedback_metadata', {})
            }
        except Exception as e:
            print(f"Error reading weights: {e}")
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Run full ViewerDBX pipeline with feedback integration')
    parser.add_argument('--dry-run', action='store_true', help='Show steps without executing')
    parser.add_argument('--skip-viewerdbx', action='store_true', help='Skip ViewerDBX engine (feedback loop only)')
    parser.add_argument('--skip-tests', action='store_true', help='Skip Common Sense Tests')
    parser.add_argument('--force', action='store_true', help='Force run even if health is low')
    args = parser.parse_args()

    print("="*70)
    print("VIEWERDBX FULL PIPELINE WITH FEEDBACK INTEGRATION")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*70)

    # Define pipeline steps
    steps = []

    if not args.skip_tests:
        steps.append(("1. Common Sense Tests", ENGINE_PATH / 'auto_test_runner.py', ['--force', '--algo'], 900))

    steps.extend([
        ("2. Credibility Engine", ENGINE_PATH / 'CREDIBILITY_ENGINE_10.py', [], 600),
        ("3. Self-Learning Algorithm", ENGINE_PATH / 'SELF_LEARNING_ALGO.py', [], 600),
    ])

    if not args.skip_viewerdbx:
        steps.append(("4. ViewerDBX Engine", VIEWERDBX_PATH / 'viewerdbx_engine.py', [], 3600))

    if args.dry_run:
        print("\nDRY RUN - Would execute:")
        for name, script, step_args, timeout in steps:
            exists = "EXISTS" if script.exists() else "MISSING"
            print(f"  {name}: {script} [{exists}]")
            if step_args:
                print(f"    Args: {' '.join(step_args)}")
        return

    results = {}
    start_time = datetime.now()

    # Step 1: Run Common Sense Tests (if not skipped)
    if not args.skip_tests:
        name, script, step_args, timeout = steps[0]
        results['tests'] = run_step(name, script, step_args, timeout)

        # Check feedback health before proceeding
        feedback = check_feedback_health()
        print(f"\n{'='*40}")
        print("FEEDBACK HEALTH CHECK")
        print(f"{'='*40}")
        print(f"  Data Quality Score: {feedback['health']}%")
        print(f"  Overall Status: {feedback['overall_status']}")
        print(f"  Critical Issues: {feedback['critical_issues']}")
        print(f"  Proceed: {'YES' if feedback['should_proceed'] else 'NO'}")

        if not feedback['should_proceed'] and not args.force:
            print("\nABORTING: Data quality too low (< 40%).")
            print("Fix issues in ALGO_ACTION_REPORT.json before regenerating databases.")
            print("Use --force to override this check.")
            return

        step_start = 1
    else:
        step_start = 0
        results['tests'] = None

    # Run remaining steps
    for name, script, step_args, timeout in steps[step_start:]:
        if not script.exists():
            print(f"\nWARNING: {script} not found, skipping {name}")
            results[name] = False
            continue

        results[name] = run_step(name, script, step_args, timeout)

        # Stop on failure (except for final ViewerDBX step which we want to attempt)
        if not results[name] and "ViewerDBX" not in name:
            print(f"\nABORTING: {name} failed")
            break

    # Calculate duration
    duration = (datetime.now() - start_time).total_seconds()

    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"Duration: {duration:.1f} seconds")
    print()
    print("Step Results:")
    for step, success in results.items():
        if success is None:
            status = "SKIPPED"
        elif success:
            status = "PASS"
        else:
            status = "FAIL"
        print(f"  {step}: {status}")

    # Check learned weights
    weights_info = check_learned_weights()
    if weights_info:
        print()
        print("Learned Weights Status:")
        print(f"  Version: {weights_info['version']}")
        print(f"  Last Updated: {weights_info['last_updated']}")
        if weights_info['has_feedback_metadata']:
            meta = weights_info['feedback_metadata']
            print(f"  Feedback Applied: YES")
            print(f"    Quality Confidence: {meta.get('data_quality_confidence', 'N/A')}")
            print(f"    Learning Rate Used: {meta.get('effective_learning_rate_used', 'N/A')}")
            if meta.get('sinewave_exclusions'):
                print(f"    Sinewave Exclusions: {meta['sinewave_exclusions']}")
            if meta.get('aberrations_corrected'):
                print(f"    Aberrations Noted: {meta['aberrations_corrected']}")

    # Check for output databases
    if not args.skip_viewerdbx:
        print()
        print("Output Databases:")
        for version in ['23.00', '23.01', '23.02']:
            output_bfd = Path(rf'C:\Users\RoyT6\Downloads\BFD_V{version}.parquet')
            output_star = Path(rf'C:\Users\RoyT6\Downloads\BFD_Star_Schema_V{version}.parquet')

            if output_bfd.exists():
                size_mb = output_bfd.stat().st_size / (1024*1024)
                print(f"  BFD_V{version}.parquet: {size_mb:.1f} MB")

            if output_star.exists():
                size_mb = output_star.stat().st_size / (1024*1024)
                print(f"  BFD_Star_Schema_V{version}.parquet: {size_mb:.1f} MB")

    print()
    print("="*70)


if __name__ == '__main__':
    main()
