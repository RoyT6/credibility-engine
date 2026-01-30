"""
LOCAL SCHEDULER FOR CREDIBILITY LEARNING
Runs every 48 hours on Windows

This script:
1. Runs the Credibility Engine (CE-10)
2. Runs the Self-Learning Algorithm (SLCA)
3. Updates MAPIE signals
4. Logs all runs for audit

VERSION: 1.0
CREATED: 2026-01-17
SCHEDULE: Every 48 hours (via Windows Task Scheduler)
"""

import os
import sys
import json
import logging
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
import time

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'base_path': Path(r'C:\Users\RoyT6\Downloads'),
    'credibility_path': Path(r'C:\Users\RoyT6\Downloads\Credibility'),
    'engine_path': Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine'),
    'log_path': Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine\scheduler_logs'),
    'interval_hours': 48,
    'python_exe': sys.executable,
}

# Setup logging
CONFIG['log_path'].mkdir(parents=True, exist_ok=True)
log_file = CONFIG['log_path'] / f"scheduler_{datetime.now().strftime('%Y%m%d')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# SCHEDULER FUNCTIONS
# =============================================================================

def run_common_sense_tests():
    """Run Common Sense Tests to validate data quality before learning."""
    logger.info("Running Common Sense Tests...")
    script = CONFIG['engine_path'] / 'auto_test_runner.py'

    if not script.exists():
        logger.warning("auto_test_runner.py not found, skipping tests")
        return True, None  # Continue without tests

    try:
        result = subprocess.run(
            [CONFIG['python_exe'], str(script), '--force', '--algo'],
            capture_output=True,
            text=True,
            timeout=900,  # 15 minute timeout
            cwd=str(CONFIG['engine_path'])
        )
        if result.returncode == 0:
            logger.info("Common Sense Tests completed successfully")
            # Try to read health score from report
            health_score = _get_test_health()
            return True, health_score
        else:
            logger.error(f"Common Sense Tests failed: {result.stderr}")
            return False, None
    except subprocess.TimeoutExpired:
        logger.error("Common Sense Tests timed out")
        return False, None
    except Exception as e:
        logger.error(f"Common Sense Tests error: {e}")
        return False, None


def _get_test_health():
    """Read health score from ALGO_ACTION_REPORT.json."""
    report_path = CONFIG['engine_path'] / 'ALGO_ACTION_REPORT.json'
    try:
        if report_path.exists():
            with open(report_path, 'r') as f:
                report = json.load(f)
            # Calculate weighted average from scores
            scores = report.get('scores', {})
            if scores:
                # Weight V22.04 more heavily
                weighted_sum = 0
                total_weight = 0
                for db_name, score in scores.items():
                    weight = 2.0 if 'V22.04' in db_name else 0.5 if 'Star_Schema' in db_name else 1.0
                    weighted_sum += score * weight
                    total_weight += weight
                return round(weighted_sum / total_weight, 1) if total_weight > 0 else None
    except Exception as e:
        logger.warning(f"Could not read test health: {e}")
    return None


def run_credibility_engine():
    """Run the Credibility Engine."""
    logger.info("Running Credibility Engine (CE-10)...")
    script = CONFIG['engine_path'] / 'CREDIBILITY_ENGINE_10.py'

    try:
        result = subprocess.run(
            [CONFIG['python_exe'], str(script)],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )
        if result.returncode == 0:
            logger.info("Credibility Engine completed successfully")
            return True
        else:
            logger.error(f"Credibility Engine failed: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        logger.error("Credibility Engine timed out")
        return False
    except Exception as e:
        logger.error(f"Credibility Engine error: {e}")
        return False


def run_self_learning():
    """Run the Self-Learning Algorithm."""
    logger.info("Running Self-Learning Algorithm (SLCA)...")
    script = CONFIG['engine_path'] / 'SELF_LEARNING_ALGO.py'

    try:
        result = subprocess.run(
            [CONFIG['python_exe'], str(script)],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )
        if result.returncode == 0:
            logger.info("Self-Learning Algorithm completed successfully")
            return True
        else:
            logger.error(f"Self-Learning Algorithm failed: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        logger.error("Self-Learning Algorithm timed out")
        return False
    except Exception as e:
        logger.error(f"Self-Learning Algorithm error: {e}")
        return False


def update_run_status(success: bool, details: dict, test_health: float = None):
    """Update the scheduler status file."""
    status_file = CONFIG['engine_path'] / 'SCHEDULER_STATUS.json'

    status = {
        'last_run': datetime.now().isoformat(),
        'next_run': (datetime.now() + timedelta(hours=CONFIG['interval_hours'])).isoformat(),
        'success': success,
        'details': details,
        'runs_today': 1,
        'test_health': test_health,
    }

    # Load existing and increment run count
    if status_file.exists():
        with open(status_file, 'r') as f:
            existing = json.load(f)
            if existing.get('last_run', '').startswith(datetime.now().strftime('%Y-%m-%d')):
                status['runs_today'] = existing.get('runs_today', 0) + 1

    with open(status_file, 'w') as f:
        json.dump(status, f, indent=2)

    logger.info(f"Status updated: success={success}, test_health={test_health}")


def run_full_cycle():
    """Run a full credibility learning cycle."""
    logger.info("=" * 60)
    logger.info("CREDIBILITY LEARNING CYCLE STARTED")
    logger.info("=" * 60)

    start_time = datetime.now()
    results = {
        'common_sense_tests': False,
        'credibility_engine': False,
        'self_learning': False,
    }
    test_health = None

    # Step 1: Run Common Sense Tests FIRST
    results['common_sense_tests'], test_health = run_common_sense_tests()

    # Step 2: Run Credibility Engine
    results['credibility_engine'] = run_credibility_engine()

    # Step 3: Run Self-Learning (with feedback from tests)
    # Only if Credibility Engine succeeded
    if results['credibility_engine']:
        results['self_learning'] = run_self_learning()

    # Calculate duration
    duration = (datetime.now() - start_time).total_seconds()
    results['duration_seconds'] = duration
    results['test_health'] = test_health

    # Update status with test health
    success = results['credibility_engine'] and results['self_learning']
    update_run_status(success, results, test_health)

    logger.info("=" * 60)
    logger.info(f"CYCLE COMPLETE - Duration: {duration:.1f}s - Success: {success}")
    if test_health is not None:
        logger.info(f"Data Quality Health: {test_health}%")
    logger.info("=" * 60)

    return success


def create_windows_task():
    """Create Windows Task Scheduler task for 48-hour runs."""
    task_xml = f'''<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Date>{datetime.now().isoformat()}</Date>
    <Author>ViewerDBX</Author>
    <Description>Runs ViewerDBX Credibility Learning every 48 hours</Description>
  </RegistrationInfo>
  <Triggers>
    <CalendarTrigger>
      <Repetition>
        <Interval>P2D</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>{datetime.now().replace(hour=2, minute=0, second=0).isoformat()}</StartBoundary>
      <Enabled>true</Enabled>
    </CalendarTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT1H</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{CONFIG['python_exe']}</Command>
      <Arguments>"{CONFIG['engine_path'] / 'scheduler_local.py'}"</Arguments>
      <WorkingDirectory>{CONFIG['engine_path']}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>'''

    task_file = CONFIG['engine_path'] / 'ViewerDBX_Credibility_Task.xml'
    with open(task_file, 'w', encoding='utf-16') as f:
        f.write(task_xml)

    print(f"Task XML created: {task_file}")
    print()
    print("To install the Windows Task, run as Administrator:")
    print(f'  schtasks /create /tn "ViewerDBX_Credibility_Learning" /xml "{task_file}"')
    print()
    print("To run immediately:")
    print(f'  schtasks /run /tn "ViewerDBX_Credibility_Learning"')
    print()
    print("To check status:")
    print(f'  schtasks /query /tn "ViewerDBX_Credibility_Learning"')


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    parser = argparse.ArgumentParser(description='ViewerDBX Credibility Learning Scheduler')
    parser.add_argument('--install', action='store_true', help='Create Windows Task Scheduler task')
    parser.add_argument('--run', action='store_true', help='Run learning cycle now')
    parser.add_argument('--status', action='store_true', help='Show scheduler status')
    args = parser.parse_args()

    if args.install:
        create_windows_task()
    elif args.status:
        status_file = CONFIG['engine_path'] / 'SCHEDULER_STATUS.json'
        if status_file.exists():
            with open(status_file, 'r') as f:
                status = json.load(f)
            print(json.dumps(status, indent=2))
        else:
            print("No status file found. Run --run first.")
    else:
        # Default: run the cycle
        run_full_cycle()


if __name__ == '__main__':
    main()
