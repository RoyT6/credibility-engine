# ViewerDBX Feedback Integration - Complete Instructions for Claude Code

## Mission

Integrate the Common Sense Test feedback loop into the ViewerDBX algorithm so that:
1. Test results influence learning parameters
2. The system produces new BFD_V23.xx databases with quality-aware adjustments
3. The 48-hour scheduler runs the full pipeline automatically

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        VIEWERDBX FEEDBACK PIPELINE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  INPUT DATABASES                                                            │
│  ├── BFD_V22.04.parquet (765K titles, 1712 columns)                        │
│  └── BFD_Star_Schema_V22.03.parquet (182M rows)                            │
│                                                                             │
│                              ▼                                              │
│                                                                             │
│  STEP 1: COMMON SENSE TESTS (auto_test_runner.py --algo)                   │
│  ├── Validates data quality                                                 │
│  ├── Detects sinewave patterns (fake data)                                 │
│  ├── Finds aberrations (end_year < start_year)                             │
│  └── Outputs: ALGO_ACTION_REPORT.json                                      │
│                                                                             │
│                              ▼                                              │
│                                                                             │
│  STEP 2: FEEDBACK PROCESSOR (algo_feedback_processor.py)                   │
│  ├── Reads ALGO_ACTION_REPORT.json                                         │
│  ├── Calculates FeedbackParameters:                                        │
│  │   ├── effective_learning_rate (0.02-0.05)                               │
│  │   ├── effective_max_adjustment (0.05-0.15)                              │
│  │   ├── confidence_multiplier (0.5-1.0)                                   │
│  │   ├── flagged_fields (sinewave detected)                                │
│  │   └── skip_database (if health < 40%)                                   │
│  └── Passes parameters to SELF_LEARNING_ALGO.py                            │
│                                                                             │
│                              ▼                                              │
│                                                                             │
│  STEP 3: CREDIBILITY ENGINE (CREDIBILITY_ENGINE_10.py)                     │
│  ├── Validates against IMDB Top 100                                        │
│  ├── Validates against Rotten Tomatoes Top 100                             │
│  ├── Validates against FlixPatrol Top 100                                  │
│  └── Outputs: ViewerDBX/viewerdbx_top100_tv.json                           │
│                                                                             │
│                              ▼                                              │
│                                                                             │
│  STEP 4: SELF-LEARNING ALGORITHM (SELF_LEARNING_ALGO.py)                   │
│  ├── Loads feedback parameters from Step 2                                 │
│  ├── Applies confidence-adjusted learning rates                            │
│  ├── Updates genre weights with caution for flagged fields                 │
│  └── Outputs: LEARNED_WEIGHTS.json (with feedback_metadata)                │
│                                                                             │
│                              ▼                                              │
│                                                                             │
│  STEP 5: VIEWERDBX ENGINE (viewerdbx_engine.py)                            │
│  ├── Loads LEARNED_WEIGHTS.json                                            │
│  ├── Applies genre correction factors                                      │
│  ├── Runs GPU ensemble (XGBoost + CatBoost + cuML RF)                      │
│  └── Outputs: BFD_V23.00.parquet + Star Schema                             │
│                                                                             │
│  OUTPUT DATABASES                                                           │
│  ├── BFD_V23.00.parquet (with views_computed)                              │
│  └── BFD_Star_Schema_V23.00.parquet                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Files Already Implemented

These files have been created/modified and are ready:

| File | Status | Location |
|------|--------|----------|
| `algo_feedback_processor.py` | CREATED | `Credibility/Engine/` |
| `SELF_LEARNING_ALGO.py` | MODIFIED | `Credibility/Engine/` |
| `scheduler_local.py` | MODIFIED | `Credibility/Engine/` |

---

## Remaining Integration Tasks

### Task 1: Connect LEARNED_WEIGHTS.json to ViewerDBX Engine

**File to modify:** `C:\Users\RoyT6\Downloads\ViewerDBX\viewerdbx_engine.py`

**What to do:**
1. Add method to load LEARNED_WEIGHTS.json
2. Apply genre weights from learned weights to predictions
3. Apply platform weights to view allocation
4. Log feedback_metadata in output reports

**Implementation:**

```python
# Add after imports section
LEARNED_WEIGHTS_PATH = Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine\LEARNED_WEIGHTS.json')

# Add method to ViewerDBXEngine class
def _load_learned_weights(self) -> Dict:
    """Load learned weights from Credibility Engine."""
    if LEARNED_WEIGHTS_PATH.exists():
        with open(LEARNED_WEIGHTS_PATH, 'r') as f:
            weights = json.load(f)
        print(f"Loaded learned weights v{weights.get('version', 'unknown')}")
        if 'feedback_metadata' in weights:
            meta = weights['feedback_metadata']
            print(f"  Data quality confidence: {meta.get('data_quality_confidence', 'N/A')}")
            print(f"  Learning rate used: {meta.get('effective_learning_rate_used', 'N/A')}")
        return weights
    return None

# Modify the prediction section to apply genre weights
def _apply_genre_weights(self, df: cudf.DataFrame, predictions: cudf.Series) -> cudf.Series:
    """Apply learned genre weights to predictions."""
    weights = self._load_learned_weights()
    if weights is None:
        return predictions

    genre_weights = weights.get('genre_weights', {})
    adjusted = predictions.copy()

    for genre, weight in genre_weights.items():
        # Find rows matching this genre
        if 'genres' in df.columns:
            mask = df['genres'].str.contains(genre, case=False, na=False)
            adjusted[mask] = adjusted[mask] * weight

    return adjusted
```

---

### Task 2: Modify ViewerDBX to Output V23.00 Databases

**File to modify:** `C:\Users\RoyT6\Downloads\ViewerDBX\viewerdbx_engine.py`

**What to do:**
1. Increment output version to V23.00
2. Include feedback_metadata in output parquet metadata
3. Generate both BFD and Star Schema outputs

**Implementation:**

```python
# Update output paths
OUTPUT_VERSION = '23.00'
OUTPUT_BFD_PATH = Path(f'C:/Users/RoyT6/Downloads/BFD_V{OUTPUT_VERSION}.parquet')
OUTPUT_STAR_SCHEMA_PATH = Path(f'C:/Users/RoyT6/Downloads/BFD_Star_Schema_V{OUTPUT_VERSION}.parquet')

# Add to the output generation section
def generate_output_databases(self, df: cudf.DataFrame) -> Tuple[Path, Path]:
    """Generate output BFD and Star Schema databases."""

    # Add version metadata
    metadata = {
        'version': OUTPUT_VERSION,
        'generated_at': datetime.now().isoformat(),
        'algo_version': '95.4',
    }

    # Include feedback metadata if available
    weights = self._load_learned_weights()
    if weights and 'feedback_metadata' in weights:
        metadata['feedback_applied'] = weights['feedback_metadata']

    # Export BFD
    df.to_parquet(str(OUTPUT_BFD_PATH))
    print(f"Generated: {OUTPUT_BFD_PATH}")

    # Generate Star Schema (title_id, platform, country, views)
    star_schema = self._generate_star_schema(df)
    star_schema.to_parquet(str(OUTPUT_STAR_SCHEMA_PATH))
    print(f"Generated: {OUTPUT_STAR_SCHEMA_PATH}")

    return OUTPUT_BFD_PATH, OUTPUT_STAR_SCHEMA_PATH
```

---

### Task 3: Add Full Pipeline Execution Script

**Create new file:** `C:\Users\RoyT6\Downloads\Credibility\Engine\run_full_pipeline.py`

```python
"""
FULL VIEWERDBX PIPELINE WITH FEEDBACK INTEGRATION
Runs the complete pipeline from tests to database generation.

Usage:
    python run_full_pipeline.py           # Run full pipeline
    python run_full_pipeline.py --dry-run # Show what would run without executing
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

def run_step(name: str, script: Path, args: list = None, timeout: int = 600) -> bool:
    """Run a pipeline step."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}")

    cmd = [PYTHON_EXE, str(script)]
    if args:
        cmd.extend(args)

    try:
        result = subprocess.run(
            cmd,
            timeout=timeout,
            cwd=str(script.parent)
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
                'overall_status': report.get('overall_health', 'UNKNOWN')
            }

    return {'health': None, 'should_proceed': True, 'overall_status': 'NO_DATA'}


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Run full ViewerDBX pipeline')
    parser.add_argument('--dry-run', action='store_true', help='Show steps without executing')
    args = parser.parse_args()

    print("="*70)
    print("VIEWERDBX FULL PIPELINE WITH FEEDBACK INTEGRATION")
    print(f"Started: {datetime.now().isoformat()}")
    print("="*70)

    steps = [
        ("1. Common Sense Tests", ENGINE_PATH / 'auto_test_runner.py', ['--force', '--algo'], 900),
        ("2. Credibility Engine", ENGINE_PATH / 'CREDIBILITY_ENGINE_10.py', [], 600),
        ("3. Self-Learning Algorithm", ENGINE_PATH / 'SELF_LEARNING_ALGO.py', [], 600),
        ("4. ViewerDBX Engine", VIEWERDBX_PATH / 'viewerdbx_engine.py', [], 3600),
    ]

    if args.dry_run:
        print("\nDRY RUN - Would execute:")
        for name, script, step_args, timeout in steps:
            print(f"  {name}: {script} {' '.join(step_args)}")
        return

    results = {}

    # Step 1: Run Common Sense Tests
    name, script, step_args, timeout = steps[0]
    results['tests'] = run_step(name, script, step_args, timeout)

    # Check feedback health before proceeding
    feedback = check_feedback_health()
    print(f"\nFeedback Health: {feedback['health']}% ({feedback['overall_status']})")

    if not feedback['should_proceed']:
        print("\nABORTING: Data quality too low (< 40%). Fix issues before regenerating databases.")
        return

    # Steps 2-4: Continue pipeline
    for name, script, step_args, timeout in steps[1:]:
        if not script.exists():
            print(f"\nWARNING: {script} not found, skipping")
            continue
        results[name] = run_step(name, script, step_args, timeout)
        if not results[name] and name != "4. ViewerDBX Engine":
            print(f"\nABORTING: {name} failed")
            break

    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    for step, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"  {step}: {status}")

    # Check for output databases
    output_v23 = Path(r'C:\Users\RoyT6\Downloads\BFD_V23.00.parquet')
    if output_v23.exists():
        size_mb = output_v23.stat().st_size / (1024*1024)
        print(f"\nOutput database generated: {output_v23} ({size_mb:.1f} MB)")


if __name__ == '__main__':
    main()
```

---

### Task 4: Update ViewerDBX Engine to Read Learned Weights

**File to modify:** `C:\Users\RoyT6\Downloads\ViewerDBX\viewerdbx_engine.py`

Find the section where genre weights are applied (search for "genre" or "weight") and add:

```python
# Add import at top
from pathlib import Path

# Add constant
LEARNED_WEIGHTS_PATH = Path(r'C:\Users\RoyT6\Downloads\Credibility\Engine\LEARNED_WEIGHTS.json')

# Add to the class that handles predictions
def load_credibility_weights(self):
    """Load weights from Credibility Engine's self-learning system."""
    if not LEARNED_WEIGHTS_PATH.exists():
        print("No learned weights found, using defaults")
        return self.default_genre_weights()

    try:
        with open(LEARNED_WEIGHTS_PATH, 'r') as f:
            data = json.load(f)

        print(f"Loaded learned weights (version {data.get('version', '?')})")

        # Log feedback metadata if present
        if 'feedback_metadata' in data:
            meta = data['feedback_metadata']
            print(f"  Last feedback: {meta.get('last_feedback_applied', 'N/A')}")
            print(f"  Quality confidence: {meta.get('data_quality_confidence', 'N/A')}")
            if meta.get('sinewave_exclusions'):
                print(f"  Excluded fields: {meta['sinewave_exclusions']}")

        return {
            'genre_weights': data.get('genre_weights', {}),
            'platform_weights': data.get('platform_weights', {}),
        }
    except Exception as e:
        print(f"Error loading weights: {e}")
        return self.default_genre_weights()
```

---

## Verification Commands

After integration, run these commands to verify:

```bash
# 1. Test the feedback processor standalone
cd C:\Users\RoyT6\Downloads\Credibility\Engine
python algo_feedback_processor.py

# Expected output:
# Data Quality Score: ~76%
# Effective Learning Rate: 0.03
# Confidence Multiplier: 0.5

# 2. Run the full pipeline
python run_full_pipeline.py

# 3. Verify output databases exist
dir C:\Users\RoyT6\Downloads\BFD_V23*.parquet

# 4. Check learned weights have feedback metadata
python -c "import json; print(json.dumps(json.load(open('LEARNED_WEIGHTS.json')), indent=2))"
```

---

## Expected Output Files After Full Run

| File | Location | Description |
|------|----------|-------------|
| `ALGO_ACTION_REPORT.json` | `Credibility/Engine/` | Test results with health scores |
| `LEARNED_WEIGHTS.json` | `Credibility/Engine/` | Updated weights with feedback_metadata |
| `LEARNING_HISTORY.json` | `Credibility/Engine/` | Cycle history with feedback metrics |
| `SCHEDULER_STATUS.json` | `Credibility/Engine/` | Status with test_health field |
| `BFD_V23.00.parquet` | `Downloads/` | New database with views_computed |
| `BFD_Star_Schema_V23.00.parquet` | `Downloads/` | New star schema |

---

## Health-Based Behavior Summary

| Test Health | Learning Rate | Max Adj | Confidence | Database Output |
|-------------|---------------|---------|------------|-----------------|
| >= 80% | 0.05 | 0.15 | 1.0 | Normal V23.00 |
| 60-79% | 0.03 | 0.10 | 0.8 | Cautious V23.00 |
| 40-59% | 0.02 | 0.05 | 0.6 | Conservative V23.00 |
| < 40% | N/A | N/A | N/A | ABORT - No output |

---

## 48-Hour Scheduler Integration

The scheduler is already configured. To install as Windows Task:

```bash
cd C:\Users\RoyT6\Downloads\Credibility\Engine
python scheduler_local.py --install
```

Then run as Administrator:
```bash
schtasks /create /tn "ViewerDBX_Credibility_Learning" /xml "ViewerDBX_Credibility_Task.xml"
```

The scheduler will:
1. Run Common Sense Tests first
2. Run Credibility Engine
3. Run Self-Learning (with feedback parameters)
4. Log test_health in SCHEDULER_STATUS.json

---

## Quick Start Commands

```bash
# Option A: Run scheduler (tests + learning only, no database generation)
cd C:\Users\RoyT6\Downloads\Credibility\Engine
python scheduler_local.py --run

# Option B: Run full pipeline (tests + learning + database generation)
python run_full_pipeline.py

# Option C: Run individual steps manually
python auto_test_runner.py --force --algo    # Step 1
python CREDIBILITY_ENGINE_10.py              # Step 2
python SELF_LEARNING_ALGO.py                 # Step 3
cd ..\ViewerDBX && python viewerdbx_engine.py  # Step 4
```

---

## Notes for Claude Code

1. **GPU Required**: The ViewerDBX engine requires GPU. If unavailable, it will fail.

2. **Memory**: Ensure 128GB RAM available for VBUS L2/L3 cache.

3. **Feedback Loop**: The feedback processor reads `ALGO_ACTION_REPORT.json` which must exist from a prior test run.

4. **Backward Compatible**: All changes maintain backward compatibility with existing LEARNED_WEIGHTS.json format.

5. **Fail-Safe**: If health < 40%, the system will NOT generate new databases to prevent bad data propagation.
