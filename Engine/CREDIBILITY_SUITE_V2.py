"""
CREDIBILITY SUITE V2.0
======================
Integrated credibility testing with Parquet Ratio Alarm

Includes:
1. Schema Compliance Tests
2. Common Sense Tests (14 tests)
3. Parquet Ratio Alarm (compression/size validation)
4. Version Comparison (if previous version available)

Output: Single comprehensive JSON report

Created: 2026-01-24
"""
import os
import sys
import json
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

# Try to import pyarrow for parquet metadata
try:
    import pyarrow.parquet as pq
    PYARROW_AVAILABLE = True
except ImportError:
    PYARROW_AVAILABLE = False

# Try GPU first
try:
    import cudf as pd
    GPU_ENABLED = True
except ImportError:
    import pandas as pd
    GPU_ENABLED = False


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_PATH = Path(r'C:\Users\RoyT6\Downloads')
CREDIBILITY_PATH = BASE_PATH / 'Credibility'
ENGINE_PATH = CREDIBILITY_PATH / 'Engine'

# Parquet Ratio Thresholds
PARQUET_THRESHOLDS = {
    'SIZE_INCREASE_CRITICAL': 0.20,
    'SIZE_INCREASE_WARNING': 0.10,
    'SIZE_DECREASE_INFO': -0.25,
    'BYTES_PER_ROW_CHANGE_CRITICAL': 0.25,
    'BYTES_PER_ROW_CHANGE_WARNING': 0.15,
    'BYTES_PER_ROW_MIN': 2000,
    'BYTES_PER_ROW_MAX': 20000,
    'BYTES_PER_ROW_EXPECTED': 4500,
    'ROW_GROUP_SIZE_MIN_MB': 50,
    'ROW_GROUP_SIZE_OPTIMAL_MIN_MB': 128,
    'ROW_GROUP_SIZE_OPTIMAL_MAX_MB': 1024,
    'COMPRESSION_RATIO_POOR': 0.50,
    'COMPRESSION_RATIO_EXPECTED': 0.25,
    'COMPRESSION_RATIO_SUSPICIOUS': 0.05,
    'COLUMN_COUNT_CHANGE_WARNING': 50,
}

# Expected compression ratios by method
COMPRESSION_EXPECTATIONS = {
    'SNAPPY': {'ratio_min': 0.30, 'ratio_max': 0.50, 'bytes_per_row_min': 4500, 'bytes_per_row_max': 7000},
    'ZSTD': {'ratio_min': 0.15, 'ratio_max': 0.35, 'bytes_per_row_min': 3000, 'bytes_per_row_max': 5500},
    'GZIP': {'ratio_min': 0.10, 'ratio_max': 0.30, 'bytes_per_row_min': 2500, 'bytes_per_row_max': 5000},
    'LZ4': {'ratio_min': 0.35, 'ratio_max': 0.55, 'bytes_per_row_min': 5000, 'bytes_per_row_max': 8000},
    'NONE': {'ratio_min': 0.95, 'ratio_max': 1.05, 'bytes_per_row_min': 10000, 'bytes_per_row_max': 50000},
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class AlarmResult:
    """Single alarm result."""
    level: str  # CRITICAL, WARNING, INFO, OK
    category: str
    message: str
    previous_value: Optional[str] = None
    current_value: Optional[str] = None
    action: Optional[str] = None


@dataclass
class ParquetMetrics:
    """Parquet file metrics."""
    filepath: str
    filename: str
    file_size_bytes: int
    file_size_mb: float
    file_size_gb: float
    num_rows: int
    num_columns: int
    num_row_groups: int
    compression: str
    created_by: str
    bytes_per_row: float
    bytes_per_column: float
    compression_ratio: float
    avg_row_group_size_mb: float
    row_group_sizes_mb: List[float]


@dataclass
class CredibilityReport:
    """Complete credibility report."""
    timestamp: str
    database_file: str
    database_version: str

    # File metrics
    file_metrics: Dict[str, Any]

    # Schema tests
    schema_score: float
    schema_tests: List[Dict[str, Any]]

    # Common sense tests
    common_sense_score: float
    common_sense_tests: List[Dict[str, Any]]

    # Parquet ratio alarm
    parquet_alarm_status: str
    parquet_alarms: List[Dict[str, Any]]
    parquet_metrics: Dict[str, Any]

    # Previous version comparison (if available)
    previous_comparison: Optional[Dict[str, Any]]

    # Overall
    combined_score: float
    status: str
    summary: str
    actionable_items: List[Dict[str, Any]]


# =============================================================================
# PARQUET ANALYZER
# =============================================================================

def analyze_parquet_file(filepath: str) -> ParquetMetrics:
    """Extract comprehensive metrics from a parquet file."""
    if not PYARROW_AVAILABLE:
        # Fallback without pyarrow
        file_size = os.path.getsize(filepath)
        df = pd.read_parquet(filepath)
        return ParquetMetrics(
            filepath=filepath,
            filename=os.path.basename(filepath),
            file_size_bytes=file_size,
            file_size_mb=file_size / (1024 * 1024),
            file_size_gb=file_size / (1024 * 1024 * 1024),
            num_rows=len(df),
            num_columns=len(df.columns),
            num_row_groups=1,
            compression='UNKNOWN',
            created_by='UNKNOWN',
            bytes_per_row=file_size / len(df) if len(df) > 0 else 0,
            bytes_per_column=file_size / len(df.columns) if len(df.columns) > 0 else 0,
            compression_ratio=0.5,  # Assume average
            avg_row_group_size_mb=file_size / (1024 * 1024),
            row_group_sizes_mb=[file_size / (1024 * 1024)]
        )

    pf = pq.ParquetFile(filepath)
    meta = pf.metadata
    file_size = os.path.getsize(filepath)

    # Get compression from first column
    first_col = meta.row_group(0).column(0)
    compression = first_col.compression

    # Calculate sizes
    total_compressed = 0
    total_uncompressed = 0
    row_group_sizes = []

    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        rg_compressed = rg.total_byte_size
        row_group_sizes.append(rg_compressed)
        total_compressed += rg_compressed

        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            total_uncompressed += col.total_uncompressed_size

    bytes_per_row = file_size / meta.num_rows if meta.num_rows > 0 else 0
    bytes_per_column = file_size / meta.num_columns if meta.num_columns > 0 else 0
    compression_ratio = total_compressed / total_uncompressed if total_uncompressed > 0 else 1.0

    return ParquetMetrics(
        filepath=filepath,
        filename=os.path.basename(filepath),
        file_size_bytes=file_size,
        file_size_mb=file_size / (1024 * 1024),
        file_size_gb=file_size / (1024 * 1024 * 1024),
        num_rows=meta.num_rows,
        num_columns=meta.num_columns,
        num_row_groups=meta.num_row_groups,
        compression=compression,
        created_by=meta.created_by or 'UNKNOWN',
        bytes_per_row=bytes_per_row,
        bytes_per_column=bytes_per_column,
        compression_ratio=compression_ratio,
        avg_row_group_size_mb=sum(row_group_sizes) / len(row_group_sizes) / (1024 * 1024) if row_group_sizes else 0,
        row_group_sizes_mb=[s / (1024 * 1024) for s in row_group_sizes]
    )


def compare_parquet_versions(current: ParquetMetrics, previous: ParquetMetrics) -> List[AlarmResult]:
    """Compare two parquet versions and generate alarms."""
    alarms = []

    # 1. File size change
    size_change = (current.file_size_bytes - previous.file_size_bytes) / previous.file_size_bytes
    row_change = (current.num_rows - previous.num_rows) / previous.num_rows if previous.num_rows > 0 else 0

    if size_change > PARQUET_THRESHOLDS['SIZE_INCREASE_CRITICAL'] and row_change < size_change * 0.5:
        alarms.append(AlarmResult(
            level='CRITICAL',
            category='FILE_SIZE',
            message=f"File size increased {size_change*100:.1f}% but rows only increased {row_change*100:.1f}%",
            previous_value=f"{previous.file_size_gb:.2f} GB",
            current_value=f"{current.file_size_gb:.2f} GB",
            action='Investigate data bloat or inefficient encoding'
        ))
    elif size_change > PARQUET_THRESHOLDS['SIZE_INCREASE_WARNING'] and row_change < size_change * 0.5:
        alarms.append(AlarmResult(
            level='WARNING',
            category='FILE_SIZE',
            message=f"File size increased {size_change*100:.1f}% disproportionate to row change",
            previous_value=f"{previous.file_size_gb:.2f} GB",
            current_value=f"{current.file_size_gb:.2f} GB",
            action='Review new columns or data types'
        ))
    elif size_change < PARQUET_THRESHOLDS['SIZE_DECREASE_INFO']:
        alarms.append(AlarmResult(
            level='INFO',
            category='FILE_SIZE',
            message=f"File size decreased {abs(size_change)*100:.1f}% - likely compression change",
            previous_value=f"{previous.file_size_gb:.2f} GB ({previous.compression})",
            current_value=f"{current.file_size_gb:.2f} GB ({current.compression})",
            action='Verify data integrity if unexpected'
        ))

    # 2. Bytes per row change
    bpr_change = (current.bytes_per_row - previous.bytes_per_row) / previous.bytes_per_row if previous.bytes_per_row > 0 else 0

    if abs(bpr_change) > PARQUET_THRESHOLDS['BYTES_PER_ROW_CHANGE_CRITICAL']:
        alarms.append(AlarmResult(
            level='CRITICAL',
            category='BYTES_PER_ROW',
            message=f"Bytes/row changed {bpr_change*100:+.1f}%",
            previous_value=f"{previous.bytes_per_row:.0f} bytes/row",
            current_value=f"{current.bytes_per_row:.0f} bytes/row",
            action='INVESTIGATE: May indicate data loss or corruption'
        ))
    elif abs(bpr_change) > PARQUET_THRESHOLDS['BYTES_PER_ROW_CHANGE_WARNING']:
        alarms.append(AlarmResult(
            level='WARNING',
            category='BYTES_PER_ROW',
            message=f"Bytes/row changed {bpr_change*100:+.1f}%",
            previous_value=f"{previous.bytes_per_row:.0f} bytes/row",
            current_value=f"{current.bytes_per_row:.0f} bytes/row",
            action='Review: compression change or schema modification'
        ))

    # 3. Column count change
    col_diff = abs(current.num_columns - previous.num_columns)
    if col_diff > PARQUET_THRESHOLDS['COLUMN_COUNT_CHANGE_WARNING']:
        level = 'WARNING' if col_diff < 200 else 'CRITICAL'
        alarms.append(AlarmResult(
            level=level,
            category='COLUMN_COUNT',
            message=f"Column count changed by {col_diff} columns",
            previous_value=f"{previous.num_columns} columns",
            current_value=f"{current.num_columns} columns",
            action='Verify schema migration was intentional'
        ))

    # 4. Compression method change
    if current.compression != previous.compression:
        alarms.append(AlarmResult(
            level='INFO',
            category='COMPRESSION',
            message=f"Compression method changed",
            previous_value=previous.compression,
            current_value=current.compression,
            action='Expected size difference due to compression algorithm'
        ))

    # 5. Row count decrease (CRITICAL)
    if current.num_rows < previous.num_rows:
        row_loss = previous.num_rows - current.num_rows
        pct_loss = row_loss / previous.num_rows * 100
        alarms.append(AlarmResult(
            level='CRITICAL',
            category='ROW_COUNT',
            message=f"ROWS DECREASED by {row_loss:,} ({pct_loss:.2f}%)",
            previous_value=f"{previous.num_rows:,} rows",
            current_value=f"{current.num_rows:,} rows",
            action='CRITICAL: Investigate data loss immediately'
        ))

    return alarms


def check_parquet_absolute_thresholds(metrics: ParquetMetrics) -> List[AlarmResult]:
    """Check absolute thresholds for parquet file."""
    alarms = []

    # 1. Bytes per row absolute check
    if metrics.bytes_per_row < PARQUET_THRESHOLDS['BYTES_PER_ROW_MIN']:
        alarms.append(AlarmResult(
            level='WARNING',
            category='BYTES_PER_ROW',
            message=f"Bytes/row unusually low: {metrics.bytes_per_row:.0f}",
            current_value=f"{metrics.bytes_per_row:.0f} bytes/row",
            action='Verify data was not truncated or heavily compressed'
        ))
    elif metrics.bytes_per_row > PARQUET_THRESHOLDS['BYTES_PER_ROW_MAX']:
        alarms.append(AlarmResult(
            level='WARNING',
            category='BYTES_PER_ROW',
            message=f"Bytes/row unusually high: {metrics.bytes_per_row:.0f}",
            current_value=f"{metrics.bytes_per_row:.0f} bytes/row",
            action='Check for bloated columns or inefficient encoding'
        ))

    # 2. Check against compression-specific expectations
    if metrics.compression in COMPRESSION_EXPECTATIONS:
        exp = COMPRESSION_EXPECTATIONS[metrics.compression]
        if metrics.bytes_per_row < exp['bytes_per_row_min'] * 0.7:
            alarms.append(AlarmResult(
                level='WARNING',
                category='COMPRESSION_EFFICIENCY',
                message=f"Bytes/row ({metrics.bytes_per_row:.0f}) below expected for {metrics.compression}",
                current_value=f"Expected: {exp['bytes_per_row_min']}-{exp['bytes_per_row_max']}",
                action='Unusual compression ratio - verify data integrity'
            ))
        elif metrics.bytes_per_row > exp['bytes_per_row_max'] * 1.3:
            alarms.append(AlarmResult(
                level='INFO',
                category='COMPRESSION_EFFICIENCY',
                message=f"Bytes/row ({metrics.bytes_per_row:.0f}) above expected for {metrics.compression}",
                current_value=f"Expected: {exp['bytes_per_row_min']}-{exp['bytes_per_row_max']}",
                action='Consider optimizing column types or sorting data'
            ))

    # 3. Row group size check (only flag if many are small)
    small_groups = sum(1 for rg in metrics.row_group_sizes_mb if rg < PARQUET_THRESHOLDS['ROW_GROUP_SIZE_MIN_MB'])
    if small_groups > 10 and small_groups > len(metrics.row_group_sizes_mb) * 0.5:
        alarms.append(AlarmResult(
            level='INFO',
            category='ROW_GROUP_SIZE',
            message=f"{small_groups} of {len(metrics.row_group_sizes_mb)} row groups are < {PARQUET_THRESHOLDS['ROW_GROUP_SIZE_MIN_MB']}MB",
            current_value=f"Avg: {metrics.avg_row_group_size_mb:.1f}MB",
            action='Consider consolidating row groups for better compression'
        ))

    return alarms


# =============================================================================
# SCHEMA TESTS
# =============================================================================

def run_schema_tests(df, num_rows: int, num_columns: int) -> tuple:
    """Run schema compliance tests."""
    results = []
    total_score = 0
    max_score = 0

    # Test 1: Required columns
    required_cols = ['fc_uid', 'title', 'title_type', 'views_computed']
    missing_required = [c for c in required_cols if c not in df.columns]
    test1_passed = len(missing_required) == 0
    test1_score = 100 if test1_passed else (len(required_cols) - len(missing_required)) / len(required_cols) * 100
    results.append({
        'name': 'Required Columns',
        'passed': test1_passed,
        'score': test1_score,
        'details': {'missing': missing_required}
    })
    total_score += test1_score
    max_score += 100

    # Test 2: Studio columns
    studio_cols = ['studio', 'production_country', 'studio_headquarters', 'studio_hits', 'production_companies']
    found_studio = [c for c in studio_cols if c in df.columns]
    test2_score = len(found_studio) / len(studio_cols) * 100
    results.append({
        'name': 'Studio Columns',
        'passed': len(found_studio) == len(studio_cols),
        'score': test2_score,
        'details': {'found': len(found_studio), 'expected': len(studio_cols)}
    })
    total_score += test2_score
    max_score += 100

    # Test 3: Abstract signal columns
    abs_cols = [c for c in df.columns if c.startswith('abs_')]
    test3_passed = len(abs_cols) >= 20
    test3_score = min(100, len(abs_cols) * 5)
    results.append({
        'name': 'Abstract Signals',
        'passed': test3_passed,
        'score': test3_score,
        'details': {'count': len(abs_cols)}
    })
    total_score += test3_score
    max_score += 100

    # Test 4: Views columns
    views_cols = [c for c in df.columns if c.startswith('views_')]
    test4_passed = len(views_cols) >= 100
    test4_score = min(100, len(views_cols) / 10)
    results.append({
        'name': 'Views Columns',
        'passed': test4_passed,
        'score': test4_score,
        'details': {'count': len(views_cols)}
    })
    total_score += test4_score
    max_score += 100

    # Test 5: Title type validation
    if 'title_type' in df.columns:
        if GPU_ENABLED:
            unique_types = df['title_type'].unique().to_pandas().tolist()
        else:
            unique_types = df['title_type'].unique().tolist()
        valid_types = ['film', 'tv_show']
        invalid_types = [t for t in unique_types if t not in valid_types and t is not None and str(t) != 'nan']
        test5_passed = len(invalid_types) == 0
        test5_score = 100 if test5_passed else 50
        results.append({
            'name': 'Title Type Validation',
            'passed': test5_passed,
            'score': test5_score,
            'details': {'valid_types': valid_types, 'invalid': invalid_types}
        })
        total_score += test5_score
        max_score += 100

    # Test 6: Date aberration check
    if 'start_year' in df.columns and 'end_year' in df.columns:
        if GPU_ENABLED:
            aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])]
            aberration_count = len(aberrations)
        else:
            aberrations = df[(df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])]
            aberration_count = len(aberrations)
        test6_passed = aberration_count == 0
        test6_score = 100 if test6_passed else max(0, 100 - aberration_count // 10)
        results.append({
            'name': 'Date Aberrations',
            'passed': test6_passed,
            'score': test6_score,
            'details': {'aberrations': aberration_count}
        })
        total_score += test6_score
        max_score += 100

    overall_score = total_score / max_score * 100 if max_score > 0 else 0
    return overall_score, results


# =============================================================================
# MAIN CREDIBILITY SUITE
# =============================================================================

def find_previous_version(current_path: Path) -> Optional[Path]:
    """Find the previous version of the database."""
    current_name = current_path.name

    # Extract version number
    match = re.search(r'V(\d+)\.(\d+)', current_name)
    if not match:
        return None

    major = int(match.group(1))
    minor = int(match.group(2))

    # Look for previous versions
    for prev_minor in range(minor - 1, -1, -1):
        prev_name = current_name.replace(f'V{major}.{minor:02d}', f'V{major}.{prev_minor:02d}')
        prev_path = current_path.parent / prev_name
        if prev_path.exists():
            return prev_path

    # Try previous major version
    for prev_major in range(major - 1, 20, -1):
        for prev_minor in range(99, -1, -1):
            prev_name = re.sub(r'V\d+\.\d+', f'V{prev_major}.{prev_minor:02d}', current_name)
            prev_path = current_path.parent / prev_name
            if prev_path.exists():
                return prev_path

    return None


def run_credibility_suite(db_path: str, previous_path: Optional[str] = None) -> CredibilityReport:
    """Run the complete credibility suite."""
    db_path = Path(db_path)

    print("=" * 80)
    print("CREDIBILITY SUITE V2.0")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Database: {db_path.name}")
    print()

    # Extract version
    version_match = re.search(r'V(\d+\.\d+)', db_path.name)
    version = version_match.group(1) if version_match else "unknown"

    # ==========================================================================
    # SECTION 1: PARQUET METRICS
    # ==========================================================================
    print("-" * 60)
    print("SECTION 1: PARQUET FILE ANALYSIS")
    print("-" * 60)

    current_metrics = analyze_parquet_file(str(db_path))

    print(f"  File: {current_metrics.filename}")
    print(f"  Size: {current_metrics.file_size_gb:.2f} GB ({current_metrics.file_size_mb:.0f} MB)")
    print(f"  Rows: {current_metrics.num_rows:,}")
    print(f"  Columns: {current_metrics.num_columns}")
    print(f"  Compression: {current_metrics.compression}")
    print(f"  Bytes/Row: {current_metrics.bytes_per_row:.0f}")
    print(f"  Row Groups: {current_metrics.num_row_groups}")

    # Find previous version if not specified
    if previous_path is None:
        previous_path = find_previous_version(db_path)
        if previous_path:
            print(f"\n  Found previous version: {previous_path.name}")

    # Parquet alarms
    all_alarms = []
    previous_comparison = None

    if previous_path and Path(previous_path).exists():
        print(f"\n  Comparing with: {Path(previous_path).name}")
        previous_metrics = analyze_parquet_file(str(previous_path))
        comparison_alarms = compare_parquet_versions(current_metrics, previous_metrics)
        all_alarms.extend(comparison_alarms)

        previous_comparison = {
            'previous_file': previous_metrics.filename,
            'previous_size_gb': previous_metrics.file_size_gb,
            'previous_rows': previous_metrics.num_rows,
            'previous_columns': previous_metrics.num_columns,
            'previous_compression': previous_metrics.compression,
            'previous_bytes_per_row': previous_metrics.bytes_per_row,
            'size_change_pct': (current_metrics.file_size_bytes - previous_metrics.file_size_bytes) / previous_metrics.file_size_bytes * 100,
            'row_change': current_metrics.num_rows - previous_metrics.num_rows,
            'column_change': current_metrics.num_columns - previous_metrics.num_columns,
        }

    # Absolute threshold alarms
    absolute_alarms = check_parquet_absolute_thresholds(current_metrics)
    all_alarms.extend(absolute_alarms)

    # Determine parquet alarm status
    critical_alarms = [a for a in all_alarms if a.level == 'CRITICAL']
    warning_alarms = [a for a in all_alarms if a.level == 'WARNING']

    if critical_alarms:
        parquet_status = 'CRITICAL'
    elif warning_alarms:
        parquet_status = 'WARNING'
    else:
        parquet_status = 'OK'

    print(f"\n  Parquet Alarm Status: {parquet_status}")
    print(f"    Critical: {len(critical_alarms)}, Warnings: {len(warning_alarms)}")

    # ==========================================================================
    # SECTION 2: LOAD DATABASE
    # ==========================================================================
    print("\n" + "-" * 60)
    print("SECTION 2: LOADING DATABASE")
    print("-" * 60)

    if GPU_ENABLED:
        import cudf
        df = cudf.read_parquet(str(db_path))
        df_pandas = df.to_pandas()
        print(f"  Loaded with GPU: {len(df):,} rows")
    else:
        df = pd.read_parquet(db_path)
        df_pandas = df
        print(f"  Loaded with CPU: {len(df):,} rows")

    # ==========================================================================
    # SECTION 3: SCHEMA TESTS
    # ==========================================================================
    print("\n" + "-" * 60)
    print("SECTION 3: SCHEMA COMPLIANCE TESTS")
    print("-" * 60)

    schema_score, schema_tests = run_schema_tests(df_pandas, current_metrics.num_rows, current_metrics.num_columns)

    for test in schema_tests:
        status = 'PASS' if test['passed'] else 'FAIL'
        print(f"  [{status}] {test['name']}: {test['score']:.0f}/100")

    print(f"\n  Schema Score: {schema_score:.1f}/100")

    # ==========================================================================
    # SECTION 4: COMMON SENSE TESTS
    # ==========================================================================
    print("\n" + "-" * 60)
    print("SECTION 4: COMMON SENSE TESTS")
    print("-" * 60)

    try:
        from common_sense_test import CommonSenseTestSuite, print_report_summary
        suite = CommonSenseTestSuite()
        cs_report = suite.run_all_tests(db_path)
        common_sense_score = cs_report.overall_score
        common_sense_tests = [asdict(r) for r in cs_report.test_results]
        print(f"\n  Common Sense Score: {common_sense_score:.1f}/100")
    except Exception as e:
        print(f"  WARNING: Common sense tests failed: {e}")
        common_sense_score = 0
        common_sense_tests = []

    # ==========================================================================
    # SECTION 5: COMBINED RESULTS
    # ==========================================================================
    print("\n" + "=" * 80)
    print("CREDIBILITY SUITE SUMMARY")
    print("=" * 80)

    # Calculate combined score (weighted)
    weights = {
        'schema': 0.30,
        'common_sense': 0.50,
        'parquet': 0.20
    }

    # Parquet score based on alarms
    parquet_score = 100 - (len(critical_alarms) * 30) - (len(warning_alarms) * 10)
    parquet_score = max(0, parquet_score)

    combined_score = (
        schema_score * weights['schema'] +
        common_sense_score * weights['common_sense'] +
        parquet_score * weights['parquet']
    )

    # Determine overall status
    if len(critical_alarms) > 0:
        status = 'CRITICAL - INVESTIGATE IMMEDIATELY'
    elif combined_score >= 85:
        status = 'COMPLIANT'
    elif combined_score >= 70:
        status = 'PARTIAL - REVIEW RECOMMENDED'
    else:
        status = 'NEEDS ATTENTION'

    print(f"\n  Database: {db_path.name}")
    print(f"  Version: {version}")
    print(f"  Rows: {current_metrics.num_rows:,}")
    print(f"  Columns: {current_metrics.num_columns}")
    print(f"  File Size: {current_metrics.file_size_gb:.2f} GB")
    print(f"\n  SCORES:")
    print(f"    Schema Compliance: {schema_score:.1f}/100 (weight: {weights['schema']*100:.0f}%)")
    print(f"    Common Sense:      {common_sense_score:.1f}/100 (weight: {weights['common_sense']*100:.0f}%)")
    print(f"    Parquet Integrity: {parquet_score:.1f}/100 (weight: {weights['parquet']*100:.0f}%)")
    print(f"\n  COMBINED SCORE: {combined_score:.1f}/100")
    print(f"  STATUS: {status}")

    # Compression reference
    if previous_comparison:
        print(f"\n  VERSION COMPARISON:")
        print(f"    Previous: {previous_comparison['previous_file']}")
        print(f"    Size Change: {previous_comparison['size_change_pct']:+.1f}%")
        print(f"    Row Change: {previous_comparison['row_change']:+,}")
        print(f"    Column Change: {previous_comparison['column_change']:+,}")

        if current_metrics.compression != previous_comparison['previous_compression']:
            print(f"    Compression: {previous_comparison['previous_compression']} -> {current_metrics.compression}")
            print(f"    NOTE: Size change explained by compression algorithm difference")

    # Generate summary
    if combined_score >= 90:
        summary = "EXCELLENT: Database passes all credibility checks with high confidence."
    elif combined_score >= 80:
        summary = "GOOD: Database is reliable with minor areas for improvement."
    elif combined_score >= 70:
        summary = "FAIR: Database has some issues that should be reviewed."
    else:
        summary = "NEEDS ATTENTION: Database has credibility issues requiring investigation."

    # Collect actionable items
    actionable_items = []

    # From parquet alarms
    for alarm in all_alarms:
        if alarm.level in ['CRITICAL', 'WARNING']:
            actionable_items.append({
                'source': 'Parquet Alarm',
                'severity': alarm.level,
                'category': alarm.category,
                'message': alarm.message,
                'action': alarm.action
            })

    # From schema tests
    for test in schema_tests:
        if not test['passed']:
            actionable_items.append({
                'source': 'Schema Test',
                'severity': 'WARNING',
                'category': test['name'],
                'message': f"{test['name']} failed with score {test['score']:.0f}/100",
                'action': f"Review {test['name'].lower()}"
            })

    print("=" * 80)

    # Build report
    report = CredibilityReport(
        timestamp=datetime.now().isoformat(),
        database_file=str(db_path),
        database_version=version,
        file_metrics={
            'file_size_gb': current_metrics.file_size_gb,
            'file_size_mb': current_metrics.file_size_mb,
            'num_rows': current_metrics.num_rows,
            'num_columns': current_metrics.num_columns,
            'compression': current_metrics.compression,
            'bytes_per_row': current_metrics.bytes_per_row,
            'num_row_groups': current_metrics.num_row_groups,
            'avg_row_group_size_mb': current_metrics.avg_row_group_size_mb,
            'created_by': current_metrics.created_by
        },
        schema_score=schema_score,
        schema_tests=schema_tests,
        common_sense_score=common_sense_score,
        common_sense_tests=common_sense_tests,
        parquet_alarm_status=parquet_status,
        parquet_alarms=[asdict(a) for a in all_alarms],
        parquet_metrics={
            'compression': current_metrics.compression,
            'bytes_per_row': current_metrics.bytes_per_row,
            'compression_ratio': current_metrics.compression_ratio,
            'expected_bytes_per_row': COMPRESSION_EXPECTATIONS.get(current_metrics.compression, {}).get('bytes_per_row_min', 'N/A'),
            'thresholds': PARQUET_THRESHOLDS
        },
        previous_comparison=previous_comparison,
        combined_score=combined_score,
        status=status,
        summary=summary,
        actionable_items=actionable_items
    )

    # Save report
    report_path = ENGINE_PATH / f"CREDIBILITY_REPORT_{db_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    report_dict = asdict(report)
    with open(report_path, 'w') as f:
        json.dump(report_dict, f, indent=2, default=str)

    print(f"\nReport saved: {report_path}")

    return report


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        db_path = sys.argv[1]
        previous_path = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        # Default: test latest BFD
        db_path = BASE_PATH / "BFD_V27.02.parquet"
        previous_path = BASE_PATH / "BFD_V27.01.parquet"

    report = run_credibility_suite(str(db_path), str(previous_path) if previous_path else None)

    # Print compression reference
    print("\n" + "=" * 80)
    print("PARQUET COMPRESSION REFERENCE")
    print("=" * 80)
    print("""
For BFD-style databases (~765K rows, ~2300 columns):

COMPRESSION METHOD  | EXPECTED SIZE | BYTES/ROW    | NOTES
--------------------|---------------|--------------|---------------------------
SNAPPY              | 3.8 - 4.5 GB  | 5,200-6,200  | Fast, default for Spark
ZSTD                | 2.8 - 3.5 GB  | 3,800-4,800  | Best ratio, Polars default
GZIP                | 2.5 - 3.2 GB  | 3,400-4,400  | Maximum compression
LZ4                 | 4.0 - 5.0 GB  | 5,500-7,000  | Fastest, larger files

ALARM THRESHOLDS:
- CRITICAL: File grows >20% with same rows, Bytes/row changes >25%, Rows decrease
- WARNING:  File grows >10% with same rows, Bytes/row changes >15%
- INFO:     File shrinks >25%, Compression method changed
""")
