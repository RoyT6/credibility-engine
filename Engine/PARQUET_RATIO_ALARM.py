"""
PARQUET RATIO ALARM SYSTEM
===========================
Monitors BFD parquet file compression ratios and alerts on anomalies.

Key Metrics:
- Bytes per row (should be relatively stable between versions)
- Bytes per column (detects column bloat)
- Compression efficiency (ZSTD typically 0.10-0.25 ratio)
- Row group sizes (optimal: 128MB - 1GB)

Alarm Thresholds:
- CRITICAL: File grows > 20% with same/more rows
- WARNING: Bytes/row changes > 15% between versions
- INFO: Compression method changed

Created: 2026-01-24
"""
import os
import json
import pyarrow.parquet as pq
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# =============================================================================
# THRESHOLDS (Configurable)
# =============================================================================

THRESHOLDS = {
    # File size change thresholds
    'SIZE_INCREASE_CRITICAL': 0.20,      # >20% growth with same rows = CRITICAL
    'SIZE_INCREASE_WARNING': 0.10,       # >10% growth = WARNING
    'SIZE_DECREASE_INFO': -0.25,         # >25% shrink = INFO (compression change likely)

    # Bytes per row thresholds
    'BYTES_PER_ROW_CHANGE_CRITICAL': 0.25,  # >25% change = CRITICAL
    'BYTES_PER_ROW_CHANGE_WARNING': 0.15,   # >15% change = WARNING

    # Absolute bytes per row (for BFD ~2300 cols)
    'BYTES_PER_ROW_MIN': 2000,           # < 2KB/row = suspiciously small
    'BYTES_PER_ROW_MAX': 20000,          # > 20KB/row = bloated
    'BYTES_PER_ROW_EXPECTED': 4500,      # ~4.5KB/row typical for BFD

    # Row group thresholds
    'ROW_GROUP_SIZE_MIN_MB': 50,         # < 50MB = too small (inefficient)
    'ROW_GROUP_SIZE_MAX_MB': 2000,       # > 2GB = too large
    'ROW_GROUP_SIZE_OPTIMAL_MIN_MB': 128,
    'ROW_GROUP_SIZE_OPTIMAL_MAX_MB': 1024,

    # Compression ratio (compressed/uncompressed)
    'COMPRESSION_RATIO_POOR': 0.50,      # > 50% = poor compression
    'COMPRESSION_RATIO_EXPECTED': 0.25,  # ~25% typical for ZSTD
    'COMPRESSION_RATIO_SUSPICIOUS': 0.05, # < 5% = suspiciously good (data loss?)

    # Column count stability
    'COLUMN_COUNT_CHANGE_WARNING': 50,   # > 50 columns added/removed
}

# =============================================================================
# ALARM LEVELS
# =============================================================================

class AlarmLevel:
    CRITICAL = 'CRITICAL'  # Data integrity concern - investigate immediately
    WARNING = 'WARNING'    # Unusual but not necessarily wrong
    INFO = 'INFO'          # Notable change, likely expected
    OK = 'OK'              # Within normal parameters


# =============================================================================
# PARQUET ANALYZER
# =============================================================================

def analyze_parquet(filepath: str) -> Dict:
    """Extract comprehensive metrics from a parquet file."""
    pf = pq.ParquetFile(filepath)
    meta = pf.metadata

    file_size = os.path.getsize(filepath)

    # Get compression from first column
    first_col = meta.row_group(0).column(0)
    compression = first_col.compression

    # Calculate total compressed and uncompressed sizes
    total_compressed = 0
    total_uncompressed = 0
    row_group_sizes = []

    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        rg_compressed = rg.total_byte_size
        row_group_sizes.append(rg_compressed)
        total_compressed += rg_compressed

        # Sum uncompressed sizes from columns
        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            total_uncompressed += col.total_uncompressed_size

    # Calculate metrics
    bytes_per_row = file_size / meta.num_rows if meta.num_rows > 0 else 0
    bytes_per_column = file_size / meta.num_columns if meta.num_columns > 0 else 0
    compression_ratio = total_compressed / total_uncompressed if total_uncompressed > 0 else 1.0

    return {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'file_size_bytes': file_size,
        'file_size_mb': file_size / (1024 * 1024),
        'file_size_gb': file_size / (1024 * 1024 * 1024),
        'num_rows': meta.num_rows,
        'num_columns': meta.num_columns,
        'num_row_groups': meta.num_row_groups,
        'compression': compression,
        'created_by': meta.created_by,
        'bytes_per_row': bytes_per_row,
        'bytes_per_column': bytes_per_column,
        'compression_ratio': compression_ratio,
        'total_compressed_bytes': total_compressed,
        'total_uncompressed_bytes': total_uncompressed,
        'row_group_sizes_bytes': row_group_sizes,
        'row_group_sizes_mb': [s / (1024 * 1024) for s in row_group_sizes],
        'avg_row_group_size_mb': sum(row_group_sizes) / len(row_group_sizes) / (1024 * 1024) if row_group_sizes else 0,
    }


def compare_versions(current: Dict, previous: Dict) -> List[Dict]:
    """Compare two parquet versions and generate alarms."""
    alarms = []

    # 1. File size change
    size_change = (current['file_size_bytes'] - previous['file_size_bytes']) / previous['file_size_bytes']
    row_change = (current['num_rows'] - previous['num_rows']) / previous['num_rows'] if previous['num_rows'] > 0 else 0

    # File grew but rows didn't proportionally increase
    if size_change > THRESHOLDS['SIZE_INCREASE_CRITICAL'] and row_change < size_change * 0.5:
        alarms.append({
            'level': AlarmLevel.CRITICAL,
            'category': 'FILE_SIZE',
            'message': f"File size increased {size_change*100:.1f}% but rows only increased {row_change*100:.1f}%",
            'previous': f"{previous['file_size_gb']:.2f} GB",
            'current': f"{current['file_size_gb']:.2f} GB",
            'action': 'Investigate data bloat or inefficient encoding'
        })
    elif size_change > THRESHOLDS['SIZE_INCREASE_WARNING'] and row_change < size_change * 0.5:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'FILE_SIZE',
            'message': f"File size increased {size_change*100:.1f}% disproportionate to row change {row_change*100:.1f}%",
            'previous': f"{previous['file_size_gb']:.2f} GB",
            'current': f"{current['file_size_gb']:.2f} GB",
            'action': 'Review new columns or data types'
        })
    elif size_change < THRESHOLDS['SIZE_DECREASE_INFO']:
        alarms.append({
            'level': AlarmLevel.INFO,
            'category': 'FILE_SIZE',
            'message': f"File size decreased {abs(size_change)*100:.1f}% - likely compression change",
            'previous': f"{previous['file_size_gb']:.2f} GB ({previous['compression']})",
            'current': f"{current['file_size_gb']:.2f} GB ({current['compression']})",
            'action': 'Verify data integrity if unexpected'
        })

    # 2. Bytes per row change
    bpr_change = (current['bytes_per_row'] - previous['bytes_per_row']) / previous['bytes_per_row'] if previous['bytes_per_row'] > 0 else 0

    if abs(bpr_change) > THRESHOLDS['BYTES_PER_ROW_CHANGE_CRITICAL']:
        alarms.append({
            'level': AlarmLevel.CRITICAL,
            'category': 'BYTES_PER_ROW',
            'message': f"Bytes/row changed {bpr_change*100:+.1f}% (from {previous['bytes_per_row']:.0f} to {current['bytes_per_row']:.0f})",
            'previous': f"{previous['bytes_per_row']:.0f} bytes/row",
            'current': f"{current['bytes_per_row']:.0f} bytes/row",
            'action': 'INVESTIGATE: May indicate data loss or corruption'
        })
    elif abs(bpr_change) > THRESHOLDS['BYTES_PER_ROW_CHANGE_WARNING']:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'BYTES_PER_ROW',
            'message': f"Bytes/row changed {bpr_change*100:+.1f}%",
            'previous': f"{previous['bytes_per_row']:.0f} bytes/row",
            'current': f"{current['bytes_per_row']:.0f} bytes/row",
            'action': 'Review: compression change or schema modification'
        })

    # 3. Column count change
    col_diff = abs(current['num_columns'] - previous['num_columns'])
    if col_diff > THRESHOLDS['COLUMN_COUNT_CHANGE_WARNING']:
        level = AlarmLevel.WARNING if col_diff < 200 else AlarmLevel.CRITICAL
        alarms.append({
            'level': level,
            'category': 'COLUMN_COUNT',
            'message': f"Column count changed by {col_diff} columns",
            'previous': f"{previous['num_columns']} columns",
            'current': f"{current['num_columns']} columns",
            'action': 'Verify schema migration was intentional'
        })

    # 4. Compression method change
    if current['compression'] != previous['compression']:
        alarms.append({
            'level': AlarmLevel.INFO,
            'category': 'COMPRESSION',
            'message': f"Compression method changed",
            'previous': previous['compression'],
            'current': current['compression'],
            'action': 'Expected size difference due to compression algorithm'
        })

    # 5. Row count change (sanity check)
    if current['num_rows'] < previous['num_rows']:
        row_loss = previous['num_rows'] - current['num_rows']
        pct_loss = row_loss / previous['num_rows'] * 100
        alarms.append({
            'level': AlarmLevel.CRITICAL,
            'category': 'ROW_COUNT',
            'message': f"ROWS DECREASED by {row_loss:,} ({pct_loss:.2f}%)",
            'previous': f"{previous['num_rows']:,} rows",
            'current': f"{current['num_rows']:,} rows",
            'action': 'CRITICAL: Investigate data loss immediately'
        })

    return alarms


def check_absolute_thresholds(metrics: Dict) -> List[Dict]:
    """Check absolute thresholds (not comparisons)."""
    alarms = []

    # 1. Bytes per row absolute check
    if metrics['bytes_per_row'] < THRESHOLDS['BYTES_PER_ROW_MIN']:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'BYTES_PER_ROW',
            'message': f"Bytes/row unusually low: {metrics['bytes_per_row']:.0f}",
            'expected': f"> {THRESHOLDS['BYTES_PER_ROW_MIN']} bytes/row",
            'action': 'Verify data wasn\'t truncated or heavily compressed'
        })
    elif metrics['bytes_per_row'] > THRESHOLDS['BYTES_PER_ROW_MAX']:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'BYTES_PER_ROW',
            'message': f"Bytes/row unusually high: {metrics['bytes_per_row']:.0f}",
            'expected': f"< {THRESHOLDS['BYTES_PER_ROW_MAX']} bytes/row",
            'action': 'Check for bloated columns or inefficient encoding'
        })

    # 2. Row group size check
    for i, rg_size_mb in enumerate(metrics['row_group_sizes_mb']):
        if rg_size_mb < THRESHOLDS['ROW_GROUP_SIZE_MIN_MB']:
            alarms.append({
                'level': AlarmLevel.INFO,
                'category': 'ROW_GROUP_SIZE',
                'message': f"Row group {i} is small: {rg_size_mb:.1f} MB",
                'expected': f"{THRESHOLDS['ROW_GROUP_SIZE_OPTIMAL_MIN_MB']}-{THRESHOLDS['ROW_GROUP_SIZE_OPTIMAL_MAX_MB']} MB",
                'action': 'Consider consolidating row groups for better compression'
            })

    # 3. Compression ratio check
    if metrics['compression_ratio'] > THRESHOLDS['COMPRESSION_RATIO_POOR']:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'COMPRESSION_RATIO',
            'message': f"Poor compression ratio: {metrics['compression_ratio']:.2f} ({metrics['compression_ratio']*100:.0f}%)",
            'expected': f"< {THRESHOLDS['COMPRESSION_RATIO_POOR']} ({THRESHOLDS['COMPRESSION_RATIO_POOR']*100:.0f}%)",
            'action': 'Data may have high entropy (UUIDs, hashes). Consider sorting.'
        })
    elif metrics['compression_ratio'] < THRESHOLDS['COMPRESSION_RATIO_SUSPICIOUS']:
        alarms.append({
            'level': AlarmLevel.WARNING,
            'category': 'COMPRESSION_RATIO',
            'message': f"Suspiciously good compression: {metrics['compression_ratio']:.3f} ({metrics['compression_ratio']*100:.1f}%)",
            'expected': f"> {THRESHOLDS['COMPRESSION_RATIO_SUSPICIOUS']} ({THRESHOLDS['COMPRESSION_RATIO_SUSPICIOUS']*100:.0f}%)",
            'action': 'Verify data integrity - may indicate data loss or all nulls'
        })

    return alarms


# =============================================================================
# MAIN ALARM RUNNER
# =============================================================================

def run_alarm_check(current_path: str, previous_path: Optional[str] = None, save_report: bool = True) -> Dict:
    """
    Run full alarm check on parquet files.

    Args:
        current_path: Path to current parquet file
        previous_path: Path to previous version (optional)
        save_report: Whether to save JSON report

    Returns:
        Dict with metrics and alarms
    """
    print("=" * 80)
    print("PARQUET RATIO ALARM SYSTEM")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print()

    # Analyze current file
    print(f"Analyzing: {current_path}")
    current = analyze_parquet(current_path)

    print(f"\n{'='*60}")
    print("CURRENT FILE METRICS")
    print("="*60)
    print(f"  File: {current['filename']}")
    print(f"  Size: {current['file_size_gb']:.2f} GB ({current['file_size_mb']:.0f} MB)")
    print(f"  Rows: {current['num_rows']:,}")
    print(f"  Columns: {current['num_columns']}")
    print(f"  Row Groups: {current['num_row_groups']}")
    print(f"  Compression: {current['compression']}")
    print(f"  Created By: {current['created_by']}")
    print(f"\n  Derived Metrics:")
    print(f"    Bytes/Row: {current['bytes_per_row']:.0f}")
    print(f"    Bytes/Column: {current['bytes_per_column']:.0f}")
    print(f"    Compression Ratio: {current['compression_ratio']:.3f} ({current['compression_ratio']*100:.1f}%)")
    print(f"    Avg Row Group Size: {current['avg_row_group_size_mb']:.1f} MB")

    all_alarms = []
    previous = None

    # Compare with previous if provided
    if previous_path and os.path.exists(previous_path):
        print(f"\n{'='*60}")
        print("PREVIOUS FILE METRICS")
        print("="*60)
        previous = analyze_parquet(previous_path)
        print(f"  File: {previous['filename']}")
        print(f"  Size: {previous['file_size_gb']:.2f} GB")
        print(f"  Rows: {previous['num_rows']:,}")
        print(f"  Columns: {previous['num_columns']}")
        print(f"  Compression: {previous['compression']}")
        print(f"  Bytes/Row: {previous['bytes_per_row']:.0f}")

        # Run comparison alarms
        comparison_alarms = compare_versions(current, previous)
        all_alarms.extend(comparison_alarms)

    # Run absolute threshold checks
    absolute_alarms = check_absolute_thresholds(current)
    all_alarms.extend(absolute_alarms)

    # Print alarms
    print(f"\n{'='*60}")
    print("ALARM STATUS")
    print("="*60)

    critical = [a for a in all_alarms if a['level'] == AlarmLevel.CRITICAL]
    warnings = [a for a in all_alarms if a['level'] == AlarmLevel.WARNING]
    infos = [a for a in all_alarms if a['level'] == AlarmLevel.INFO]

    if not all_alarms:
        print("\n  [OK] All metrics within normal parameters")
    else:
        if critical:
            print(f"\n  CRITICAL ALARMS: {len(critical)}")
            for a in critical:
                print(f"    [{a['category']}] {a['message']}")
                print(f"      Previous: {a.get('previous', 'N/A')}")
                print(f"      Current: {a.get('current', 'N/A')}")
                print(f"      Action: {a['action']}")

        if warnings:
            print(f"\n  WARNINGS: {len(warnings)}")
            for a in warnings:
                print(f"    [{a['category']}] {a['message']}")
                if 'action' in a:
                    print(f"      Action: {a['action']}")

        if infos:
            print(f"\n  INFO: {len(infos)}")
            for a in infos:
                print(f"    [{a['category']}] {a['message']}")

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print("="*80)

    if critical:
        status = "CRITICAL - INVESTIGATE IMMEDIATELY"
    elif warnings:
        status = "WARNING - REVIEW RECOMMENDED"
    elif infos:
        status = "OK - Notable changes detected"
    else:
        status = "OK - All clear"

    print(f"  Status: {status}")
    print(f"  Critical: {len(critical)}")
    print(f"  Warnings: {len(warnings)}")
    print(f"  Info: {len(infos)}")

    # Build report
    report = {
        'timestamp': datetime.now().isoformat(),
        'status': status,
        'current': current,
        'previous': previous,
        'alarms': {
            'critical': critical,
            'warning': warnings,
            'info': infos,
            'total': len(all_alarms)
        },
        'thresholds': THRESHOLDS
    }

    # Save report
    if save_report:
        output_dir = Path(current_path).parent
        output_file = output_dir / f"PARQUET_ALARM_{Path(current_path).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n  Report saved: {output_file}")

    print("="*80)

    return report


# =============================================================================
# EXPECTED RATIOS REFERENCE
# =============================================================================

EXPECTED_RATIOS = """
================================================================================
PARQUET COMPRESSION RATIO REFERENCE
================================================================================

For BFD-style databases (~765K rows, ~2300 columns, mixed types):

COMPRESSION METHOD COMPARISON:
┌─────────────┬───────────────┬──────────────┬─────────────────────────────────┐
│ Method      │ Typical Ratio │ Speed        │ Notes                           │
├─────────────┼───────────────┼──────────────┼─────────────────────────────────┤
│ SNAPPY      │ 0.35 - 0.45   │ Fastest      │ Default for Spark, good balance │
│ ZSTD        │ 0.20 - 0.30   │ Fast         │ Best ratio, Polars default      │
│ GZIP        │ 0.15 - 0.25   │ Slower       │ Maximum compression             │
│ LZ4         │ 0.40 - 0.50   │ Very Fast    │ Speed priority                  │
│ NONE        │ 1.00          │ N/A          │ No compression                  │
└─────────────┴───────────────┴──────────────┴─────────────────────────────────┘

EXPECTED FILE SIZES (BFD ~765K rows, ~2300 cols):
┌─────────────┬───────────────┬─────────────────────────────────────────────────┐
│ Method      │ Expected Size │ Bytes/Row                                       │
├─────────────┼───────────────┼─────────────────────────────────────────────────┤
│ SNAPPY      │ 3.8 - 4.5 GB  │ 5,200 - 6,200                                   │
│ ZSTD        │ 2.8 - 3.5 GB  │ 3,800 - 4,800                                   │
│ GZIP        │ 2.5 - 3.2 GB  │ 3,400 - 4,400                                   │
└─────────────┴───────────────┴─────────────────────────────────────────────────┘

ALARM THRESHOLDS:
┌─────────────────────────────────┬───────────┬───────────────────────────────┐
│ Condition                       │ Level     │ Action                        │
├─────────────────────────────────┼───────────┼───────────────────────────────┤
│ File grows >20% (same rows)     │ CRITICAL  │ Investigate data bloat        │
│ Bytes/row changes >25%          │ CRITICAL  │ Check for data loss           │
│ Row count decreases             │ CRITICAL  │ STOP - data loss likely       │
│ File grows >10% (same rows)     │ WARNING   │ Review schema changes         │
│ Bytes/row changes >15%          │ WARNING   │ Review compression settings   │
│ Compression ratio >50%          │ WARNING   │ Data may have high entropy    │
│ Compression changed             │ INFO      │ Expected size difference      │
│ File shrinks >25%               │ INFO      │ Verify intentional            │
└─────────────────────────────────┴───────────┴───────────────────────────────┘

WHY FILES SHRINK WITH MORE DATA:
1. Dictionary Encoding: More rows with same values = better dictionary efficiency
2. Run-Length Encoding: Consecutive same values compress to single entry
3. ZSTD vs SNAPPY: ZSTD achieves ~30% better compression
4. Column Sorting: Sorted data compresses much better

WHEN TO WORRY:
- File GROWS while adding data (check for inefficient types)
- Bytes/row INCREASES significantly (schema bloat)
- Compression ratio > 0.50 (high entropy data)
- Many small row groups (< 50MB each)
- File is LARGER than source CSV (metadata overhead)

================================================================================
"""


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys

    # Default paths
    BASE = "C:/Users/RoyT6/Downloads"

    if len(sys.argv) >= 2:
        current = sys.argv[1]
        previous = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        # Default: compare V27.02 to V27.01
        current = f"{BASE}/BFD_V27.02.parquet"
        previous = f"{BASE}/BFD_V27.01.parquet"

    run_alarm_check(current, previous)

    print("\n" + EXPECTED_RATIOS)
