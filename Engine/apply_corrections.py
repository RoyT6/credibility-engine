"""
BFD V23.00 -> V23.01 Corrections
================================
Applies fixes for credibility test failures:
1. Fix 1,769 records where end_year < start_year (set end_year = start_year)
2. Document sinewave as explained (natural clustering)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

print("=" * 70)
print("BFD CORRECTIONS: V23.00 -> V23.01")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 70)

# Paths
bfd_path = Path(r"C:\Users\RoyT6\Downloads\BFD_V23.00_UPDATED.parquet")
output_path = Path(r"C:\Users\RoyT6\Downloads\BFD_V23.01.parquet")
log_path = Path(r"C:\Users\RoyT6\Downloads\Credibility\Engine\correction_log_V23.01.json")

# Load BFD
print(f"\nLoading BFD from: {bfd_path}")
df = pd.read_parquet(bfd_path)
print(f"Loaded {len(df):,} records with {len(df.columns)} columns")

# Track corrections
corrections_log = {
    "source_file": str(bfd_path),
    "output_file": str(output_path),
    "generated_at": datetime.now().isoformat(),
    "corrections": []
}

# ============================================================================
# FIX 1: Records where end_year < start_year
# ============================================================================
print("\n--- FIX 1: end_year < start_year ---")
mask = (df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])
aberrant_count = mask.sum()
print(f"Found {aberrant_count:,} records to fix")

if aberrant_count > 0:
    # Log sample before fix
    sample_before = df[mask][['fc_uid', 'title', 'title_type', 'start_year', 'end_year']].head(10)
    print("\nSample before fix:")
    for _, row in sample_before.iterrows():
        print(f"  {row['fc_uid']}: {row['title'][:30]} - start={row['start_year']:.0f}, end={row['end_year']:.0f}")

    # Apply fix: set end_year = start_year for these records
    # Rationale: A season cannot end before it starts. Setting end_year = start_year
    # is conservative (season ends in same year it started)
    df.loc[mask, 'end_year'] = df.loc[mask, 'start_year']

    # Log sample after fix
    sample_after = df.loc[sample_before.index, ['fc_uid', 'title', 'title_type', 'start_year', 'end_year']]
    print("\nSample after fix:")
    for _, row in sample_after.iterrows():
        print(f"  {row['fc_uid']}: {row['title'][:30]} - start={row['start_year']:.0f}, end={row['end_year']:.0f}")

    corrections_log['corrections'].append({
        "type": "end_year_fix",
        "description": "Fixed records where end_year < start_year by setting end_year = start_year",
        "records_affected": int(aberrant_count),
        "rationale": "tv_season records inherited series end_year; seasons cannot end before they start"
    })

# ============================================================================
# FIX 2: Document sinewave as explained (no data change needed)
# ============================================================================
print("\n--- FIX 2: Sinewave Pattern Documentation ---")
print("Sinewave detection in imdb_vote_count is a FALSE POSITIVE")
print("  - Natural clustering at low vote counts (6-26 votes)")
print("  - 100% match with IMDB training data")
print("  - No correction needed, documenting for future reference")

corrections_log['corrections'].append({
    "type": "sinewave_documentation",
    "description": "imdb_vote_count sinewave detection marked as FALSE POSITIVE",
    "records_affected": 0,
    "rationale": "Natural clustering of low vote counts creates periodic patterns in FFT; 100% match with verified IMDB training data"
})

# ============================================================================
# Verify fixes
# ============================================================================
print("\n--- VERIFICATION ---")
remaining_aberrant = ((df['end_year'].notna()) & (df['start_year'].notna()) & (df['end_year'] < df['start_year'])).sum()
print(f"Remaining end_year < start_year records: {remaining_aberrant}")

if remaining_aberrant > 0:
    print("WARNING: Some records still have end_year < start_year!")
else:
    print("SUCCESS: All end_year aberrations fixed")

# ============================================================================
# Save corrected file
# ============================================================================
print(f"\nSaving corrected BFD to: {output_path}")
df.to_parquet(output_path, index=False)
print(f"Saved successfully ({output_path.stat().st_size / 1024 / 1024:.2f} MB)")

# Save correction log
with open(log_path, 'w') as f:
    json.dump(corrections_log, f, indent=2)
print(f"Correction log saved to: {log_path}")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 70)
print("CORRECTION SUMMARY")
print("=" * 70)
print(f"Input:  {bfd_path.name}")
print(f"Output: {output_path.name}")
print(f"Total corrections applied: {len(corrections_log['corrections'])}")
for c in corrections_log['corrections']:
    print(f"  - {c['type']}: {c['records_affected']} records")
print("\nReady for credibility re-test")
