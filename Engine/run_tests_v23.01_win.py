"""
Run credibility tests on BFD V23.01 (Windows version)
"""
import sys
sys.path.insert(0, r"C:\Users\RoyT6\Downloads\Credibility\Engine")

from common_sense_test import CommonSenseTestSuite, save_report, print_report_summary
from pathlib import Path
from datetime import datetime

print("=" * 70)
print("CREDIBILITY TEST - BFD V23.01")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 70)

bfd_path = Path(r"C:\Users\RoyT6\Downloads\BFD_V23.01.parquet")
print(f"\nTesting: {bfd_path.name}")

# Run test suite
suite = CommonSenseTestSuite()
report = suite.run_all_tests(bfd_path)

# Save report to specific file
output_file = Path(r"C:\Users\RoyT6\Downloads\Credibility\Engine\test_report_BFD_V23.10.json")
import json
from dataclasses import asdict

with open(output_file, 'w') as f:
    json.dump(asdict(report), f, indent=2, default=str)
print(f"Report saved to: {output_file}")

# Print summary
print_report_summary(report)
