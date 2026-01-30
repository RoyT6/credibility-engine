"""
Run credibility tests on BFD V23.01 with GPU acceleration
"""
import sys
sys.path.insert(0, "/mnt/c/Users/RoyT6/Downloads/Credibility/Engine")

from common_sense_test import CommonSenseTestSuite, save_report, print_report_summary
from pathlib import Path
from datetime import datetime

print("=" * 70)
print("CREDIBILITY TEST - BFD V23.01")
print(f"Timestamp: {datetime.now().isoformat()}")
print("=" * 70)

bfd_path = Path("/mnt/c/Users/RoyT6/Downloads/BFD_V23.01.parquet")
print(f"\nTesting: {bfd_path.name}")

# Run test suite
suite = CommonSenseTestSuite()
report = suite.run_all_tests(str(bfd_path))

# Save report
output_path = Path("/mnt/c/Users/RoyT6/Downloads/Credibility/Engine")
save_report(report, output_path)

# Print summary
print_report_summary(report)

print(f"\nReport saved to: {output_path / f'test_report_{bfd_path.stem}.json'}")
