"""Run both analyses end-to-end:  python run_all.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import geo_experiment
import power_analysis
import cancellation_analysis

print("=" * 72)
print("1) GEO EXPERIMENT (A/B test) — does ad spend increase bookings?")
print("=" * 72)
geo_experiment.main()

print("\n" + "=" * 72)
print("2) DESIGN ANALYSIS — was the experiment powered to detect the effect?")
print("=" * 72)
power_analysis.main()

print("\n" + "=" * 72)
print("3) CANCELLATION ANALYSIS — will reducing lead time reduce cancellations?")
print("=" * 72)
cancellation_analysis.main()
