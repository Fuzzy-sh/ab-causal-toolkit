"""Run both analyses end-to-end:  python run_all.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import causal_inference
import geo_experiment_tbr

print("=" * 70)
print("1) CAUSAL INFERENCE  —  hotel_cancellation.csv  (observational)")
print("=" * 70)
causal_inference.main()

print("\n" + "=" * 70)
print("2) GEO EXPERIMENT (TBR)  —  hotel_booking_geo_experiment.csv  (randomized geos)")
print("=" * 70)
geo_experiment_tbr.main()
