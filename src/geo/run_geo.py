"""Run the geo-experiment half end to end:  python src/geo/run_geo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geo_experiment
import power_analysis
import cancellation_analysis


def main() -> None:
    print("=" * 72)
    print("GEO EXPERIMENT — does ad spend increase bookings?")
    print("=" * 72)
    geo_experiment.main()

    print("\n" + "=" * 72)
    print("DESIGN ANALYSIS — was the experiment powered to detect the effect?")
    print("=" * 72)
    power_analysis.main()

    print("\n" + "=" * 72)
    print("CANCELLATION ANALYSIS — which lever should we experiment on next?")
    print("=" * 72)
    cancellation_analysis.main()


if __name__ == "__main__":
    main()
