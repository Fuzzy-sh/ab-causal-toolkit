"""Run every analysis in the toolkit.

    python run_all.py                    # both halves
    python run_all.py --user             # user-level A/B + observational causal only
    python run_all.py --geo              # geo-level experiment + design analysis only
    python run_all.py --user --n 100000  # unrecognised flags pass through to analyze.py

The two halves answer the same question — *did the change cause the movement?* — under
different constraints on what can be randomised:

  user-level   randomise individuals; if randomisation is impossible or broken, adjust for
               measured confounders (propensity, IPW, AIPW)
  geo-level    randomise whole markets, because per-user attribution is unavailable; then
               lean on the pre-period for precision, and check the design is powered at all
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "geo"))


def run_user_level(passthrough: list[str]) -> None:
    """analyze.py owns its own CLI (--n / --seed / --save), so hand it a clean argv."""
    import analyze
    saved = sys.argv
    sys.argv = [saved[0]] + passthrough
    try:
        analyze.main()
    finally:
        sys.argv = saved


def run_geo_level() -> None:
    import run_geo
    run_geo.main()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", action="store_true", help="user-level A/B + causal only")
    ap.add_argument("--geo", action="store_true", help="geo-level experiment only")
    args, passthrough = ap.parse_known_args()   # remaining flags go to analyze.py

    both = not (args.user or args.geo)

    if args.user or both:
        print("#" * 72)
        print("# PART 1 — USER-LEVEL: A/B test, and causal adjustment when it breaks")
        print("#" * 72)
        run_user_level(passthrough)

    if args.geo or both:
        print("\n" + "#" * 72)
        print("# PART 2 — GEO-LEVEL: when per-user attribution is impossible")
        print("#" * 72)
        run_geo_level()


if __name__ == "__main__":
    main()
