"""Download the real Hotel Booking Demand dataset (used for the causal-inference half).

Source: Antonio, Almeida & Nunes (2019), via the TidyTuesday mirror.
Saved to data/hotel_cancellation.csv (gitignored — ~16 MB).
"""
from pathlib import Path
import urllib.request

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
DATA = Path(__file__).resolve().parents[1] / "data"
DEST = DATA / "hotel_cancellation.csv"


def ensure_hotel_cancellation() -> Path:
    """Download the dataset if it isn't already present; return its path."""
    DATA.mkdir(exist_ok=True)
    if not DEST.exists():
        print(f"downloading hotel_cancellation.csv -> {DEST}")
        urllib.request.urlretrieve(URL, DEST)
    return DEST


if __name__ == "__main__":
    p = ensure_hotel_cancellation()
    print("ready:", p, f"({p.stat().st_size/1e6:.1f} MB)")
