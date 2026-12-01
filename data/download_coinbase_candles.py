"""Downloads the official 1-minute Coinbase candles covering the order-book dataset.

Usage:
    python data/download_coinbase_candles.py           # skipped if already present
    python data/download_coinbase_candles.py --force

These are used as an independent reference for the Kaggle order-book data.
Coinbase builds the candles from its own trade records, so they check our
prices, clock and traded volume against something the dataset's recorder never
touched.

The source is the Coinbase Exchange public REST API, which needs no account or key:
    GET https://api.exchange.coinbase.com/products/{product}/candles
It returns at most 300 candles per request, as [time, low, high, open, close,
volume], where `time` is the start of the minute (Unix seconds, UTC) and the
volume is in the base currency (for example BTC).

The output is data/raw/coinbase_candles/{SYMBOL}_1min.csv, plus MANIFEST.json.
"""

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

PRODUCTS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "ADA": "ADA-USD"}
# The order-book data runs from 2021-04-07 11:32 to 2021-04-19 09:54 UTC, padded here by an hour.
START = datetime(2021, 4, 7, 10, 0, tzinfo=timezone.utc)
END = datetime(2021, 4, 19, 11, 0, tzinfo=timezone.utc)
MAX_CANDLES = 300
PAUSE_S = 0.25  # Stays well under the public rate limit.

OUT_DIR = Path(__file__).resolve().parent / "raw" / "coinbase_candles"
URL = "https://api.exchange.coinbase.com/products/{product}/candles?granularity=60&start={start}&end={end}"


def fetch(product: str, start: datetime, end: datetime) -> list[list[float]]:
    url = URL.format(product=product, start=start.isoformat(), end=end.isoformat())
    # Coinbase rejects requests without a User-Agent, so a generic one is used.
    req = urllib.request.Request(url, headers={"User-Agent": "lob-research-script"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def download_symbol(symbol: str, product: str) -> Path:
    candles: dict[int, list[float]] = {}
    window = timedelta(minutes=MAX_CANDLES)
    t = START
    while t < END:
        t_end = min(t + window, END)
        for c in fetch(product, t, t_end):
            candles[int(c[0])] = c  # Keyed by minute, as adjacent windows share an edge.
        t = t_end
        time.sleep(PAUSE_S)

    path = OUT_DIR / f"{symbol}_1min.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "low", "high", "open", "close", "volume"])
        for ts in sorted(candles):  # The API returns the newest first, so they are sorted oldest first.
            w.writerow(candles[ts])
    expected = int((END - START).total_seconds() // 60)
    print(f"[done] {symbol}: {len(candles):,} candles of {expected:,} minutes "
          f"(minutes with no trades have no candle)")
    return path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    manifest_path = OUT_DIR / "MANIFEST.json"
    if manifest_path.exists() and not args.force:
        print("[skip] candles already downloaded (use --force to refetch)")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [download_symbol(s, p) for s, p in PRODUCTS.items()]
    manifest = {
        "source": "https://api.exchange.coinbase.com/products/{product}/candles?granularity=60",
        "range_utc": [START.isoformat(), END.isoformat()],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [{"path": p.name, "bytes": p.stat().st_size, "sha256": sha256_of(p)} for p in paths],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))  # Written last, so its presence means it completed.


if __name__ == "__main__":
    main()
