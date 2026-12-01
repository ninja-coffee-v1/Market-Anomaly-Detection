"""Compares the order-book data with Coinbase's official 1-minute candles.

Usage, from the repo root, after `python data/download_coinbase_candles.py`:
    python -m src.checks.external_candles

Coinbase builds the candles from its own trade records, independently of the
recorder that produced the order-book dataset. The checks for each coin are:

  clock    Our timestamps are shifted by -90 to +90 s to find the shift at
           which our per-minute traded volume best correlates with Coinbase's.
           A timezone or clock error would show up as a large best shift.
  price    The median |our last mid of each minute - Coinbase close|, in bp.
  volume   Our total buys + sells against Coinbase volume x price, with the
           rows that `lob_view` flags as `repeated` removed (recorder stall
           copies, which double-count trades). This tests the exact exclusion
           that training and evaluation use.
"""

import sys
from pathlib import Path

import duckdb

from src.ingest.load import lob_view

CANDLES = (Path(__file__).resolve().parents[2] / "data" / "raw" / "coinbase_candles" / "*_1min.csv").as_posix()
SHIFTS = list(range(-90, 91, 15)) + list(range(-5, 6))
MAX_CLOCK_SHIFT_S = 5      # The best-matching shift must be within this.
MAX_PRICE_DIFF_BP = 5      # The median |mid - close| must be below this.
MAX_VOLUME_DIFF = 0.02     # The de-duplicated total volume must be within 2% of Coinbase's.


def prepare(con: duckdb.DuckDBPyConnection) -> None:
    lob_view(con)
    con.execute("""
        CREATE TEMP TABLE ours AS
        SELECT symbol, epoch(system_time) AS ts, midpoint, buys + sells AS usd, repeated
        FROM lob
    """)
    con.execute(f"""
        CREATE TEMP TABLE candles AS
        SELECT regexp_extract(filename, '(BTC|ETH|ADA)_1min', 1) AS symbol, time AS m, close,
               volume * (open + close) / 2 AS usd
        FROM read_csv('{CANDLES}', filename = true)
    """)


def best_clock_shift(con: duckdb.DuckDBPyConnection, symbol: str) -> tuple[int, float]:
    corrs = []
    for shift in sorted(set(SHIFTS)):
        (c,) = con.execute(f"""
            WITH o AS (SELECT floor((ts + {shift}) / 60) * 60 AS m, sum(usd) AS v
                       FROM ours WHERE symbol = ? AND NOT repeated GROUP BY m)
            SELECT corr(o.v, c.usd) FROM o JOIN candles c ON c.symbol = ? AND c.m = o.m
        """, [symbol, symbol]).fetchone()
        corrs.append((c, shift))
    corr, shift = max(corrs)
    return shift, corr


def price_and_volume(con: duckdb.DuckDBPyConnection, symbol: str) -> tuple[float, float, float]:
    return con.execute("""
        WITH o AS (SELECT floor(ts / 60) * 60 AS m, arg_max(midpoint, ts) AS last_mid, count(*) AS n
                   FROM ours WHERE symbol = ? GROUP BY m),
             v AS (SELECT sum(usd) AS all_usd, sum(usd) FILTER (WHERE NOT repeated) AS dedup_usd
                   FROM ours WHERE symbol = ?),
             cv AS (SELECT sum(c.usd) AS usd FROM candles c
                    WHERE c.symbol = ? AND c.m BETWEEN (SELECT min(ts) FROM ours WHERE symbol = ?)
                                                    AND (SELECT max(ts) FROM ours WHERE symbol = ?) - 60)
        SELECT (SELECT median(1e4 * abs(o.last_mid - c.close) / c.close)
                FROM o JOIN candles c ON c.symbol = ? AND c.m = o.m WHERE o.n >= 59),
               (SELECT all_usd FROM v) / (SELECT usd FROM cv),
               (SELECT dedup_usd FROM v) / (SELECT usd FROM cv)
    """, [symbol] * 6).fetchone()


def main() -> None:
    con = duckdb.connect()
    prepare(con)
    failed = False

    for symbol in ("ADA", "BTC", "ETH"):
        shift, corr = best_clock_shift(con, symbol)
        price_bp, vol_all, vol_dedup = price_and_volume(con, symbol)
        checks = [
            (abs(shift) <= MAX_CLOCK_SHIFT_S, "clock: best-matching shift",
             f"{shift:+d} s (volume corr {corr:.3f}; need within +/-{MAX_CLOCK_SHIFT_S} s)"),
            (price_bp < MAX_PRICE_DIFF_BP, "price: median |last mid - close|",
             f"{price_bp:.2f} bp (need < {MAX_PRICE_DIFF_BP} bp)"),
            (None, "volume: ours / Coinbase, all rows", f"{vol_all:.4f}"),
            (abs(vol_dedup - 1) <= MAX_VOLUME_DIFF, "volume: ours / Coinbase, repeats removed",
             f"{vol_dedup:.4f} (need within {100 * MAX_VOLUME_DIFF:.0f}%)"),
        ]
        print(f"\n{symbol}")
        for ok, label, value in checks:
            failed |= ok is False
            status = "INFO" if ok is None else ("pass" if ok else "FAIL")
            print(f"  {status:<5} {label:<42} {value}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
