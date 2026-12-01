"""Checks that every order-book snapshot is a valid book.

Usage, from the repo root:
    python -m src.checks.book_validity

Prices are rebuilt from the data as price_k = midpoint * (1 + distance_k), and
each snapshot is checked for the following:

  bad values      no NaN, inf or NULL in any numeric column.
  negative flows  no negative notionals, flows, buys or sells.
  mid/spread      the midpoint and spread are both above 0.
  signs           bid distances are below 0 and ask distances above 0.
  crossed         the best bid is below the best ask.
  spread          the `spread` column equals the best ask - the best bid.
  order           bid prices strictly fall with level, and ask prices strictly rise.
  tick grid       every level price is a whole number of ticks.
  empty levels    levels with zero resting notional, which is not necessarily a failure.

The checks run on all rows, including restart warm-up rows, because the warm-up
only distorts the flow columns and not the book state.
"""

import sys

import duckdb

from src.ingest.load import lob_view

LEVELS = range(15)
SIDES = ("bids", "asks")
# Coinbase's quote increments (the minimum price step) for these products.
TICK = {"BTC": 0.01, "ETH": 0.01, "ADA": 0.0001}
# Rebuilt prices carry floating-point error, so 1% of a tick is allowed.
TICK_TOL = 0.01

# Each entry is (column name, whether a non-zero count is a failure).
CHECKS = [
    ("bad_values", True),
    ("negative_flows", True),
    ("nonpositive_mid_spread", True),
    ("wrong_sign", True),
    ("crossed_or_locked", True),
    ("spread_mismatch", True),
    ("bid_levels_out_of_order", True),
    ("ask_levels_out_of_order", True),
    ("off_tick_grid", True),
    ("rows_with_empty_level", False),
]


def each_level(template: str, joiner: str) -> str:
    """Repeat a SQL fragment for every side and level, for example '{s}_notional_{k} < 0'."""
    return joiner.join(template.format(s=s, k=k) for s in SIDES for k in LEVELS)


def build_query(con: duckdb.DuckDBPyConnection) -> str:
    double_cols = [n for n, t, *_ in con.execute("DESCRIBE lob").fetchall() if t == "DOUBLE" and n != "dt_prev"]
    flow_cols = [c for c in double_cols if c in ("buys", "sells") or "notional" in c]
    off_grid = "abs({s}_px_{k} / tick - round({s}_px_{k} / tick))"

    return f"""
    WITH p AS (
        SELECT *,
               {each_level("midpoint * (1 + {s}_distance_{k}) AS {s}_px_{k}", ", ")},
               CASE symbol {" ".join(f"WHEN '{s}' THEN {t}" for s, t in TICK.items())} END AS tick
        FROM lob
    )
    SELECT
        symbol,
        count(*) AS rows,
        count(*) FILTER (WHERE {" OR ".join(f"{c} IS NULL OR isnan({c}) OR isinf({c})" for c in double_cols)})
            AS bad_values,
        count(*) FILTER (WHERE {" OR ".join(f"{c} < 0" for c in flow_cols)}) AS negative_flows,
        count(*) FILTER (WHERE midpoint <= 0 OR spread <= 0) AS nonpositive_mid_spread,
        count(*) FILTER (WHERE {" OR ".join(f"bids_distance_{k} >= 0 OR asks_distance_{k} <= 0" for k in LEVELS)})
            AS wrong_sign,
        count(*) FILTER (WHERE bids_px_0 >= asks_px_0) AS crossed_or_locked,
        count(*) FILTER (WHERE abs((asks_px_0 - bids_px_0) - spread) > tick / 2) AS spread_mismatch,
        count(*) FILTER (WHERE {" OR ".join(f"bids_px_{k} <= bids_px_{k + 1}" for k in LEVELS[:-1])})
            AS bid_levels_out_of_order,
        count(*) FILTER (WHERE {" OR ".join(f"asks_px_{k} >= asks_px_{k + 1}" for k in LEVELS[:-1])})
            AS ask_levels_out_of_order,
        count(*) FILTER (WHERE {each_level(off_grid + f" > {TICK_TOL}", " OR ")}) AS off_tick_grid,
        max(greatest({each_level(off_grid, ", ")})) AS max_off_grid_ticks,
        count(*) FILTER (WHERE {each_level("{s}_notional_{k} = 0", " OR ")}) AS rows_with_empty_level,
        [{each_level("count(*) FILTER (WHERE {s}_notional_{k} = 0)", ", ")}] AS empty_by_level
    FROM p
    GROUP BY symbol
    ORDER BY symbol
    """


def main() -> None:
    con = duckdb.connect()
    lob_view(con)
    result = con.execute(build_query(con))
    names = [d[0] for d in result.description]
    failed = False

    for row in result.fetchall():
        r = dict(zip(names, row))
        print(f"\n{r['symbol']}  ({r['rows']:,} rows)")
        for check, is_failure in CHECKS:
            n = r[check]
            status = ("FAIL" if is_failure else "INFO") if n else "pass"
            failed |= bool(n) and is_failure
            print(f"  {status:<5} {check:<26} {n:>9,}  ({100 * n / r['rows']:.3f}%)")
        print(f"        max distance from tick grid: {r['max_off_grid_ticks']:.4f} ticks")
        empty = r["empty_by_level"]
        print("        empty rows by level (bids 0-14):", empty[:15])
        print("        empty rows by level (asks 0-14):", empty[15:])

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
