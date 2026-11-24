"""Look for frozen-feed stalls and inspect the most extreme seconds.

Usage (from the repo root):
    python -m src.checks.stalls_and_extremes

Frozen stalls
    A row is "frozen" when it repeats the previous row exactly: the whole book
    (mid, all 30 distances and notionals) AND every flow column. When the
    stalled snapshot had non-zero flows, those flows are repeated on every
    frozen row, so trades get counted many times over (this was missed at
    first by requiring the flows to be zero). A run of STALL_MIN_ROWS or more
    frozen rows is a stall: the recorder stopped updating that coin while the
    market carried on. Stalls are reported (INFO).

Extreme seconds
    1-second mid-price log returns above EXTREME_SD standard deviations. A
    glitch looks like a spike that reverses the next second with NO trading
    behind it; real moves come with heavy trading. Any glitch-signature
    second is a FAIL.
"""

import sys

import duckdb

from src.ingest.load import lob_view

LEVELS = range(15)
SIDES = ("bids", "asks")
STALL_MIN_ROWS = 5 
EXTREME_SD = 20      # |1s return| above this many standard deviations


def stall_query() -> str:
    state = ", ".join(
        ["midpoint"] + [f"{s}_{c}_{k}" for s in SIDES for c in ("distance", "notional") for k in LEVELS]
    )
    flows = ", ".join(
        ["buys", "sells"] + [f"{s}_{c}_notional_{k}" for s in SIDES for c in ("limit", "cancel", "market") for k in LEVELS]
    )
    return f"""
    WITH x AS (
        SELECT symbol, src_row, buys + sells AS trades, hash({state}, {flows}) AS h FROM lob
    ),
    y AS (
        SELECT symbol, src_row, trades,
               coalesce(h = lag(h) OVER (PARTITION BY symbol ORDER BY src_row), false) AS frozen
        FROM x
    ),
    runs AS (  -- consecutive frozen rows share the same (src_row - row_number)
        SELECT symbol, count(*) AS len, sum(trades) AS dup_trades
        FROM (SELECT symbol, trades, src_row - row_number() OVER (PARTITION BY symbol ORDER BY src_row) AS grp
              FROM y WHERE frozen)
        GROUP BY symbol, grp
    )
    SELECT symbol,
           count(*) FILTER (WHERE len >= {STALL_MIN_ROWS}) AS stalls,
           sum(len) FILTER (WHERE len >= {STALL_MIN_ROWS}) AS stall_rows,
           min(len) FILTER (WHERE len >= {STALL_MIN_ROWS}) AS min_len,
           max(len) AS max_len,
           sum(dup_trades) / (SELECT sum(trades) FROM x WHERE x.symbol = runs.symbol) AS dup_trade_share
    FROM runs GROUP BY symbol ORDER BY symbol
    """


EXTREME_QUERY = f"""
WITH r AS (
    SELECT symbol, exclude, dt_prev, buys + sells AS trades,
           ln(midpoint / lag(midpoint) OVER s) AS ret,
           ln(lead(midpoint) OVER s / midpoint) AS next_ret,
           lead(buys + sells) OVER s AS next_trades
    FROM lob
    WINDOW s AS (PARTITION BY symbol ORDER BY src_row)
),
clean AS (SELECT * FROM r WHERE NOT exclude AND dt_prev < 1.5),
sd AS (SELECT symbol, stddev(ret) AS s FROM clean GROUP BY symbol),
ext AS (SELECT clean.* FROM clean JOIN sd USING (symbol) WHERE abs(ret) > {EXTREME_SD} * sd.s)
SELECT symbol,
       count(*) AS extreme,
       count(*) FILTER (WHERE trades > 0) AS with_trades,
       count(*) FILTER (WHERE sign(ret) <> sign(next_ret) AND abs(next_ret) > 0.5 * abs(ret)) AS reverting,
       count(*) FILTER (WHERE sign(ret) <> sign(next_ret) AND abs(next_ret) > 0.5 * abs(ret)
                          AND trades = 0 AND next_trades = 0) AS glitch_signature
FROM ext GROUP BY symbol ORDER BY symbol
"""


def main() -> None:
    con = duckdb.connect()
    lob_view(con)
    stalls = {r[0]: r[1:] for r in con.execute(stall_query()).fetchall()}
    extremes = {r[0]: r[1:] for r in con.execute(EXTREME_QUERY).fetchall()}
    failed = False

    for symbol in sorted(stalls):
        n_stalls, stall_rows, min_len, max_len, dup_share = stalls[symbol]
        extreme, with_trades, reverting, glitch = extremes[symbol]
        failed |= glitch > 0
        print(f"\n{symbol}")
        print(f"  INFO  stalls (>= {STALL_MIN_ROWS} frozen rows)          {n_stalls:>6,}  "
              f"covering {stall_rows or 0:,} rows, lengths {min_len}-{max_len}")
        print(f"  INFO  trade volume on repeated rows (double-counted) {100 * dup_share:.1f}%")
        print(f"  INFO  extreme seconds (> {EXTREME_SD} sd)            {extreme:>6,}  "
              f"{with_trades:,} with trades, {reverting:,} reverse next second")
        print(f"  {'FAIL' if glitch else 'pass':<5} glitch signature (reversal, no trades) {glitch:>6,}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
