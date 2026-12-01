"""Reports recorder stalls and checks the most extreme seconds for glitches.

Usage, from the repo root:
    python -m src.checks.stalls_and_extremes

Stalls
    This uses the `repeated` flag from `lob_view` (see src/ingest/load.py for
    the definition), so the report covers exactly the rows that training and
    evaluation exclude. Consecutive repeated rows form one stall. The number of
    stalls, their lengths and the share of traded volume that the repeats
    double-count are reported for information.

Extreme seconds
    These are 1-second mid-price log returns above EXTREME_SD standard
    deviations. A glitch looks like a spike that reverses the next second with
    no trading behind it, whereas real moves come with heavy trading. Any
    second with the glitch signature is a failure.
"""

import sys

import duckdb

from src.ingest.load import GAP_SECONDS, lob_view

EXTREME_SD = 20      # A 1 s return counts as extreme above this many standard deviations.

STALL_QUERY = """
WITH runs AS (  -- consecutive repeated rows share the same (src_row - row_number)
    SELECT symbol, count(*) AS len, sum(buys + sells) AS dup_trades
    FROM (SELECT symbol, buys, sells,
                 src_row - row_number() OVER (PARTITION BY symbol ORDER BY src_row) AS grp
          FROM lob WHERE repeated)
    GROUP BY symbol, grp
),
volume AS (SELECT symbol, sum(buys + sells) AS trades FROM lob GROUP BY symbol)
SELECT symbol, count(*) AS stalls, sum(len) AS stall_rows, min(len) AS min_len, max(len) AS max_len,
       sum(dup_trades) / any_value(volume.trades) AS dup_trade_share
FROM runs JOIN volume USING (symbol)
GROUP BY symbol ORDER BY symbol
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
clean AS (SELECT * FROM r WHERE NOT exclude AND dt_prev <= {GAP_SECONDS}),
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
    stalls = {r[0]: r[1:] for r in con.execute(STALL_QUERY).fetchall()}
    extremes = {r[0]: r[1:] for r in con.execute(EXTREME_QUERY).fetchall()}
    failed = False

    for symbol in sorted(extremes):
        n_stalls, stall_rows, min_len, max_len, dup_share = stalls.get(symbol, (0, 0, None, None, 0.0))
        extreme, with_trades, reverting, glitch = extremes[symbol]
        failed |= glitch > 0
        print(f"\n{symbol}")
        print(f"  INFO  stalls (runs of repeated rows)        {n_stalls:>6,}  "
              f"covering {stall_rows:,} rows, lengths {min_len}-{max_len}")
        print(f"  INFO  trade volume on repeated rows (double-counted) {100 * dup_share:.1f}%")
        print(f"  INFO  extreme seconds (> {EXTREME_SD} sd)            {extreme:>6,}  "
              f"{with_trades:,} with trades, {reverting:,} reverse next second")
        print(f"  {'FAIL' if glitch else 'pass':<5} glitch signature (reversal, no trades) {glitch:>6,}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
