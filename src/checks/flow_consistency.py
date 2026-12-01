"""Checks that the flow columns are consistent with the book and with each other.

Usage, from the repo root:
    python -m src.checks.flow_consistency

What these checks expect follows from how the recorder that produced the
dataset (sadighian/crypto-rl) builds the columns:

  * buys and sells add up every Coinbase `match` message (a fill against a
    resting ask is a buy, and a fill against a resting bid is a sell).
  * {side}_market/limit/cancel_notional_k are counters stored on each price
    level. When a level is emptied, the level object is deleted together with
    its counters, so fills and cancels at levels used up within the second are
    lost. The per-level flows are therefore a lower bound on the true activity,
    and miss most of it precisely when the best level is swept.

The checks use non-warm-up rows and consecutive seconds only:

  direction  buys >= ask-side market fills and sells >= bid-side fills, on
             every row. A swapped convention would break this immediately.
  timing     When the best price is unchanged, the change in notional_0
             matches limit - cancel - market from the same row far more often
             than from the next row, because each row's flows cover the second
             leading up to its snapshot.
  coverage   The share of traded volume visible in market_notional, which is
             reported for information only.
"""

import sys

import duckdb

from src.ingest.load import lob_view

LEVELS = range(15)
TOL_ABS = 0.05        # In USD, as values are stored as float32 and rounded to cents.
# This was initially $0.05 alone, but that caused errors at around $2M because of float32 rounding.
TOL_F32 = 1e-6        # A relative tolerance for comparing large values.
TOL_REL = 0.01        # 1% of the level's notional, for the accounting identity.
MIN_SAME_ROW = 0.80   # Same-row accounting must match at least this often,
MAX_NEXT_ROW = 0.20   # and the next-row alternative no more often than this.


def total(col: str) -> str:
    return " + ".join(f"{col}_{k}" for k in LEVELS)


def side_px(side: str) -> str:
    return f"round(midpoint * (1 + {side}_distance_0), 6)"


QUERY = f"""
WITH base AS (
    SELECT symbol, src_row, exclude, dt_prev, buys, sells,
           {total('asks_market_notional')} AS ask_fills,
           {total('bids_market_notional')} AS bid_fills,
           {side_px('bids')} AS bpx, {side_px('asks')} AS apx,
           bids_notional_0 AS bn, asks_notional_0 AS an,
           bids_limit_notional_0 - bids_cancel_notional_0 - bids_market_notional_0 AS bflow,
           asks_limit_notional_0 - asks_cancel_notional_0 - asks_market_notional_0 AS aflow
    FROM lob
),
w AS (
    SELECT *,
           lag(bpx) OVER s AS pbpx, lag(apx) OVER s AS papx,
           lag(bn) OVER s AS pbn, lag(an) OVER s AS pan,
           lead(bflow) OVER s AS nbflow, lead(aflow) OVER s AS naflow,
           lead(dt_prev) OVER s AS ndt
    FROM base
    WINDOW s AS (PARTITION BY symbol ORDER BY src_row)
),
acc AS (  -- accounting identity at level 0, best price unchanged, book changed
    SELECT symbol, bn - pbn AS d, bflow AS same, nbflow AS nxt, greatest(bn, pbn) AS size
    FROM w WHERE NOT exclude AND dt_prev < 1.5 AND ndt < 1.5 AND bpx = pbpx AND abs(bn - pbn) > 0.01
    UNION ALL
    SELECT symbol, an - pan, aflow, naflow, greatest(an, pan)
    FROM w WHERE NOT exclude AND dt_prev < 1.5 AND ndt < 1.5 AND apx = papx AND abs(an - pan) > 0.01
),
acc_stats AS (
    SELECT symbol,
           avg((abs(d - same) <= greatest({TOL_ABS}, {TOL_REL} * size))::INT) AS same_row_match,
           avg((abs(d - nxt) <= greatest({TOL_ABS}, {TOL_REL} * size))::INT) AS next_row_match
    FROM acc GROUP BY symbol
),
dir_stats AS (
    SELECT symbol,
           count(*) FILTER (WHERE buys < ask_fills - greatest({TOL_ABS}, {TOL_F32} * ask_fills))
               AS buys_below_ask_fills,
           count(*) FILTER (WHERE sells < bid_fills - greatest({TOL_ABS}, {TOL_F32} * bid_fills))
               AS sells_below_bid_fills,
           count(*) FILTER (WHERE buys < bid_fills - greatest({TOL_ABS}, {TOL_F32} * bid_fills))
               AS buys_below_bid_fills_if_swapped,
           sum(ask_fills) / sum(buys) AS buy_coverage,
           sum(bid_fills) / sum(sells) AS sell_coverage
    FROM base WHERE NOT exclude GROUP BY symbol
)
SELECT * FROM dir_stats JOIN acc_stats USING (symbol) ORDER BY symbol
"""


def main() -> None:
    con = duckdb.connect()
    lob_view(con)
    result = con.execute(QUERY)
    names = [d[0] for d in result.description]
    failed = False

    def report(ok: bool | None, label: str, value: str) -> None:
        nonlocal failed
        status = "INFO" if ok is None else ("pass" if ok else "FAIL")
        failed |= ok is False
        print(f"  {status:<5} {label:<44} {value}")

    for row in result.fetchall():
        r = dict(zip(names, row))
        print(f"\n{r['symbol']}")
        report(r["buys_below_ask_fills"] == 0, "direction: buys >= ask-side fills", f"{r['buys_below_ask_fills']:,} violations")
        report(r["sells_below_bid_fills"] == 0, "direction: sells >= bid-side fills", f"{r['sells_below_bid_fills']:,} violations")
        report(r["same_row_match"] >= MIN_SAME_ROW, "timing: accounting matches same-row flows",
               f"{100 * r['same_row_match']:.1f}%  (need >= {100 * MIN_SAME_ROW:.0f}%)")
        report(r["next_row_match"] <= MAX_NEXT_ROW, "timing: accounting matches next-row flows",
               f"{100 * r['next_row_match']:.1f}%  (need <= {100 * MAX_NEXT_ROW:.0f}%)")
        report(None, "coverage: buys visible in ask market_notional", f"{100 * r['buy_coverage']:.1f}%")
        report(None, "coverage: sells visible in bid market_notional", f"{100 * r['sell_coverage']:.1f}%")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
