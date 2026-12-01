"""Loads the 1-second order-book Parquet data with recording-artefact annotations.

Every analysis should read the data through `lob_view`, so that the handling of
recorder artefacts is defined once, here.

    import duckdb
    from src.ingest.load import lob_view

    con = duckdb.connect()
    lob_view(con)
    df = con.sql("SELECT * FROM lob WHERE symbol = 'BTC' AND NOT exclude").df()

Columns added to the raw data
-----------------------------
dt_prev             the seconds since the previous row (NULL for the first row).
rows_since_restart  0 for the first row after a recording gap (or the very
                    first row of the recording), 1 for the next row, and so on.
warmup              TRUE for the first WARMUP_ROWS rows after a restart, whose
                    flow columns are distorted by the recorder reconnecting
                    (trades and cancels are near zero and limit orders inflated).
repeated            TRUE when the row is a copy of the previous row produced by a
                    recorder stall, so the whole book and every flow column are
                    identical. Stalls last about 10 s and repeat the last
                    snapshot, flows included, so trades are counted many times
                    over (about 7% of BTC volume). A row counts as a copy when
                    the repeated flows are non-zero (identical non-zero flows
                    cannot be real), or when the run of repeats is at least
                    STALL_MIN_ROWS long. A short repeat with zero flows is a
                    genuinely quiet second and is kept, as is the first row of
                    a stall, which is real.
exclude             warmup OR repeated. These rows are kept in the data but are
                    excluded from training, evaluation and anomaly injection.
secs_since_4h       the seconds since the last 00/04/08/12/16/20:00 UTC mark. The
                    recorder restarts just before each mark, and the minutes
                    after it are also unusually active (4-hour candle closes, and
                    funding times on other venues), so alerts are checked
                    against this.
"""

from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
PARQUET_GLOB = (ROOT / "data" / "processed" / "lob_1s" / "**" / "*.parquet").as_posix()

GAP_SECONDS = 1.5   # A step longer than this between rows counts as a recording gap.
# Rows after a restart whose flow columns are unreliable. BTC records almost no
# flows for about 19 rows, followed by a catch-up burst, and 60 covers this for
# every coin. These rows are flagged for training and evaluation, but are not
# removed from the data.
WARMUP_ROWS = 60
# Zero-flow repeats in runs at least this long are treated as stalls.
STALL_MIN_ROWS = 5
# The recorder restarts just before each 00/04/08/12/16/20:00 UTC mark.
SECS_PER_4H = 14_400

_LEVELS = range(15)
_SIDES = ("bids", "asks")
_STATE = ["midpoint"] + [f"{s}_{c}_{k}" for s in _SIDES for c in ("distance", "notional") for k in _LEVELS]
_FLOWS = ["buys", "sells"] + [f"{s}_{c}_notional_{k}" for s in _SIDES for c in ("limit", "cancel", "market") for k in _LEVELS]


def lob_view(con: duckdb.DuckDBPyConnection, name: str = "lob") -> None:
    """Create, or replace, a view over the order-book data with the artefact annotations."""
    con.execute("SET TimeZone = 'UTC'")
    row_hash = f"hash({', '.join(_STATE + _FLOWS)})"
    con.execute(
        f"""
        CREATE OR REPLACE VIEW {name} AS
        WITH base AS (
            SELECT *,
                   epoch(system_time)
                     - epoch(lag(system_time) OVER w) AS dt_prev,
                   coalesce({row_hash} = lag({row_hash}) OVER w, false) AS same_as_prev,
                   {' + '.join(_FLOWS)} > 0 AS has_flow
            FROM read_parquet('{PARQUET_GLOB}', hive_partitioning = true)
            WINDOW w AS (PARTITION BY symbol ORDER BY src_row)
        ),
        marked AS (
            SELECT *,
                   -- The start of the recording is treated like a restart too.
                   CASE WHEN dt_prev IS NULL OR dt_prev > {GAP_SECONDS} THEN src_row END AS restart_row,
                   -- Each run of repeats shares an id: the count of non-repeats so far.
                   sum((NOT same_as_prev)::INT) OVER (PARTITION BY symbol ORDER BY src_row) AS run_id
            FROM base
        ),
        filled AS (
            SELECT *,
                   src_row - max(restart_row) OVER (PARTITION BY symbol ORDER BY src_row)
                       AS rows_since_restart,
                   count(*) FILTER (WHERE same_as_prev) OVER (PARTITION BY symbol, run_id) AS run_len
            FROM marked
        ),
        flagged AS (
            SELECT * EXCLUDE (restart_row, run_id, same_as_prev, has_flow, run_len),
                   rows_since_restart < {WARMUP_ROWS} AS warmup,
                   same_as_prev AND (has_flow OR run_len >= {STALL_MIN_ROWS}) AS repeated
            FROM filled
        )
        SELECT *,
               warmup OR repeated AS exclude,
               CAST(floor(epoch(system_time)) AS BIGINT) % {SECS_PER_4H} AS secs_since_4h
        FROM flagged
        """
    )
