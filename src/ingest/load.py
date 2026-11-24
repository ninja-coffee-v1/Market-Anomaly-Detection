"""Load the 1-second order-book Parquet data with recording-gap annotations.

Every analysis should read the data through `lob_view`, so the gap handling
is defined once, here.

    import duckdb
    from src.ingest.load import lob_view

    con = duckdb.connect()
    lob_view(con)
    df = con.sql("SELECT * FROM lob WHERE symbol = 'BTC' AND NOT exclude").df()

Columns added to the raw data
-----------------------------
dt_prev             seconds since the previous row (NULL for the first row)
rows_since_restart  0 for the first row after a recording gap (or the very
                    first row of the recording), 1 for the next row, ...
exclude             TRUE for the first WARMUP_ROWS rows after a restart. Their
                    flow columns are distorted by the recorder reconnecting
                    (trades and cancels near zero, limit orders inflated), so
                    they are kept in the data but excluded from training,
                    evaluation and anomaly injection.
secs_since_4h       seconds since the last 00/04/08/12/16/20:00 UTC mark. The
                    recorder restarts just before each mark, and the minutes
                    after it are also unusually active (4-hour candle closes,
                    funding times elsewhere), so alerts are checked against this.
"""

import duckdb

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARQUET_GLOB = (ROOT / "data" / "processed" / "lob_1s" / "**" / "*.parquet").as_posix()

GAP_SECONDS = 1.5   # a step longer than this between rows counts as a recording gap
# Rows after a restart whose flow columns are unreliable. BTC records almost no
# flows for ~19 rows, then a catch-up burst; 60 covers that for every coin.
# This is noted for future training and evaluation, but not removed from the data.
WARMUP_ROWS = 60


def lob_view(con: duckdb.DuckDBPyConnection, name: str = "lob") -> None:
    """Create (or replace) a view over the order-book data with gap annotations."""
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW {name} AS
        WITH base AS (
            SELECT *,
                   epoch(system_time)
                     - epoch(lag(system_time) OVER (PARTITION BY symbol ORDER BY src_row)) AS dt_prev
            FROM read_parquet('{PARQUET_GLOB}', hive_partitioning = true)
        ),
        marked AS (
            SELECT *,
                   -- The start of the recording is treated like a restart too.
                   CASE WHEN dt_prev IS NULL OR dt_prev > {GAP_SECONDS} THEN src_row END AS restart_row
            FROM base
        ),
        filled AS (
            SELECT *,
                   src_row - max(restart_row) OVER (PARTITION BY symbol ORDER BY src_row)
                       AS rows_since_restart
            FROM marked
        )
        SELECT * EXCLUDE (restart_row),
               rows_since_restart < {WARMUP_ROWS} AS exclude,
               CAST(floor(epoch(system_time)) AS BIGINT) % 14400 AS secs_since_4h
        FROM filled
        """
    )
