"""Converts the raw 1-second order-book CSVs to Parquet, partitioned by symbol and day.

Usage
-----
    python src/ingest/to_parquet.py            # converts any symbol not yet converted
    python src/ingest/to_parquet.py --force    # rebuilds everything

The output uses Hive-style partitions, which DuckDB, pandas and polars all understand:

    data/processed/lob_1s/symbol=BTC/date=2021-04-07/data_0.parquet
                                     date=2021-04-08/...

It can be read back with, for example:

    duckdb.sql("SELECT * FROM read_parquet('data/processed/lob_1s/**/*.parquet',
                                          hive_partitioning = true)")
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "coinbase_lob"
OUT_DIR = ROOT / "data" / "processed" / "lob_1s"
SYMBOLS = ("BTC", "ETH", "ADA")


def column_types(csv_path: Path) -> dict[str, str]:
    # Every column's type is declared explicitly, so DuckDB does not have to guess from a sample.
    with csv_path.open() as f:
        header = f.readline().rstrip("\n").split(",")
    if header[:2] != ["", "system_time"]:
        sys.exit(f"Unexpected header in {csv_path.name}: {header[:3]}")
    types = {"src_row": "BIGINT", "system_time": "TIMESTAMPTZ"}
    types.update({name: "DOUBLE" for name in header[2:]})
    return types


def check_raw_file(csv_path: Path) -> None:
    """Refuse to convert a file that does not match the download manifest."""
    manifest_path = RAW_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        sys.exit("No MANIFEST.json: run `python data/download_kaggle.py` first.")
    manifest = {f["path"]: f for f in json.loads(manifest_path.read_text())["files"]}
    entry = manifest.get(csv_path.name)
    if entry is None or entry["bytes"] != csv_path.stat().st_size:
        sys.exit(f"{csv_path.name} is missing or differs from the manifest; re-download it.")


def convert(con: duckdb.DuckDBPyConnection, symbol: str, force: bool) -> None:
    csv_path = RAW_DIR / f"{symbol}_1sec.csv"
    final_dir = OUT_DIR / f"symbol={symbol}"
    if final_dir.exists() and not force:
        print(f"[skip] {symbol}: already converted (use --force to rebuild)")
        return
    check_raw_file(csv_path)

    # Write to a temporary folder and only move it into place once complete, so that an error
    # cannot leave a half-finished Parquet directory behind.
    tmp_dir = OUT_DIR / f"_tmp_{symbol}"
    shutil.rmtree(tmp_dir, ignore_errors=True)

    t0 = time.perf_counter()
    # COPY returns the number of rows it read from the CSV and wrote out.
    (csv_rows,) = con.execute(
        f"""
        COPY (
            SELECT
                '{symbol}' AS symbol,
                CAST(system_time AS DATE) AS date,
                *
            FROM read_csv(?, header = true, columns = ?)
            -- Keep the exact file order. Sorting by time here would hide any
            -- out-of-order or duplicate timestamps from the sanity checks.
            ORDER BY src_row
        ) TO '{tmp_dir.as_posix()}' (
            FORMAT parquet,
            COMPRESSION zstd,
            PARTITION_BY (symbol, date)
        )
        """,
        [str(csv_path), column_types(csv_path)],
    ).fetchone()
    shutil.rmtree(final_dir, ignore_errors=True)
    (tmp_dir / f"symbol={symbol}").rename(final_dir)
    tmp_dir.rmdir()
    elapsed = time.perf_counter() - t0

    # Check that every CSV row made it into Parquet, and that each file is in CSV
    # order (src_row strictly increasing in the order the rows are stored).
    pq_rows, days, t_min, t_max, out_of_order = con.execute(
        f"""
        WITH t AS (
            SELECT date, system_time,
                   src_row - lag(src_row) OVER (PARTITION BY date ORDER BY file_row_number) AS step
            FROM read_parquet('{final_dir.as_posix()}/**/*.parquet',
                              hive_partitioning = true, file_row_number = true)
        )
        SELECT count(*), count(DISTINCT date), min(system_time), max(system_time),
               count(*) FILTER (WHERE step <= 0)
        FROM t
        """
    ).fetchone()
    if pq_rows != csv_rows:
        sys.exit(f"{symbol}: row count mismatch, CSV {csv_rows:,} vs Parquet {pq_rows:,}")
    if out_of_order:
        sys.exit(f"{symbol}: {out_of_order:,} rows stored out of CSV order")

    pq_bytes = sum(p.stat().st_size for p in final_dir.rglob("*.parquet"))
    csv_bytes = csv_path.stat().st_size
    print(
        f"[done] {symbol}: {pq_rows:,} rows, {days} days ({t_min} -> {t_max}), "
        f"{csv_bytes / 1e9:.2f} GB CSV -> {pq_bytes / 1e6:.0f} MB Parquet "
        f"({csv_bytes / pq_bytes:.1f}x smaller), {elapsed:.0f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild even if already converted")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # All timestamps are in UTC.
    con.execute("SET TimeZone = 'UTC'")
    # This originally used more than one thread, but that caused out-of-order rows
    # in the Parquet files, so a single thread is used to preserve the order.
    con.execute("SET threads = 1")
    for symbol in SYMBOLS:
        convert(con, symbol, args.force)


if __name__ == "__main__":
    main()