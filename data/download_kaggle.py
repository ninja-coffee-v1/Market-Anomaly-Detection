"""Download the raw limit-order-book datasets from Kaggle.

Usage
-----
    python data/download_kaggle.py --list      # show files + sizes, download nothing
    python data/download_kaggle.py             # download (skips if already present)
    python data/download_kaggle.py --force     # re-download from scratch

What it does, step by step
--------------------------
1. Authenticates with the Kaggle API using your token: either the file
   ~/.kaggle/access_token or the KAGGLE_API_TOKEN environment variable
2. Downloads the dataset archive into data/raw/<name>/ and unzips it.
3. Writes data/raw/<name>/MANIFEST.json recording every file's size and
   SHA-256 hash plus when it was fetched. This lets you prove later that
   your results came from exactly these bytes, and spot it if Kaggle
   silently publishes a new version of the dataset.

Raw data is never committed to git (see .gitignore).
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# The datasets this project uses. Key = local folder name, value = Kaggle slug
# (the "owner/dataset-name" part of the dataset's URL).
DATASETS = {
    "coinbase_lob": "martinsn/high-frequency-crypto-limit-order-book-data",
}

RAW_DIR = Path(__file__).resolve().parent / "raw"


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file in 1 MB chunks so multi-GB CSVs don't have to fit in RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def bytes_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB" #Probably won't happen, but just in case


def get_api():
    # Imported here so `--help` works even before the kaggle package is installed.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        sys.exit(f"Import failed ({e}): run `pip install -r requirements.txt`")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:  # the library raises a bare OSError/ValueError
        sys.exit(
            f"Kaggle authentication failed ({e})"
        )
    return api


def list_files(api, slug: str) -> None:
    result = api.dataset_list_files(slug)
    total = 0
    print(f"\n{slug}")
    for f in result.files:
        total += f.total_bytes
        print(f"  {f.name:<40} {bytes_size(f.total_bytes):>10}")
    if total:
        print(f"  {'TOTAL (uncompressed)':<40} {bytes_size(total):>10}")


def download(api, name: str, slug: str, force: bool) -> None:
    dest = RAW_DIR / name
    manifest_path = dest / "MANIFEST.json"

    # Idempotent: a finished download leaves a manifest, so re-running is a no-op.
    if manifest_path.exists() and not force:
        print(f"[skip] {name}: already downloaded (use --force to refetch)")
        return

    dest.mkdir(parents=True, exist_ok=True)
    print(f"[download] {slug} -> {dest}")
    api.dataset_download_files(slug, path=str(dest), unzip=True, quiet=False)

    print("[hash] computing SHA-256 of every file...")
    files = sorted(p for p in dest.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {
        "kaggle_slug": slug,
        "source_url": f"https://www.kaggle.com/datasets/{slug}",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [
            {
                "path": p.relative_to(dest).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256_of(p),
            }
            for p in files
        ],
    }
    # Written last, so its presence means the download fully completed.
    manifest_path.write_text(json.dumps(manifest, indent=2))

    total = sum(f["bytes"] for f in manifest["files"])
    print(f"[done] {len(files)} files, {bytes_size(total)} -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list remote files and sizes only")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    api = get_api()
    for name, slug in DATASETS.items():
        if args.list:
            list_files(api, slug)
        else:
            download(api, name, slug, args.force)


if __name__ == "__main__":
    main()
