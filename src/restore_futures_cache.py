"""Restore and validate the versioned futures data cache without WRDS."""

import json
import subprocess
from pathlib import Path

from datastream_config import (
    RAW_DIR,
    MANIFEST_FILE,
    load_series_map,
    raw_path,
)
from pull_datastream_futures import (
    is_cached,
    series_spec,
    window,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_COMMIT = "51da6a1c170eff88a72f54906102c6909e871e00"


def validate_cache():
    """Return series IDs whose cached files are missing or invalid."""
    if not MANIFEST_FILE.exists():
        return load_series_map()["series_id"].tolist()

    manifest = json.loads(MANIFEST_FILE.read_text())
    records = manifest.get("files", {})
    start_date, end_date = window()

    invalid = []

    for row in load_series_map().itertuples(index=False):
        spec = series_spec(row, start_date, end_date)
        path = raw_path(row.series_id)

        if not is_cached(
            path, spec, records.get(row.series_id, {})
        ):
            invalid.append(row.series_id)

    return invalid


def restore_file(commit, relative_path, destination):
    """Restore a single file from the pinned Git data commit."""
    content = subprocess.check_output(
        ["git", "show", f"{commit}:{relative_path}"],
        cwd=ROOT,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )
    temporary.write_bytes(content)
    temporary.replace(destination)


def restore():
    """Restore the shared raw cache without connecting to WRDS."""
    if DATA_COMMIT is None:
        raise RuntimeError(
            "The shared data snapshot has not been published yet."
        )

    # Fetch the dedicated data branch if the pinned commit
    # is not already available locally.
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{DATA_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )

    if result.returncode != 0:
        subprocess.run(
            ["git", "fetch", "origin", "data"],
            cwd=ROOT,
            check=True,
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    restore_file(
        DATA_COMMIT,
        "_data/futures/source_manifest.json",
        MANIFEST_FILE,
    )

    invalid = validate_cache()

    for series_id in invalid:
        restore_file(
            DATA_COMMIT,
            f"_data/futures/raw/{series_id}.parquet",
            raw_path(series_id),
        )
        print(f"Restored: {series_id}")

    remaining = validate_cache()

    if remaining:
        raise RuntimeError(
            f"Invalid cached series: {remaining}"
        )

    print("Shared futures cache validated successfully.")


if __name__ == "__main__":
    restore()