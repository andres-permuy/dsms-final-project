"""Acquire original UCI data files and preserve their download provenance."""

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import PurePosixPath
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.data import DEFAULT_CONFIG, file_sha256, load_config


def download_dataset(config):
    """Download missing source files without overwriting existing data.

    Args:
        config (dict): Shared configuration with source URL and file names.

    Returns:
        list[str]: Names of newly acquired files (empty if already present).

    Raises:
        ValueError: If expected archive members are missing or existing files differ.
    """
    # Avoid network access when all three original files are already available.
    spec = config["dataset"]
    raw_dir = config["paths"]["raw"]
    filenames = [item["filename"] for item in spec["representations"].values()]
    missing = [name for name in filenames if not (raw_dir / name).is_file()]
    if not missing:
        return []

    # Download the official ZIP once, with a bounded network timeout.
    with urlopen(spec["archive_url"], timeout=spec["download_timeout_seconds"]) as response:
        archive_bytes = response.read()

    # Read named files by basename, never extract arbitrary ZIP paths.
    contents = {}
    with ZipFile(BytesIO(archive_bytes)) as archive:
        for member in archive.infolist():
            name = PurePosixPath(member.filename).name
            if not member.is_dir() and name in filenames:
                data = archive.read(member)
                if name in contents and contents[name] != data:
                    raise ValueError(f"Conflicting archive members: {name}")
                contents[name] = data

        # Some UCI distributions also contain a nested original-data ZIP.
        if set(contents) != set(filenames):
            for member in archive.infolist():
                if member.filename.lower().endswith(".zip") and not member.is_dir():
                    with ZipFile(BytesIO(archive.read(member))) as nested:
                        for entry in nested.infolist():
                            name = PurePosixPath(entry.filename).name
                            if not entry.is_dir() and name in filenames:
                                data = nested.read(entry)
                                if name in contents and contents[name] != data:
                                    raise ValueError(f"Conflicting archive members: {name}")
                                contents[name] = data
    if set(contents) != set(filenames):
        raise ValueError(f"Official archive missing files: {sorted(set(filenames) - set(contents))}")

    # Check existing files before writing anything; never replace local originals.
    for name in filenames:
        path = raw_dir / name
        if path.exists() and path.read_bytes() != contents[name]:
            raise ValueError(f"Existing {path} differs from downloaded archive; inspect manually")

    # Preserve original bytes and record which files were acquired or verified.
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in missing:
        with (raw_dir / name).open("xb") as stream:
            stream.write(contents[name])

    manifest = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "archive_url": spec["archive_url"],
        "source_url": spec["source_url"],
        "doi": spec["doi"],
        "citation": spec["citation"],
        "license": spec["license"],
        "files": {
            name: {"sha256": file_sha256(raw_dir / name),
                   "status": "downloaded" if name in missing else "matched_existing"}
            for name in filenames
        },
    }
    (raw_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Project YAML path")
    args = parser.parse_args()
    try:
        downloaded = download_dataset(load_config(args.config))
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Download failed: {error}\nSee docs/PHASE1_SETUP.md for manual acquisition.\n")
    print("Downloaded: " + ", ".join(downloaded) if downloaded
          else "All source files already exist; run the audit next.")
