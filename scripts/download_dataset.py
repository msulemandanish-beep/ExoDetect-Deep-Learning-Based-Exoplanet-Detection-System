"""Download Google AstroNet precomputed Kepler DR24 TFRecord shards."""

from __future__ import annotations

import argparse
import re
import struct
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import load_config, resolve_path


def is_valid_tfrecord_header(path: Path) -> bool:
    """Verify the first TFRecord frame length prefix is plausible and not HTML."""
    if not path.exists() or path.stat().st_size < 16:
        return False
    with path.open("rb") as handle:
        header = handle.read(16)
    if header.lstrip().startswith((b"<html", b"<!DOCTYPE", b"<!doctype")):
        return False
    record_len = struct.unpack("<Q", header[:8])[0]
    return 0 < record_len <= path.stat().st_size - 16


def fetch_folder_file_ids(folder_url: str) -> dict[str, str]:
    """Fetch file IDs from the public Google Drive folder HTML as a fallback."""
    resp = requests.get(folder_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    pattern = r'data-id="([A-Za-z0-9_-]{20,})".{0,500}?((?:train|val|test)-\d+-of-\d+)'
    return {
        m.group(2): m.group(1)
        for m in re.finditer(pattern, resp.text, flags=re.S)
    }


def download_shard(file_id: str, dest: Path, timeout: int = 60) -> None:
    """Stream one Google Drive file safely via a temporary partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    with requests.Session() as session:
        resp = session.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=timeout)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise RuntimeError(
                f"Google Drive returned HTML instead of binary TFRecord for {dest.name} (id={file_id})."
            )
        total = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    out.write(chunk)
                    downloaded += len(chunk)

    if not is_valid_tfrecord_header(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} failed TFRecord header validation.")

    tmp_path.replace(dest)
    size_mb = downloaded / (1024 * 1024)
    expected_mb = f"/{total / (1024 * 1024):.2f}" if total else ""
    print(f"Downloaded {dest.name}: {size_mb:.2f}{expected_mb} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None, help="Target directory for raw TFRecords.")
    parser.add_argument("--shards", nargs="*", default=None, help="Optional subset of shard names to download.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing valid shards.")
    parser.add_argument(
        "--refresh-ids",
        action="store_true",
        help="Re-query Drive folder HTML for file IDs instead of using config defaults.",
    )
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = args.output_dir or resolve_path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    shards: dict[str, str] = dict(cfg["dataset_source"]["shards"])
    if args.refresh_ids:
        discovered = fetch_folder_file_ids(cfg["dataset_source"]["gdrive_folder_url"])
        shards.update(discovered)

    targets = args.shards if args.shards else list(shards.keys())
    unknown = [name for name in targets if name not in shards]
    if unknown:
        raise ValueError(f"Unknown shard name(s): {unknown}. Available: {list(shards.keys())}")

    for name in targets:
        dest = raw_dir / name
        if not args.force and is_valid_tfrecord_header(dest):
            print(f"Skipping {name} (already present, {dest.stat().st_size / (1024 * 1024):.2f} MB)")
            continue
        download_shard(shards[name], dest)


if __name__ == "__main__":
    main()
