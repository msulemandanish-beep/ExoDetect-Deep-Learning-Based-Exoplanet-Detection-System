"""Download Google AstroNet precomputed Kepler DR24 TFRecord shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import requests

# Prefer IPv4 when resolving hosts to avoid 21s IPv6 connection fallback stalls.
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)
    except OSError:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo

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


def _download_with_curl(curl_bin: str, url: str, tmp_path: Path) -> None:
    """Download with resumable curl and hard speed/timeout guards."""
    for attempt in range(6):
        cmd = [
            curl_bin,
            "-4",
            "-L",
            "-C",
            "-",
            "-sS",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "5000",
            "--speed-time",
            "15",
            "--max-time",
            "120",
            "-A",
            "Mozilla/5.0",
            "-o",
            str(tmp_path),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 16:
            return
        if attempt == 5:
            raise RuntimeError(f"curl failed after 6 attempts ({res.returncode}): {res.stderr.strip()}")
        time.sleep(1 + attempt)


def download_shard(file_id: str, dest: Path, timeout: int = 20) -> None:
    """Download one Google Drive file via resumable curl (with requests fallback)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        _download_with_curl(curl_bin, url, tmp_path)
    else:
        headers = {"User-Agent": "Mozilla/5.0"}
        with requests.Session() as session:
            probe = session.get(url, headers={**headers, "Range": "bytes=0-15"}, timeout=(15, timeout))
            probe.raise_for_status()
            content_type = probe.headers.get("Content-Type", "").lower()
            if "text/html" in content_type or probe.content.lstrip().startswith((b"<html", b"<!DOCTYPE")):
                raise RuntimeError(
                    f"Google Drive returned HTML instead of binary TFRecord for {dest.name} (id={file_id})."
                )
            content_range = probe.headers.get("Content-Range", "")
            total = int(content_range.split("/")[-1]) if "/" in content_range else int(probe.headers.get("Content-Length", "0") or 0)
            downloaded = tmp_path.stat().st_size if tmp_path.exists() else 0
            if total and downloaded > total:
                downloaded = 0
                tmp_path.unlink(missing_ok=True)

            chunk_span = 2 * 1024 * 1024
            with tmp_path.open("ab" if downloaded else "wb") as out:
                while not total or downloaded < total:
                    end = min(downloaded + chunk_span - 1, total - 1) if total else downloaded + chunk_span - 1
                    req_headers = {**headers, "Range": f"bytes={downloaded}-{end}"}
                    received_in_window = 0
                    for attempt in range(6):
                        try:
                            with session.get(url, headers=req_headers, stream=True, timeout=(15, timeout)) as resp:
                                if resp.status_code not in (200, 206):
                                    resp.raise_for_status()
                                for piece in resp.iter_content(chunk_size=65536):
                                    if piece:
                                        out.write(piece)
                                        received_in_window += len(piece)
                                out.flush()
                                status_code = resp.status_code
                            break
                        except Exception:
                            out.flush()
                            downloaded += received_in_window
                            received_in_window = 0
                            req_headers = {**headers, "Range": f"bytes={downloaded}-{end}"}
                            if attempt == 5:
                                raise
                            time.sleep(1 + attempt)
                    downloaded += received_in_window
                    if not received_in_window or (status_code == 200 and not total):
                        break

    if not is_valid_tfrecord_header(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} failed TFRecord header validation.")

    downloaded = tmp_path.stat().st_size
    tmp_path.replace(dest)
    size_mb = downloaded / (1024 * 1024)
    print(f"Downloaded {dest.name}: {size_mb:.2f} MB", flush=True)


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

    pending: list[tuple[str, Path]] = []
    for name in targets:
        dest = raw_dir / name
        if not args.force and is_valid_tfrecord_header(dest):
            print(f"Skipping {name} (already present, {dest.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        else:
            pending.append((name, dest))

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(download_shard, shards[name], dest): name for name, dest in pending}
            for fut in concurrent.futures.as_completed(futures):
                fut.result()


if __name__ == "__main__":
    main()
