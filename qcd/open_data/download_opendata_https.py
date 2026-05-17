#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re

import requests

from cernopendata_client.config import SERVER_HTTPS_URI
from cernopendata_client.searcher import get_record_as_json, get_files_list


def parse_size(text: str | None) -> int | None:
    if text is None:
        return None
    text = text.strip().upper()
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([KMG]B?|B)?$", text)
    if not m:
        raise ValueError(f"Invalid size: {text}")
    val = float(m.group(1))
    unit = m.group(2) or "B"
    if unit in ("B",):
        mult = 1
    elif unit in ("K", "KB"):
        mult = 1024
    elif unit in ("M", "MB"):
        mult = 1024 ** 2
    elif unit in ("G", "GB"):
        mult = 1024 ** 3
    else:
        raise ValueError(f"Invalid size unit: {unit}")
    return int(val * mult)


def stream_download(url: str, dest: str, max_bytes: int | None) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    existing = os.path.getsize(dest) if os.path.exists(dest) else 0

    if max_bytes is not None and existing >= max_bytes:
        print(f"Skip (already >= max_bytes): {dest}")
        return

    headers = {}
    if max_bytes is not None:
        end = max_bytes - 1
        if existing > 0:
            headers["Range"] = f"bytes={existing}-{end}"
        else:
            headers["Range"] = f"bytes=0-{end}"
    elif existing > 0:
        headers["Range"] = f"bytes={existing}-"

    mode = "ab" if existing > 0 else "wb"
    with requests.get(url, headers=headers, stream=True) as resp:
        resp.raise_for_status()
        total = resp.headers.get("content-length")
        total = int(total) + existing if total is not None else None
        with open(dest, mode) as f:
            downloaded = existing
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100.0 * downloaded / total
                    print(f"\r{os.path.basename(dest)} {downloaded}/{total} ({pct:.1f}%)", end="")
        if total:
            print()


def main() -> int:
    parser = argparse.ArgumentParser(description="HTTPS downloader for CERN Open Data records.")
    parser.add_argument("--recid", type=int, required=True, help="Record ID, e.g. 63121")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--max-files", type=int, default=None, help="Download at most N files")
    parser.add_argument("--max-bytes", default=None, help="Limit bytes per file (e.g. 200MB)")
    args = parser.parse_args()

    max_bytes = parse_size(args.max_bytes)

    record = get_record_as_json(server=SERVER_HTTPS_URI, recid=args.recid)
    files = get_files_list(
        server=SERVER_HTTPS_URI,
        record_json=record,
        protocol="http",
        expand=True,
        verbose=False,
    )
    urls = [u for u, _size, _checksum in files]

    list_path = os.path.join(args.out, f"files_{args.recid}.txt")
    os.makedirs(args.out, exist_ok=True)
    with open(list_path, "w", encoding="utf-8") as f:
        for url in urls:
            f.write(url + "\n")

    if args.max_files is not None:
        urls = urls[: args.max_files]

    for url in urls:
        dest = os.path.join(args.out, os.path.basename(url))
        print(f"Downloading {url} -> {dest}")
        stream_download(url, dest, max_bytes=max_bytes)

    print(f"Done. File list: {list_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
