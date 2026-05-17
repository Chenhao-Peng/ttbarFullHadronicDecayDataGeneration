#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests

from cernopendata_client.config import SERVER_HTTPS_URI
from cernopendata_client.searcher import get_record_as_json, get_files_list


_tls = threading.local()


def _session() -> requests.Session:
    sess = getattr(_tls, "session", None)
    if sess is None:
        sess = requests.Session()
        _tls.session = sess
    return sess


def parse_size(text: Optional[str]) -> Optional[int]:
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


def download_one(
    url: str,
    dest: str,
    max_bytes: Optional[int],
    retries: int,
    retry_sleep: float,
) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last_err = None

    for attempt in range(1, retries + 1):
        try:
            existing = os.path.getsize(dest) if os.path.exists(dest) else 0

            if max_bytes is not None and existing >= max_bytes:
                return f"skip (already >= max_bytes) {os.path.basename(dest)}"

            headers = {}
            if max_bytes is not None:
                end = max_bytes - 1
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-{end}"
                else:
                    headers["Range"] = f"bytes=0-{end}"
            elif existing > 0:
                headers["Range"] = f"bytes={existing}-"

            sess = _session()
            resp = sess.get(url, headers=headers, stream=True, timeout=(10, 120))
            if resp.status_code == 416:
                return f"skip (416) {os.path.basename(dest)}"
            resp.raise_for_status()

            mode = "ab" if existing > 0 else "wb"
            if existing > 0 and resp.status_code == 200 and "Content-Range" not in resp.headers:
                mode = "wb"
                existing = 0

            with open(dest, mode) as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)

            return f"done {os.path.basename(dest)}"
        except (requests.exceptions.RequestException, OSError) as exc:
            last_err = exc
            if attempt >= retries:
                break
            time.sleep(retry_sleep * attempt)

    return f"error {os.path.basename(dest)}: {last_err}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel HTTPS downloader for CERN Open Data records.")
    parser.add_argument("--recid", type=int, required=True, help="Record ID, e.g. 63121")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--max-files", type=int, default=None, help="Download at most N files")
    parser.add_argument("--max-bytes", default=None, help="Limit bytes per file (e.g. 200MB)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download workers")
    parser.add_argument("--retries", type=int, default=5, help="Retries per file")
    parser.add_argument("--retry-sleep", type=float, default=5.0, help="Base retry sleep seconds")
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

    os.makedirs(args.out, exist_ok=True)
    list_path = os.path.join(args.out, f"files_{args.recid}.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for url in urls:
            f.write(url + "\n")

    if args.max_files is not None:
        urls = urls[: args.max_files]

    total = len(urls)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for url in urls:
            dest = os.path.join(args.out, os.path.basename(url))
            futs.append(ex.submit(download_one, url, dest, max_bytes, args.retries, args.retry_sleep))
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            pct = 100.0 if total == 0 else (100.0 * done / total)
            print(f"\rProgress: {done}/{total} ({pct:.1f}%)", end="")
            sys.stdout.flush()
    if total > 0:
        print()

    for msg in results:
        print(msg)
    print(f"Done. File list: {list_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
