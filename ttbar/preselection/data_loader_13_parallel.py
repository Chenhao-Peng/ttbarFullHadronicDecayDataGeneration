from __future__ import annotations

import argparse
import multiprocessing
import os
import pickle
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import uproot

_UTILS_DIR = Path(__file__).resolve().parent / "utils"
if str(_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_UTILS_DIR))

from data_loader_13 import (
    CLASS_NAMES,
    FEATURE_NAMES,
    SelectionConfig,
    process_file,
)


def _worker(
    file_path: Path,
    tmp_output: Path,
    cfg: SelectionConfig,
    chunk: int,
    progress_counter,
) -> str:
    """Process a single ROOT file; progress updates go to a shared counter."""

    def progress_cb(n: int) -> None:
        progress_counter.value += n

    tmp_cant = tmp_output.with_name(f"{tmp_output.stem}_CantReconstruct.pkl")
    summary = process_file(
        file_path=file_path,
        output_path=tmp_output,
        cfg=cfg,
        chunk=chunk,
        max_events=None,
        progress_cb=progress_cb,
        disable_tqdm=True,
        output_path_cant=tmp_cant,
        return_summary=True,
    )
    return str(tmp_output), str(tmp_cant), summary


def _pad_to_max(arr: np.ndarray, target_jets: int) -> np.ndarray:
    """Pad jet dimension to the global max_jets with zeros."""
    if arr.shape[1] == target_jets:
        return arr
    pad_width = ((0, 0), (0, target_jets - arr.shape[1]), (0, 0))
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel ttbar dataset builder (13-feature version).")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Paths to Delphes ROOT files")
    parser.add_argument("--output", type=Path, default=Path("ttbar_dataset_fullmatch_13.pkl"), help="Merged output pickle")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers (default: min(n_files, cores))")
    parser.add_argument("--chunk", type=int, default=500, help="Uproot iterate step size")
    parser.add_argument("--tmp-dir", type=Path, default=Path("tmp_parallel"), help="Temporary directory for per-file outputs")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary per-file pickles")
    args = parser.parse_args()

    input_files: List[Path] = [Path(p) for p in args.input]
    workers = args.workers or min(len(input_files), os.cpu_count() or 1)

    # Pre-count events for overall progress
    file_event_counts: List[int] = []
    total_events = 0
    for path in input_files:
        with uproot.open(path) as f:
            n = f["Delphes"].num_entries
            file_event_counts.append(n)
            total_events += n

    if total_events == 0:
        raise RuntimeError("No events found in the provided ROOT files.")

    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    manager = multiprocessing.Manager()
    progress_counter = manager.Value("i", 0)
    done_evt = threading.Event()

    def progress_reporter() -> None:
        while not done_evt.is_set():
            processed = progress_counter.value
            frac = processed / total_events if total_events else 0.0
            print(f"\rProgress: {processed}/{total_events} ({frac*100:5.2f}%)", end="", flush=True)
            time.sleep(1.0)
        processed = progress_counter.value
        frac = processed / total_events if total_events else 0.0
        print(f"\rProgress: {processed}/{total_events} ({frac*100:5.2f}%)", flush=True)

    reporter_thread = threading.Thread(target=progress_reporter, daemon=True)
    reporter_thread.start()

    cfg = SelectionConfig()
    tmp_paths: List[Path] = []
    tmp_paths_cant: List[Path] = []

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {}
            for idx, path in enumerate(input_files):
                tmp_out = args.tmp_dir / f"{idx}_{path.stem}.pkl"
                future = pool.submit(_worker, path, tmp_out, cfg, args.chunk, progress_counter)
                future_map[future] = path

            for future in as_completed(future_map):
                src = future_map[future]
                result_path, cant_path, summary = future.result()
                tmp_paths.append(Path(result_path))
                tmp_paths_cant.append(Path(cant_path))
                main_events = summary["main"]["num_events"] if summary else "?"
                cant_events = summary["cant"]["num_events"] if summary else "?"
                total_entries = summary["main"].get("total_entries", "?") if summary else "?"
                print(f"\nFinished {src} -> entries={total_entries}, matched_events={main_events}, cant={cant_events}")
    finally:
        done_evt.set()
        reporter_thread.join()

    feature_blocks: List[np.ndarray] = []
    label_blocks: List[np.ndarray] = []
    cant_blocks: List[np.ndarray] = []
    aggregated_counters = None
    max_jets_global = 0
    max_jets_cant_global = 0
    selection_metadata = None

    if len(tmp_paths) != len(input_files):
        raise RuntimeError(f"Expected {len(input_files)} shards, got {len(tmp_paths)}. Check worker failures.")
    print(f"\nAll workers finished. Progress counter={progress_counter.value}/{total_events}")

    for tmp_path in tmp_paths:
        with open(tmp_path, "rb") as f:
            data = pickle.load(f)
        feats = data["jet_features"]
        labs = data["jet_labels"]
        meta = data["metadata"]

        max_jets_global = max(max_jets_global, meta["max_jets"])
        if selection_metadata is None:
            selection_metadata = meta["selection"]

        if aggregated_counters is None:
            aggregated_counters = {k: 0 for k in meta["counters"]}
        for key in aggregated_counters:
            aggregated_counters[key] += meta["counters"].get(key, 0)

        feature_blocks.append(feats)
        label_blocks.append(labs)

    feature_blocks = [_pad_to_max(b, max_jets_global) for b in feature_blocks]
    label_blocks = [_pad_to_max(b, max_jets_global) for b in label_blocks]

    jet_features = np.concatenate(feature_blocks, axis=0)
    jet_labels = np.concatenate(label_blocks, axis=0)

    if aggregated_counters is None:
        raise RuntimeError("No counters aggregated; did the workers produce any output?")

    num_events = jet_features.shape[0]
    fractions = {
        "jet_preselection_over_total": aggregated_counters["jet_preselected"] / aggregated_counters["total_events"],
        "full_match_over_total": aggregated_counters["fully_matched"] / aggregated_counters["total_events"],
        "full_match_over_preselected": aggregated_counters["fully_matched"] / max(aggregated_counters["jet_preselected"], 1),
    }

    metadata = {
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "max_jets": max_jets_global,
        "num_events": num_events,
        "counters": aggregated_counters,
        "selection": selection_metadata or asdict(SelectionConfig()),
        "fractions": fractions,
    }

    with open(args.output, "wb") as f:
        pickle.dump(
            {
                "jet_features": jet_features,
                "jet_labels": jet_labels,
                "metadata": metadata,
            },
            f,
        )

    # Merge CantReconstruct shards if present
    for tmp_path in tmp_paths_cant:
        if not tmp_path.exists():
            continue
        with open(tmp_path, "rb") as f:
            data = pickle.load(f)
        feats = data.get("jet_features")
        if feats is None or feats.size == 0:
            continue
        max_jets_cant_global = max(max_jets_cant_global, data["metadata"]["max_jets"])
        cant_blocks.append(feats)

    if cant_blocks:
        cant_blocks = [_pad_to_max(b, max_jets_cant_global) for b in cant_blocks]
        jet_features_cant = np.concatenate(cant_blocks, axis=0)
        metadata_cant = {
            "feature_names": FEATURE_NAMES,
            "max_jets": max_jets_cant_global,
            "num_events": jet_features_cant.shape[0],
            "selection": selection_metadata or asdict(SelectionConfig()),
            "counters": aggregated_counters,
        }
        output_cant = args.output.with_name(args.output.stem + "_CantReconstruct" + args.output.suffix)
        with open(output_cant, "wb") as f:
            pickle.dump(
                {
                    "jet_features": jet_features_cant,
                    "metadata": metadata_cant,
                },
                f,
            )
        print(f"Saved CantReconstruct dataset to {output_cant} (events={jet_features_cant.shape[0]}, max_jets={max_jets_cant_global})")

    if not args.keep_temp:
        shutil.rmtree(args.tmp_dir, ignore_errors=True)

    print(f"Saved merged dataset to {args.output}")
    print(
        f"Events: total={aggregated_counters['total_events']}, "
        f"preselected={aggregated_counters['jet_preselected']}, "
        f"fully_matched={aggregated_counters['fully_matched']}"
    )
    print(
        f"max_jets={max_jets_global}, jet_features shape={jet_features.shape}, "
        f"jet_labels shape={jet_labels.shape}"
    )


if __name__ == "__main__":
    main()
