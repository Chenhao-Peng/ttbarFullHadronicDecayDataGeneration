from __future__ import annotations

import sys
import argparse
import multiprocessing
import os
import pickle
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import uproot

_UTILS_DIR = Path(__file__).resolve().parent / "utils"
_SHARED_UTILS_DIR = Path(__file__).resolve().parents[1] / "preselection" / "utils"
for _path in (_UTILS_DIR, _SHARED_UTILS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from data_loader_CMS_forGNN import CMSSelectionConfig, SelectionConfig, process_file
from data_loader_forGNN import CLASS_NAMES, CONSTITUENT_FEATURE_NAMES, JET_FEATURE_NAMES


def _worker(
    file_path: Path,
    tmp_output: Path,
    cfg: SelectionConfig,
    cms_cfg: CMSSelectionConfig,
    chunk: int,
    progress_counter,
) -> tuple[str, str, dict]:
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
        cms_cfg=cms_cfg,
    )
    return str(tmp_output), str(tmp_cant), summary


def _pad_jets(arr: np.ndarray, target_jets: int) -> np.ndarray:
    if arr.shape[1] == target_jets:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, target_jets - arr.shape[1])
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _create_memmap(path: Path, dtype, shape: tuple) -> np.memmap:
    return np.memmap(path, mode="w+", dtype=dtype, shape=shape)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel ttbar dataset builder (CMS preselection + kinfit + truth fully-match; GNN-friendly output)."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Paths to Delphes ROOT files")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Data_ttbar/ttbar_cms_preselection/jet13dimWithConstitute/ttbar_dataset_gnn_CMS.npz"),
        help="Merged output npz",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: 20, capped by n_files and cores)",
    )
    parser.add_argument("--chunk", type=int, default=500, help="Uproot iterate step size")
    parser.add_argument("--tmp-dir", type=Path, default=Path("Data_ttbar/ttbar_cms_preselection/tmp_parallel_gnn_cms"), help="Temporary directory")
    parser.add_argument(
        "--keep-temp",
        "--keep-tmp",
        dest="keep_temp",
        action="store_true",
        default=True,
        help="Keep temporary per-file pickles (default: keep)",
    )
    parser.add_argument(
        "--no-keep-temp",
        "--no-keep-tmp",
        dest="keep_temp",
        action="store_false",
        help="Remove temporary per-file pickles after merge",
    )
    args = parser.parse_args()

    input_files: List[Path] = [Path(p) for p in args.input]
    default_workers = 20
    workers = args.workers or min(default_workers, len(input_files), os.cpu_count() or 1)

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
    cms_cfg = CMSSelectionConfig()
    tmp_paths: List[Path] = []
    tmp_paths_cant: List[Path] = []
    summaries: List[dict] = []

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {}
            for idx, path in enumerate(input_files):
                tmp_out = args.tmp_dir / f"{idx}_{path.stem}.pkl"
                future = pool.submit(_worker, path, tmp_out, cfg, cms_cfg, args.chunk, progress_counter)
                future_map[future] = path

            for future in as_completed(future_map):
                src = future_map[future]
                result_path, cant_path, summary = future.result()
                tmp_paths.append(Path(result_path))
                tmp_paths_cant.append(Path(cant_path))
                summaries.append(summary)
                main_events = summary["main"]["num_events"] if summary else "?"
                cant_events = summary["cant"]["num_events"] if summary else "?"
                total_entries = summary["main"].get("total_entries", "?") if summary else "?"
                print(f"\nFinished {src} -> entries={total_entries}, matched_events={main_events}, cant={cant_events}")
    finally:
        done_evt.set()
        reporter_thread.join()

    if len(tmp_paths) != len(input_files):
        raise RuntimeError(f"Expected {len(input_files)} shards, got {len(tmp_paths)}. Check worker failures.")
    print(f"\nAll workers finished. Progress counter={progress_counter.value}/{total_events}")

    aggregated_counters = None
    max_jets_global = 0
    max_jets_cant_global = 0
    total_main_events = 0
    total_cant_events = 0

    for summary in summaries:
        if summary is None:
            continue
        total_main_events += summary["main"]["num_events"]
        total_cant_events += summary["cant"]["num_events"]
        max_jets_global = max(max_jets_global, summary["main"]["max_jets"])
        max_jets_cant_global = max(max_jets_cant_global, summary["cant"]["max_jets"])
        counters = summary["main"]["counters"]
        if aggregated_counters is None:
            aggregated_counters = {k: 0 for k in counters}
        for key in aggregated_counters:
            aggregated_counters[key] += counters.get(key, 0)

    if aggregated_counters is None:
        raise RuntimeError("No counters aggregated; did the workers produce any output?")

    feat_dim = len(JET_FEATURE_NAMES)
    const_dim = len(CONSTITUENT_FEATURE_NAMES)
    class_dim = len(CLASS_NAMES)

    if total_main_events == 0:
        jet_features = np.zeros((0, 0, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((0, 0, class_dim), dtype=np.int8)
        jet_mask = np.zeros((0, 0), dtype=np.int8)
        const_features = np.zeros((0, 0, cfg.max_constituents, const_dim), dtype=np.float32)
        const_mask = np.zeros((0, 0, cfg.max_constituents), dtype=np.int8)
    else:
        jet_features_mm = _create_memmap(
            args.tmp_dir / "main_jet_features.dat",
            np.float32,
            (total_main_events, max_jets_global, feat_dim),
        )
        jet_labels_mm = _create_memmap(
            args.tmp_dir / "main_jet_labels.dat",
            np.int8,
            (total_main_events, max_jets_global, class_dim),
        )
        jet_mask_mm = _create_memmap(
            args.tmp_dir / "main_jet_mask.dat",
            np.int8,
            (total_main_events, max_jets_global),
        )
        const_features_mm = _create_memmap(
            args.tmp_dir / "main_const_features.dat",
            np.float32,
            (total_main_events, max_jets_global, cfg.max_constituents, const_dim),
        )
        const_mask_mm = _create_memmap(
            args.tmp_dir / "main_const_mask.dat",
            np.int8,
            (total_main_events, max_jets_global, cfg.max_constituents),
        )

        offset = 0
        for tmp_path in tmp_paths:
            with open(tmp_path, "rb") as f:
                data = pickle.load(f)
            jets = data["jet_features"]
            labels = data["jet_labels"]
            mask = data["jet_mask"]
            consts = data["constituent_features"]
            c_mask = data["constituent_mask"]

            if jets.shape[0] == 0:
                continue

            jets = _pad_jets(jets, max_jets_global)
            labels = _pad_jets(labels, max_jets_global)
            mask = _pad_jets(mask, max_jets_global)
            consts = _pad_jets(consts, max_jets_global)
            c_mask = _pad_jets(c_mask, max_jets_global)

            n = jets.shape[0]
            jet_features_mm[offset : offset + n] = jets
            jet_labels_mm[offset : offset + n] = labels
            jet_mask_mm[offset : offset + n] = mask
            const_features_mm[offset : offset + n] = consts
            const_mask_mm[offset : offset + n] = c_mask
            offset += n

        jet_features_mm.flush()
        jet_labels_mm.flush()
        jet_mask_mm.flush()
        const_features_mm.flush()
        const_mask_mm.flush()

        jet_features = jet_features_mm
        jet_labels = jet_labels_mm
        jet_mask = jet_mask_mm
        const_features = const_features_mm
        const_mask = const_mask_mm

    fractions = {
        "jet_preselection_over_total": aggregated_counters["jet_preselected"] / aggregated_counters["total_events"],
        "full_match_over_total": aggregated_counters["fully_matched"] / aggregated_counters["total_events"],
        "full_match_over_preselected": aggregated_counters["fully_matched"] / max(aggregated_counters["jet_preselected"], 1),
    }

    metadata = {
        "feature_names": JET_FEATURE_NAMES,
        "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "max_jets": max_jets_global,
        "max_constituents": cfg.max_constituents,
        "num_events": total_main_events,
        "counters": aggregated_counters,
        "selection": asdict(cfg),
        "cms_selection": asdict(cms_cfg),
        "fractions": fractions,
    }

    np.savez(
        args.output,
        jet_features=jet_features,
        jet_labels=jet_labels,
        jet_mask=jet_mask,
        constituent_features=const_features,
        constituent_mask=const_mask,
        metadata=np.array([metadata], dtype=object),
    )

    if total_cant_events > 0:
        cant_features_mm = _create_memmap(
            args.tmp_dir / "cant_jet_features.dat",
            np.float32,
            (total_cant_events, max_jets_cant_global, feat_dim),
        )
        cant_mask_mm = _create_memmap(
            args.tmp_dir / "cant_jet_mask.dat",
            np.int8,
            (total_cant_events, max_jets_cant_global),
        )
        cant_const_features_mm = _create_memmap(
            args.tmp_dir / "cant_const_features.dat",
            np.float32,
            (total_cant_events, max_jets_cant_global, cfg.max_constituents, const_dim),
        )
        cant_const_mask_mm = _create_memmap(
            args.tmp_dir / "cant_const_mask.dat",
            np.int8,
            (total_cant_events, max_jets_cant_global, cfg.max_constituents),
        )

        offset = 0
        for tmp_path in tmp_paths_cant:
            if not tmp_path.exists():
                continue
            with open(tmp_path, "rb") as f:
                data = pickle.load(f)
            jets = data.get("jet_features")
            mask = data.get("jet_mask")
            consts = data.get("constituent_features")
            c_mask = data.get("constituent_mask")

            if jets is None or jets.size == 0:
                continue

            jets = _pad_jets(jets, max_jets_cant_global)
            mask = _pad_jets(mask, max_jets_cant_global)
            consts = _pad_jets(consts, max_jets_cant_global)
            c_mask = _pad_jets(c_mask, max_jets_cant_global)

            n = jets.shape[0]
            cant_features_mm[offset : offset + n] = jets
            cant_mask_mm[offset : offset + n] = mask
            cant_const_features_mm[offset : offset + n] = consts
            cant_const_mask_mm[offset : offset + n] = c_mask
            offset += n

        cant_features_mm.flush()
        cant_mask_mm.flush()
        cant_const_features_mm.flush()
        cant_const_mask_mm.flush()

        metadata_cant = {
            "feature_names": JET_FEATURE_NAMES,
            "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
            "max_jets": max_jets_cant_global,
            "max_constituents": cfg.max_constituents,
            "num_events": total_cant_events,
            "selection": asdict(cfg),
            "cms_selection": asdict(cms_cfg),
            "counters": aggregated_counters,
        }
        output_cant = args.output.with_name(args.output.stem + "_CantReconstruct" + args.output.suffix)
        np.savez(
            output_cant,
            jet_features=cant_features_mm,
            jet_mask=cant_mask_mm,
            constituent_features=cant_const_features_mm,
            constituent_mask=cant_const_mask_mm,
            metadata=np.array([metadata_cant], dtype=object),
        )
        print(f"Saved CantReconstruct dataset to {output_cant} (events={total_cant_events}, max_jets={max_jets_cant_global})")
    else:
        print("No CantReconstruct events to save.")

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
