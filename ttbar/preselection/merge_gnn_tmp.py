#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _sort_key(path: Path) -> Tuple[int, int, str]:
    name = path.name
    prefix = name.split("_", 1)[0]
    if prefix.isdigit():
        return (0, int(prefix), name)
    return (1, 0, name)


def _list_pkls(tmp_dir: Path) -> Tuple[List[Path], List[Path]]:
    main_paths: List[Path] = []
    cant_paths: List[Path] = []
    with os.scandir(tmp_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            if not name.endswith(".pkl"):
                continue
            path = Path(entry.path)
            if name.endswith("_CantReconstruct.pkl"):
                cant_paths.append(path)
            else:
                main_paths.append(path)
    return sorted(main_paths, key=_sort_key), sorted(cant_paths, key=_sort_key)


def _pad_jets(arr: np.ndarray, target_jets: int) -> np.ndarray:
    if arr.shape[1] == target_jets:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, target_jets - arr.shape[1])
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _load_pickle(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def _require_key(data: Dict[str, Any], key: str, path: Path) -> Any:
    if key not in data:
        raise KeyError(f"Missing key '{key}' in {path}")
    return data[key]


def _safe_replace(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    src.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge tmp_parallel_gnn pickle shards into NPZ outputs.")
    parser.add_argument("--tmp-dir", type=Path, required=True, help="Directory containing per-file *.pkl shards")
    parser.add_argument("--output", type=Path, required=True, help="Merged output npz (main dataset)")
    parser.add_argument("--output-cant", type=Path, default=None, help="Merged output npz for CantReconstruct")
    parser.add_argument("--memmap-dir", type=Path, default=None, help="Directory for temporary memmap files")
    parser.add_argument("--keep-memmap", action="store_true", help="Keep memmap directory after merge")
    args = parser.parse_args()

    tmp_dir = args.tmp_dir
    if not tmp_dir.exists():
        raise SystemExit(f"tmp dir not found: {tmp_dir}")

    main_paths, cant_paths = _list_pkls(tmp_dir)
    if not main_paths:
        raise SystemExit(f"No main .pkl files found in {tmp_dir}")

    print(f"Found {len(main_paths)} main shards, {len(cant_paths)} CantReconstruct shards.")

    feature_names = None
    constituent_feature_names = None
    class_names = None
    selection = None
    max_constituents = None
    feature_dim = None
    class_dim = None
    const_dim = None
    jet_features_dtype = None
    jet_labels_dtype = None
    jet_mask_dtype = None
    const_features_dtype = None
    const_mask_dtype = None
    aggregated_counters: Dict[str, int] = {}

    total_main_events = 0
    max_jets_global = 0

    for path in main_paths:
        data = _load_pickle(path)
        jets = _require_key(data, "jet_features", path)
        labels = _require_key(data, "jet_labels", path)
        jet_mask = _require_key(data, "jet_mask", path)
        const_features = _require_key(data, "constituent_features", path)
        const_mask = _require_key(data, "constituent_mask", path)
        metadata = _require_key(data, "metadata", path)

        if jets.ndim != 3 or labels.ndim != 3:
            raise ValueError(f"Unexpected jet/label dimensions in {path}")
        if jet_mask.ndim != 2 or const_features.ndim != 4 or const_mask.ndim != 3:
            raise ValueError(f"Unexpected mask dimensions in {path}")

        n_events = jets.shape[0]
        if labels.shape[0] != n_events or jet_mask.shape[0] != n_events:
            raise ValueError(f"Event dimension mismatch in {path}")
        if const_features.shape[0] != n_events or const_mask.shape[0] != n_events:
            raise ValueError(f"Constituent event dimension mismatch in {path}")
        if labels.shape[1] != jets.shape[1] or jet_mask.shape[1] != jets.shape[1]:
            raise ValueError(f"Jet dimension mismatch in {path}")
        if const_features.shape[1] != jets.shape[1] or const_mask.shape[1] != jets.shape[1]:
            raise ValueError(f"Constituent jet dimension mismatch in {path}")

        if feature_dim is None:
            feature_dim = jets.shape[2]
            class_dim = labels.shape[2]
            max_constituents = const_features.shape[2]
            const_dim = const_features.shape[3]
            jet_features_dtype = jets.dtype
            jet_labels_dtype = labels.dtype
            jet_mask_dtype = jet_mask.dtype
            const_features_dtype = const_features.dtype
            const_mask_dtype = const_mask.dtype

        if jets.shape[2] != feature_dim or labels.shape[2] != class_dim:
            raise ValueError(f"Feature/class dimension mismatch in {path}")
        if const_features.shape[2] != max_constituents or const_features.shape[3] != const_dim:
            raise ValueError(f"Constituent dimension mismatch in {path}")

        meta_feature_names = metadata.get("feature_names")
        meta_const_names = metadata.get("constituent_feature_names")
        meta_class_names = metadata.get("class_names")
        meta_selection = metadata.get("selection")
        if feature_names is None:
            feature_names = meta_feature_names
            constituent_feature_names = meta_const_names
            class_names = meta_class_names
            selection = meta_selection
        else:
            if feature_names != meta_feature_names:
                raise ValueError(f"feature_names mismatch in {path}")
            if constituent_feature_names != meta_const_names:
                raise ValueError(f"constituent_feature_names mismatch in {path}")
            if class_names != meta_class_names:
                raise ValueError(f"class_names mismatch in {path}")
            if selection != meta_selection:
                raise ValueError(f"selection mismatch in {path}")

        counters = metadata.get("counters")
        if not isinstance(counters, dict):
            raise ValueError(f"Invalid counters in {path}")
        for key, value in counters.items():
            aggregated_counters[key] = aggregated_counters.get(key, 0) + int(value)

        total_main_events += n_events
        max_jets_global = max(max_jets_global, jets.shape[1])

    total_cant_events = 0
    max_jets_cant_global = 0
    for path in cant_paths:
        data = _load_pickle(path)
        jets = _require_key(data, "jet_features", path)
        jet_mask = _require_key(data, "jet_mask", path)
        const_features = _require_key(data, "constituent_features", path)
        const_mask = _require_key(data, "constituent_mask", path)
        metadata = _require_key(data, "metadata", path)

        if jets.ndim != 3 or jet_mask.ndim != 2:
            raise ValueError(f"Unexpected CantReconstruct jet dimensions in {path}")
        if const_features.ndim != 4 or const_mask.ndim != 3:
            raise ValueError(f"Unexpected CantReconstruct constituent dimensions in {path}")

        n_events = jets.shape[0]
        if jet_mask.shape[0] != n_events or const_features.shape[0] != n_events:
            raise ValueError(f"CantReconstruct event dimension mismatch in {path}")
        if jet_mask.shape[1] != jets.shape[1]:
            raise ValueError(f"CantReconstruct jet dimension mismatch in {path}")
        if const_features.shape[1] != jets.shape[1] or const_mask.shape[1] != jets.shape[1]:
            raise ValueError(f"CantReconstruct constituent jet dimension mismatch in {path}")

        meta_feature_names = metadata.get("feature_names")
        meta_const_names = metadata.get("constituent_feature_names")
        meta_selection = metadata.get("selection")
        if feature_names is not None and feature_names != meta_feature_names:
            raise ValueError(f"CantReconstruct feature_names mismatch in {path}")
        if constituent_feature_names is not None and constituent_feature_names != meta_const_names:
            raise ValueError(f"CantReconstruct constituent_feature_names mismatch in {path}")
        if selection is not None and selection != meta_selection:
            raise ValueError(f"CantReconstruct selection mismatch in {path}")

        total_cant_events += n_events
        max_jets_cant_global = max(max_jets_cant_global, jets.shape[1])

    required_keys = ["total_events", "jet_preselected", "fully_matched"]
    missing = [k for k in required_keys if k not in aggregated_counters]
    if missing:
        raise ValueError(f"Missing counters in aggregated metadata: {missing}")

    print(
        f"Main events={total_main_events}, max_jets={max_jets_global}; "
        f"Cant events={total_cant_events}, max_jets={max_jets_cant_global}"
    )

    memmap_dir = args.memmap_dir or (tmp_dir / "_merge_memmap")
    memmap_dir.mkdir(parents=True, exist_ok=True)

    if total_main_events == 0:
        jet_features = np.zeros((0, 0, feature_dim or 0), dtype=jet_features_dtype or np.float32)
        jet_labels = np.zeros((0, 0, class_dim or 0), dtype=jet_labels_dtype or np.int8)
        jet_mask = np.zeros((0, 0), dtype=jet_mask_dtype or np.int8)
        const_features = np.zeros(
            (0, 0, max_constituents or 0, const_dim or 0), dtype=const_features_dtype or np.float32
        )
        const_mask = np.zeros(
            (0, 0, max_constituents or 0), dtype=const_mask_dtype or np.int8
        )
    else:
        jet_features = np.memmap(
            memmap_dir / "main_jet_features.dat",
            mode="w+",
            dtype=jet_features_dtype,
            shape=(total_main_events, max_jets_global, feature_dim),
        )
        jet_labels = np.memmap(
            memmap_dir / "main_jet_labels.dat",
            mode="w+",
            dtype=jet_labels_dtype,
            shape=(total_main_events, max_jets_global, class_dim),
        )
        jet_mask = np.memmap(
            memmap_dir / "main_jet_mask.dat",
            mode="w+",
            dtype=jet_mask_dtype,
            shape=(total_main_events, max_jets_global),
        )
        const_features = np.memmap(
            memmap_dir / "main_const_features.dat",
            mode="w+",
            dtype=const_features_dtype,
            shape=(total_main_events, max_jets_global, max_constituents, const_dim),
        )
        const_mask = np.memmap(
            memmap_dir / "main_const_mask.dat",
            mode="w+",
            dtype=const_mask_dtype,
            shape=(total_main_events, max_jets_global, max_constituents),
        )

        offset = 0
        for path in main_paths:
            data = _load_pickle(path)
            jets = _require_key(data, "jet_features", path)
            labels = _require_key(data, "jet_labels", path)
            jet_mask_block = _require_key(data, "jet_mask", path)
            const_block = _require_key(data, "constituent_features", path)
            const_mask_block = _require_key(data, "constituent_mask", path)

            if jets.shape[0] == 0:
                continue

            jets = _pad_jets(jets, max_jets_global)
            labels = _pad_jets(labels, max_jets_global)
            jet_mask_block = _pad_jets(jet_mask_block, max_jets_global)
            const_block = _pad_jets(const_block, max_jets_global)
            const_mask_block = _pad_jets(const_mask_block, max_jets_global)

            if jets.dtype != jet_features_dtype:
                jets = jets.astype(jet_features_dtype, copy=False)
            if labels.dtype != jet_labels_dtype:
                labels = labels.astype(jet_labels_dtype, copy=False)
            if jet_mask_block.dtype != jet_mask_dtype:
                jet_mask_block = jet_mask_block.astype(jet_mask_dtype, copy=False)
            if const_block.dtype != const_features_dtype:
                const_block = const_block.astype(const_features_dtype, copy=False)
            if const_mask_block.dtype != const_mask_dtype:
                const_mask_block = const_mask_block.astype(const_mask_dtype, copy=False)

            n = jets.shape[0]
            jet_features[offset:offset + n] = jets
            jet_labels[offset:offset + n] = labels
            jet_mask[offset:offset + n] = jet_mask_block
            const_features[offset:offset + n] = const_block
            const_mask[offset:offset + n] = const_mask_block
            offset += n

        if offset != total_main_events:
            raise ValueError(f"Main event count mismatch: offset={offset}, expected={total_main_events}")

        jet_features.flush()
        jet_labels.flush()
        jet_mask.flush()
        const_features.flush()
        const_mask.flush()

    fractions = {
        "jet_preselection_over_total": aggregated_counters["jet_preselected"] / max(aggregated_counters["total_events"], 1),
        "full_match_over_total": aggregated_counters["fully_matched"] / max(aggregated_counters["total_events"], 1),
        "full_match_over_preselected": aggregated_counters["fully_matched"] / max(aggregated_counters["jet_preselected"], 1),
    }

    metadata = {
        "feature_names": feature_names,
        "constituent_feature_names": constituent_feature_names,
        "class_names": class_names,
        "max_jets": max_jets_global,
        "max_constituents": max_constituents,
        "num_events": total_main_events,
        "counters": aggregated_counters,
        "selection": selection,
        "fractions": fractions,
    }

    output_tmp = args.output.with_suffix(args.output.suffix + ".partial")
    np.savez(
        output_tmp,
        jet_features=jet_features,
        jet_labels=jet_labels,
        jet_mask=jet_mask,
        constituent_features=const_features,
        constituent_mask=const_mask,
        metadata=np.array([metadata], dtype=object),
    )
    _safe_replace(output_tmp, args.output)
    print(f"Saved merged dataset to {args.output}")

    output_cant = args.output_cant
    if output_cant is None:
        output_cant = args.output.with_name(args.output.stem + "_CantReconstruct" + args.output.suffix)

    if total_cant_events > 0:
        cant_features = np.memmap(
            memmap_dir / "cant_jet_features.dat",
            mode="w+",
            dtype=jet_features_dtype or np.float32,
            shape=(total_cant_events, max_jets_cant_global, feature_dim),
        )
        cant_mask = np.memmap(
            memmap_dir / "cant_jet_mask.dat",
            mode="w+",
            dtype=jet_mask_dtype or np.int8,
            shape=(total_cant_events, max_jets_cant_global),
        )
        cant_const_features = np.memmap(
            memmap_dir / "cant_const_features.dat",
            mode="w+",
            dtype=const_features_dtype or np.float32,
            shape=(total_cant_events, max_jets_cant_global, max_constituents, const_dim),
        )
        cant_const_mask = np.memmap(
            memmap_dir / "cant_const_mask.dat",
            mode="w+",
            dtype=const_mask_dtype or np.int8,
            shape=(total_cant_events, max_jets_cant_global, max_constituents),
        )

        offset = 0
        for path in cant_paths:
            data = _load_pickle(path)
            jets = _require_key(data, "jet_features", path)
            jet_mask_block = _require_key(data, "jet_mask", path)
            const_block = _require_key(data, "constituent_features", path)
            const_mask_block = _require_key(data, "constituent_mask", path)

            if jets.shape[0] == 0:
                continue

            jets = _pad_jets(jets, max_jets_cant_global)
            jet_mask_block = _pad_jets(jet_mask_block, max_jets_cant_global)
            const_block = _pad_jets(const_block, max_jets_cant_global)
            const_mask_block = _pad_jets(const_mask_block, max_jets_cant_global)

            if jets.dtype != cant_features.dtype:
                jets = jets.astype(cant_features.dtype, copy=False)
            if jet_mask_block.dtype != cant_mask.dtype:
                jet_mask_block = jet_mask_block.astype(cant_mask.dtype, copy=False)
            if const_block.dtype != cant_const_features.dtype:
                const_block = const_block.astype(cant_const_features.dtype, copy=False)
            if const_mask_block.dtype != cant_const_mask.dtype:
                const_mask_block = const_mask_block.astype(cant_const_mask.dtype, copy=False)

            n = jets.shape[0]
            cant_features[offset:offset + n] = jets
            cant_mask[offset:offset + n] = jet_mask_block
            cant_const_features[offset:offset + n] = const_block
            cant_const_mask[offset:offset + n] = const_mask_block
            offset += n

        if offset != total_cant_events:
            raise ValueError(f"Cant event count mismatch: offset={offset}, expected={total_cant_events}")

        cant_features.flush()
        cant_mask.flush()
        cant_const_features.flush()
        cant_const_mask.flush()

        metadata_cant = {
            "feature_names": feature_names,
            "constituent_feature_names": constituent_feature_names,
            "max_jets": max_jets_cant_global,
            "max_constituents": max_constituents,
            "num_events": total_cant_events,
            "selection": selection,
            "counters": aggregated_counters,
        }
        output_cant_tmp = output_cant.with_suffix(output_cant.suffix + ".partial")
        np.savez(
            output_cant_tmp,
            jet_features=cant_features,
            jet_mask=cant_mask,
            constituent_features=cant_const_features,
            constituent_mask=cant_const_mask,
            metadata=np.array([metadata_cant], dtype=object),
        )
        _safe_replace(output_cant_tmp, output_cant)
        print(f"Saved CantReconstruct dataset to {output_cant}")
    else:
        print("No CantReconstruct events to save.")

    if not args.keep_memmap:
        shutil.rmtree(memmap_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
