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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import numpy as np
import uproot
from pyjet import cluster

UTILS_DIR = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from bTag_utils import build_delphes_jets, propagate_btag
from data_loader_CMS_forGNN import (
    CMSSelectionConfig,
    _kinfit_pass,
    _pass_hlt,
    _pass_offline_6jet,
)
from data_loader_forGNN import (
    CLASS_NAMES,
    CONSTITUENT_FEATURE_NAMES,
    JET_FEATURE_NAMES,
    SelectionConfig,
    _build_event_features,
    build_pf_candidates,
)


@dataclass
class Counters:
    total_events: int = 0
    jet_preselected: int = 0
    btag_unmatched: int = 0
    recluster_unmatched_events: int = 0
    pass_hlt: int = 0
    pass_offline_6jet: int = 0
    pass_ge2_btag: int = 0
    pass_kinfit: int = 0


def _pad_jets(arr: np.ndarray, target_jets: int) -> np.ndarray:
    if arr.shape[1] == target_jets:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, target_jets - arr.shape[1])
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _worker(
    file_path: Path,
    tmp_output: Path,
    cfg: SelectionConfig,
    cms_cfg: CMSSelectionConfig,
    chunk: int,
    progress_counter,
) -> tuple[str, dict]:
    def progress_cb(n: int) -> None:
        progress_counter.value += n

    counters = Counters()
    kept_jet_features: List[List[List[float]]] = []
    kept_const_features: List[List[List[List[float]]]] = []

    with uproot.open(file_path) as f:
        tree = f["Delphes"]
        branches_pf = [
            "EFlowTrack/EFlowTrack.PT",
            "EFlowTrack/EFlowTrack.Eta",
            "EFlowTrack/EFlowTrack.Phi",
            "EFlowTrack/EFlowTrack.Mass",
            "EFlowTrack/EFlowTrack.PID",
            "EFlowTrack/EFlowTrack.Charge",
            "EFlowPhoton/EFlowPhoton.ET",
            "EFlowPhoton/EFlowPhoton.Eta",
            "EFlowPhoton/EFlowPhoton.Phi",
            "EFlowNeutralHadron/EFlowNeutralHadron.ET",
            "EFlowNeutralHadron/EFlowNeutralHadron.Eta",
            "EFlowNeutralHadron/EFlowNeutralHadron.Phi",
            "EFlowNeutralHadron/EFlowNeutralHadron.E",
            "Jet/Jet.PT",
            "Jet/Jet.Eta",
            "Jet/Jet.Phi",
            "Jet/Jet.BTag",
        ]
        if any(k.startswith("EFlowMuon") for k in tree.keys()):
            branches_pf.extend(
                [
                    "EFlowMuon/EFlowMuon.PT",
                    "EFlowMuon/EFlowMuon.Eta",
                    "EFlowMuon/EFlowMuon.Phi",
                    "EFlowMuon/EFlowMuon.Mass",
                ]
            )

        for pf_chunk in tree.iterate(branches_pf, step_size=chunk, library="np"):
            n_chunk_events = len(pf_chunk["EFlowTrack/EFlowTrack.PT"])
            for i in range(n_chunk_events):
                counters.total_events += 1
                progress_cb(1)

                cands = build_pf_candidates(pf_chunk, i)
                seq = cluster(cands, R=cfg.jet_R, p=-1)
                jets_all = list(seq.inclusive_jets(ptmin=0.0))

                if not _pass_hlt(jets_all, cms_cfg):
                    continue
                counters.pass_hlt += 1

                jets_off = [j for j in jets_all if abs(float(j.eta)) < cms_cfg.off_eta_max]
                jets_off.sort(key=lambda j: float(j.pt), reverse=True)
                if not _pass_offline_6jet(jets_off, cms_cfg):
                    continue
                counters.pass_offline_6jet += 1

                jets_sorted = [j for j in jets_off if float(j.pt) > cfg.min_jet_pt]
                if not jets_sorted:
                    continue

                ht = float(sum(float(j.pt) for j in jets_sorted))

                delphes_jets = build_delphes_jets(
                    pf_chunk["Jet/Jet.PT"][i],
                    pf_chunk["Jet/Jet.Eta"][i],
                    pf_chunk["Jet/Jet.Phi"][i],
                    pf_chunk["Jet/Jet.BTag"][i],
                    pt_min=cfg.min_jet_pt,
                    eta_max=cfg.max_jet_eta,
                )
                btags, unmatched_b = propagate_btag(
                    jets_sorted, delphes_jets, dr_match=cfg.btag_match_dr
                )
                counters.btag_unmatched += len(unmatched_b)
                if unmatched_b:
                    counters.recluster_unmatched_events += 1
                    continue

                tags_all = [float(b) > cfg.min_btag for b in btags]
                if sum(tags_all) < cms_cfg.nb_tag_min:
                    continue
                counters.pass_ge2_btag += 1

                pool_pairs = [
                    (j, float(b))
                    for j, b in zip(jets_sorted, btags)
                    if float(j.pt) > cms_cfg.fit_pt_min
                ]
                if cms_cfg.max_jets_for_fit_pool is not None:
                    pool_pairs = pool_pairs[: cms_cfg.max_jets_for_fit_pool]
                pool = [j for j, _ in pool_pairs]
                if len(pool) < 6:
                    continue

                tags_pool = [b > cfg.min_btag for _, b in pool_pairs]
                if not _kinfit_pass(pool, tags_pool, cms_cfg):
                    continue
                counters.pass_kinfit += 1

                counters.jet_preselected += 1
                jet_feats, const_feats = _build_event_features(
                    jets_sorted,
                    cfg.max_constituents,
                    ht,
                    btags,
                )
                kept_jet_features.append(jet_feats)
                kept_const_features.append(const_feats)

    feat_dim = len(JET_FEATURE_NAMES)
    const_dim = len(CONSTITUENT_FEATURE_NAMES)
    class_dim = len(CLASS_NAMES)
    others_idx = CLASS_NAMES.index("others")

    if kept_jet_features:
        max_jets = max(len(ev) for ev in kept_jet_features)
        n_events = len(kept_jet_features)
        jet_features = np.zeros((n_events, max_jets, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((n_events, max_jets, class_dim), dtype=np.int8)
        const_features = np.zeros((n_events, max_jets, cfg.max_constituents, const_dim), dtype=np.float32)
        for i, (jets_ev, const_ev) in enumerate(zip(kept_jet_features, kept_const_features)):
            for j, (jet_feat, const_list) in enumerate(zip(jets_ev, const_ev)):
                jet_features[i, j, :] = jet_feat
                jet_labels[i, j, others_idx] = 1
                for k, cfeat in enumerate(const_list[: cfg.max_constituents]):
                    const_features[i, j, k, :] = cfeat
    else:
        max_jets = 0
        n_events = 0
        jet_features = np.zeros((0, 0, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((0, 0, class_dim), dtype=np.int8)
        const_features = np.zeros((0, 0, cfg.max_constituents, const_dim), dtype=np.float32)

    metadata = {
        "feature_names": JET_FEATURE_NAMES,
        "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "max_jets": max_jets,
        "max_constituents": cfg.max_constituents,
        "num_events": n_events,
        "counters": asdict(counters),
        "selection": asdict(cfg),
        "cms_selection": asdict(cms_cfg),
        "notes": "CMS-style preselection-only dataset; jet_labels set to 'others'.",
    }

    with open(tmp_output, "wb") as f:
        pickle.dump(
            {
                "jet_features": jet_features,
                "jet_labels": jet_labels,
                "constituent_features": const_features,
                "metadata": metadata,
            },
            f,
        )

    summary = {
        "num_events": n_events,
        "max_jets": max_jets,
        "counters": asdict(counters),
    }
    return str(tmp_output), summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel CMS preselection-only dataset builder (GNN-style jet/constituent features)."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Paths to Delphes ROOT files")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Data_QCD/qcd_cms_preselection/jet13dimWithConstitute/qcd_dataset_gnn_cms_preselection.pkl"),
        help="Merged output pickle",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: 30, capped by n_files and cores)",
    )
    parser.add_argument("--chunk", type=int, default=500, help="Uproot iterate step size")
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=Path("Data_QCD/qcd_cms_preselection/tmp_parallel_gnn_cms_preselection"),
        help="Temporary directory for per-file outputs",
    )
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
    default_workers = 30
    workers = args.workers or min(default_workers, len(input_files), os.cpu_count() or 1)

    total_events = 0
    for path in input_files:
        with uproot.open(path) as f:
            total_events += f["Delphes"].num_entries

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
                result_path, summary = future.result()
                tmp_paths.append(Path(result_path))
                summaries.append(summary)
                n_events = summary["num_events"] if summary else "?"
                max_jets = summary["max_jets"] if summary else "?"
                print(f"\nFinished {src} -> preselected_events={n_events}, max_jets={max_jets}")
    finally:
        done_evt.set()
        reporter_thread.join()

    if len(tmp_paths) != len(input_files):
        raise RuntimeError(f"Expected {len(input_files)} shards, got {len(tmp_paths)}. Check worker failures.")
    print(f"\nAll workers finished. Progress counter={progress_counter.value}/{total_events}")

    aggregated_counters = None
    total_main_events = 0
    max_jets_global = 0

    for summary in summaries:
        if summary is None:
            continue
        total_main_events += summary["num_events"]
        max_jets_global = max(max_jets_global, summary["max_jets"])
        counters = summary["counters"]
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
        const_features = np.zeros((0, 0, cfg.max_constituents, const_dim), dtype=np.float32)
    else:
        jet_features = np.zeros((total_main_events, max_jets_global, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((total_main_events, max_jets_global, class_dim), dtype=np.int8)
        const_features = np.zeros(
            (total_main_events, max_jets_global, cfg.max_constituents, const_dim), dtype=np.float32
        )

        offset = 0
        for tmp_path in tmp_paths:
            with open(tmp_path, "rb") as f:
                data = pickle.load(f)
            jets = data["jet_features"]
            labels = data["jet_labels"]
            consts = data["constituent_features"]

            if jets.size == 0:
                continue

            jets = _pad_jets(jets, max_jets_global)
            labels = _pad_jets(labels, max_jets_global)
            consts = _pad_jets(consts, max_jets_global)

            n = jets.shape[0]
            jet_features[offset:offset + n] = jets
            jet_labels[offset:offset + n] = labels
            const_features[offset:offset + n] = consts
            offset += n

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
        "notes": "CMS-style preselection-only dataset; jet_labels set to 'others'.",
    }

    with open(args.output, "wb") as f:
        pickle.dump(
            {
                "jet_features": jet_features,
                "jet_labels": jet_labels,
                "constituent_features": const_features,
                "metadata": metadata,
            },
            f,
        )

    if not args.keep_temp:
        shutil.rmtree(args.tmp_dir, ignore_errors=True)

    print(f"Saved merged dataset to {args.output}")
    print(
        f"Events: total={aggregated_counters['total_events']}, "
        f"preselected={aggregated_counters['jet_preselected']}"
    )
    print(f"max_jets={max_jets_global}, jet_features shape={jet_features.shape}")


if __name__ == "__main__":
    main()
