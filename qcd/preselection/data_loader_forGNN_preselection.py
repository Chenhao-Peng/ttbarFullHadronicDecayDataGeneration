from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import numpy as np
import uproot
from pyjet import cluster
from tqdm import tqdm

UTILS_DIR = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from data_loader_forGNN import (
    CLASS_NAMES,
    CONSTITUENT_FEATURE_NAMES,
    JET_FEATURE_NAMES,
    SelectionConfig,
    _build_event_features,
    build_pf_candidates,
)
from bTag_utils import build_delphes_jets, propagate_btag


@dataclass
class Counters:
    total_events: int = 0
    jet_preselected: int = 0
    btag_unmatched: int = 0
    recluster_unmatched_events: int = 0


def process_files(
    input_files: List[Path],
    output_path: Path,
    cfg: SelectionConfig,
    chunk: int = 500,
    max_events: int | None = None,
) -> None:
    kept_jet_features: List[List[List[float]]] = []
    kept_const_features: List[List[List[List[float]]]] = []
    counters = Counters()

    total_events = 0
    for file_path in input_files:
        with uproot.open(file_path) as f:
            total_events += f["Delphes"].num_entries
    if max_events is not None:
        total_events = min(total_events, max_events)

    with tqdm(total=total_events, unit="evt") as pbar:
        for file_path in input_files:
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

                stop_early = False
                for pf_chunk in tree.iterate(branches_pf, step_size=chunk, library="np"):
                    n_chunk_events = len(pf_chunk["EFlowTrack/EFlowTrack.PT"])
                    for i in range(n_chunk_events):
                        if max_events is not None and counters.total_events >= max_events:
                            stop_early = True
                            break
                        counters.total_events += 1
                        pbar.update(1)

                        cands = build_pf_candidates(pf_chunk, i)
                        seq = cluster(cands, R=cfg.jet_R, p=-1)
                        jets_all = seq.inclusive_jets(ptmin=0.0)
                        jets = [
                            j
                            for j in jets_all
                            if j.pt > cfg.min_jet_pt and abs(j.eta) < cfg.max_jet_eta
                        ]
                        jets_sorted = sorted(jets, key=lambda j: j.pt, reverse=True)
                        pts_sel = np.array([j.pt for j in jets_sorted], dtype=np.float64)

                        if (pts_sel > cfg.high_pt_threshold).sum() < cfg.min_high_pt_jets:
                            continue

                        ht = float(pts_sel.sum())
                        if ht < cfg.min_ht:
                            continue

                        delphes_pt = pf_chunk["Jet/Jet.PT"][i]
                        delphes_eta = pf_chunk["Jet/Jet.Eta"][i]
                        delphes_phi = pf_chunk["Jet/Jet.Phi"][i]
                        delphes_btag = pf_chunk["Jet/Jet.BTag"][i]
                        delphes_jets = build_delphes_jets(
                            delphes_pt,
                            delphes_eta,
                            delphes_phi,
                            delphes_btag,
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

                        if not any(b > cfg.min_btag for b in btags):
                            continue

                        counters.jet_preselected += 1
                        jet_feats, const_feats = _build_event_features(
                            jets_sorted,
                            cfg.max_constituents,
                            ht,
                            btags,
                        )
                        kept_jet_features.append(jet_feats)
                        kept_const_features.append(const_feats)

                    if stop_early:
                        break

            if max_events is not None and counters.total_events >= max_events:
                break

    feat_dim = len(JET_FEATURE_NAMES)
    const_dim = len(CONSTITUENT_FEATURE_NAMES)
    class_dim = len(CLASS_NAMES)
    others_idx = CLASS_NAMES.index("others")

    if kept_jet_features:
        max_jets = max(len(ev) for ev in kept_jet_features)
        n_events = len(kept_jet_features)
        jet_features = np.zeros((n_events, max_jets, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((n_events, max_jets, class_dim), dtype=np.int8)
        const_features = np.zeros(
            (n_events, max_jets, cfg.max_constituents, const_dim), dtype=np.float32
        )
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
        "notes": "Preselection-only dataset; jet_labels set to 'others'.",
    }

    with open(output_path, "wb") as f:
        pickle.dump(
            {
                "jet_features": jet_features,
                "jet_labels": jet_labels,
                "constituent_features": const_features,
                "metadata": metadata,
            },
            f,
        )

    print(f"Saved dataset to {output_path}")
    print(
        "Events: total={total}, preselected={preselected}".format(
            total=counters.total_events, preselected=counters.jet_preselected
        )
    )
    print(
        f"max_jets={max_jets}, jet_features shape={jet_features.shape}, "
        f"constituent_features shape={const_features.shape}",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build preselection-only dataset with GNN-style jet/constituent features."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Paths to Delphes ROOT files")
    parser.add_argument("--output", type=Path, default=Path("Data_QCD/qcd_preselection/jet13dimWithConstitute/qcd_dataset_gnn_preselection.pkl"))
    parser.add_argument("--chunk", type=int, default=500, help="Uproot iterate step size")
    parser.add_argument("--max-events", type=int, default=None, help="Stop after this many events")
    args = parser.parse_args()

    cfg = SelectionConfig()
    process_files(args.input, args.output, cfg, chunk=args.chunk, max_events=args.max_events)


if __name__ == "__main__":
    main()
