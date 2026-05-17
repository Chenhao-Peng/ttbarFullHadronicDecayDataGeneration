"""
Data extraction and truth-matching for ttbar fully hadronic events.

This variant outputs GNN-style features:
- Per-jet: 13 features matching Datas/data_loader_13.py
- Per-constituent (top N by pt): d_eta, d_phi, pt, E, charge,
  isElectron, isMuon, isPhoton, isChargedHadron, isNeutralHadron

Selection and matching logic follows Datas/data_loader_13.py.
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import uproot
from tqdm import tqdm
from pyjet import cluster

from bTag_utils import build_delphes_jets, propagate_btag
from jet_shape_utils import (
    compute_frac_pt_from_constituents,
    compute_ptd_from_constituents,
    major_minor_axes_from_constituents,
)


JET_FEATURE_NAMES = [
    "pt",
    "eta",
    "phi",
    "pt_over_ht",
    "btag_score",
    "ptd",
    "s1",
    "s2",
    "frac_charged_had",
    "frac_photon",
    "frac_neutral_had",
    "frac_electron",
    "frac_muon",
]

CONSTITUENT_FEATURE_NAMES = [
    "delta_eta",
    "delta_phi",
    "pt",
    "energy",
    "charge",
    "is_electron",
    "is_muon",
    "is_photon",
    "is_charged_hadron",
    "is_neutral_hadron",
]

CLASS_NAMES = ["b1", "b2", "up1", "up2", "down1", "down2", "others"]


@dataclass
class SelectionConfig:
    min_jet_pt: float = 30.0
    max_jet_eta: float = 2.4
    high_pt_threshold: float = 40.0
    min_jets_for_event: int = 6
    min_high_pt_jets: int = 6
    min_ht: float = 450.0
    min_btag: float = 0.5
    jet_R: float = 0.3
    parton_match_dr: float = 0.3
    btag_match_dr: float = 0.25
    max_constituents: int = 40
    parton_status: int = 23
    parton_statuses: tuple = (22, 23, 44, 51, 52, 62)
    max_w_descendant_depth: int = 8


def delta_r(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    dphi = phi1 - phi2
    while dphi > math.pi:
        dphi -= 2 * math.pi
    while dphi < -math.pi:
        dphi += 2 * math.pi
    deta = eta1 - eta2
    return math.hypot(deta, dphi)


def wrap_dphi(dphi: float) -> float:
    while dphi > math.pi:
        dphi -= 2 * math.pi
    while dphi < -math.pi:
        dphi += 2 * math.pi
    return dphi


def build_pf_candidates(tree_chunk, idx: int) -> np.ndarray:
    trk_pt = tree_chunk["EFlowTrack/EFlowTrack.PT"][idx]
    trk_eta = tree_chunk["EFlowTrack/EFlowTrack.Eta"][idx]
    trk_phi = tree_chunk["EFlowTrack/EFlowTrack.Phi"][idx]
    trk_mass = tree_chunk["EFlowTrack/EFlowTrack.Mass"][idx]
    trk_pid = tree_chunk["EFlowTrack/EFlowTrack.PID"][idx]
    trk_charge = tree_chunk["EFlowTrack/EFlowTrack.Charge"][idx]

    pho_et = tree_chunk["EFlowPhoton/EFlowPhoton.ET"][idx]
    pho_eta = tree_chunk["EFlowPhoton/EFlowPhoton.Eta"][idx]
    pho_phi = tree_chunk["EFlowPhoton/EFlowPhoton.Phi"][idx]
    pho_mass = np.zeros_like(pho_et)

    neu_et = tree_chunk["EFlowNeutralHadron/EFlowNeutralHadron.ET"][idx]
    neu_eta = tree_chunk["EFlowNeutralHadron/EFlowNeutralHadron.Eta"][idx]
    neu_phi = tree_chunk["EFlowNeutralHadron/EFlowNeutralHadron.Phi"][idx]
    neu_mass = tree_chunk["EFlowNeutralHadron/EFlowNeutralHadron.E"][idx] * 0.0

    if "EFlowMuon/EFlowMuon.PT" in tree_chunk:
        mu_pt = tree_chunk["EFlowMuon/EFlowMuon.PT"][idx]
        mu_eta = tree_chunk["EFlowMuon/EFlowMuon.Eta"][idx]
        mu_phi = tree_chunk["EFlowMuon/EFlowMuon.Phi"][idx]
        if "EFlowMuon/EFlowMuon.Mass" in tree_chunk:
            mu_mass = tree_chunk["EFlowMuon/EFlowMuon.Mass"][idx]
        else:
            mu_mass = np.zeros_like(mu_pt)
        mu_pid = np.full_like(mu_pt, 13)
        mu_charge = np.ones_like(mu_pt)
    else:
        mu_pt = np.array([], dtype=np.float32)
        mu_eta = np.array([], dtype=np.float32)
        mu_phi = np.array([], dtype=np.float32)
        mu_mass = np.array([], dtype=np.float32)
        mu_pid = np.array([], dtype=np.int32)
        mu_charge = np.array([], dtype=np.int32)

    pt = np.concatenate([trk_pt, pho_et, neu_et, mu_pt])
    eta = np.concatenate([trk_eta, pho_eta, neu_eta, mu_eta])
    phi = np.concatenate([trk_phi, pho_phi, neu_phi, mu_phi])
    mass = np.concatenate([trk_mass, pho_mass, neu_mass, mu_mass])
    pid = np.concatenate(
        [
            trk_pid,
            np.full_like(pho_et, 22, dtype=np.int32),
            np.full_like(neu_et, 130, dtype=np.int32),
            mu_pid,
        ]
    )
    charge = np.concatenate(
        [
            trk_charge,
            np.zeros_like(pho_et, dtype=np.int32),
            np.zeros_like(neu_et, dtype=np.int32),
            mu_charge,
        ]
    )

    n = len(pt)
    cands = np.zeros(
        n,
        dtype=[
            ("pT", "f8"),
            ("eta", "f8"),
            ("phi", "f8"),
            ("mass", "f8"),
            ("pid", "i4"),
            ("charge", "i4"),
            ("user_index", "i4"),
        ],
    )
    cands["pT"] = pt
    cands["eta"] = eta
    cands["phi"] = phi
    cands["mass"] = mass
    cands["pid"] = pid
    cands["charge"] = charge
    cands["user_index"] = np.arange(n, dtype=np.int32)
    return cands


def find_top_branches(
    pids: np.ndarray,
    status: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    cfg: SelectionConfig,
) -> Tuple[Dict[int, int] | None, Dict[str, bool]]:
    stats = {"top_pair": False, "bw_found": False, "ud_found": False}

    top_idxs = [i for i, pid in enumerate(pids) if pid == 6]
    tbar_idxs = [i for i, pid in enumerate(pids) if pid == -6]
    stats["top_pair"] = bool(top_idxs and tbar_idxs)

    def children_of(parent_idx: int, pid_set: set[int]) -> List[int]:
        return [
            i
            for i, (pid, st) in enumerate(zip(pids, status))
            if abs(pid) in pid_set
            and (m1[i] == parent_idx or m2[i] == parent_idx)
        ]

    def descendants_of(parent_idx: int, pid_set: set[int], max_depth: int) -> List[Tuple[int, int]]:
        found: List[Tuple[int, int]] = []
        visited_depth = {parent_idx: 0}
        frontier: deque[Tuple[int, int]] = deque([(parent_idx, 0)])
        while frontier:
            node, depth = frontier.popleft()
            if depth >= max_depth:
                continue
            for i, pid in enumerate(pids):
                if m1[i] != node and m2[i] != node:
                    continue
                next_depth = depth + 1
                prev_depth = visited_depth.get(i)
                if prev_depth is not None and prev_depth <= next_depth:
                    continue
                visited_depth[i] = next_depth
                if abs(pid) in pid_set:
                    found.append((i, next_depth))
                frontier.append((i, next_depth))
        return found

    def find_top_candidates(target_pid: int) -> List[int]:
        idxs = [i for i, pid in enumerate(pids) if pid == target_pid]
        candidates = []
        for idx in idxs:
            has_b = len(children_of(idx, {5})) > 0
            has_w = len(children_of(idx, {24})) > 0
            if has_b and has_w:
                candidates.append(idx)
        return candidates

    top_candidates = find_top_candidates(6)
    tbar_candidates = find_top_candidates(-6)
    stats["bw_found"] = bool(top_candidates and tbar_candidates)
    if not stats["bw_found"]:
        return None, stats

    def build_branch(t_idx: int) -> Dict[str, int] | None:
        b_cands = children_of(t_idx, {5})
        w_cands = children_of(t_idx, {24})
        if not b_cands or not w_cands:
            return None
        b = b_cands[0]
        w = w_cands[0]

        q_cands = descendants_of(w, {1, 2, 3, 4}, max_depth=cfg.max_w_descendant_depth)
        ups = [(idx, depth) for idx, depth in q_cands if abs(pids[idx]) in (2, 4)]
        dns = [(idx, depth) for idx, depth in q_cands if abs(pids[idx]) in (1, 3)]
        if not ups or not dns:
            return None

        def is_ancestor(anc: int, child: int) -> bool:
            stack = [child]
            seen = set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                for parent in (m1[cur], m2[cur]):
                    if parent == -1:
                        continue
                    if parent == anc:
                        return True
                    stack.append(parent)
            return False

        up_depths = sorted({d for _, d in ups})
        down_depths = sorted({d for _, d in dns})

        chosen_u = None
        chosen_d = None
        for du in up_depths:
            ups_at = [idx for idx, depth in ups if depth == du]
            for dd in down_depths:
                dns_at = [idx for idx, depth in dns if depth == dd]
                for u_idx in ups_at:
                    for d_idx in dns_at:
                        if u_idx == d_idx:
                            continue
                        if is_ancestor(u_idx, d_idx) or is_ancestor(d_idx, u_idx):
                            continue
                        chosen_u = u_idx
                        chosen_d = d_idx
                        break
                    if chosen_u is not None:
                        break
                if chosen_u is not None:
                    break
            if chosen_u is not None:
                break

        if chosen_u is None or chosen_d is None:
            return None
        return {"b": b, "u": chosen_u, "d": chosen_d}

    valid_top = [(idx, build_branch(idx)) for idx in top_candidates]
    valid_top = [(idx, br) for idx, br in valid_top if br is not None]
    valid_tbar = [(idx, build_branch(idx)) for idx in tbar_candidates]
    valid_tbar = [(idx, br) for idx, br in valid_tbar if br is not None]
    stats["ud_found"] = bool(valid_top and valid_tbar)
    if not stats["ud_found"]:
        return None, stats

    top_idx, branch_t = valid_top[-1]
    tbar_idx, branch_tbar = valid_tbar[-1]
    if branch_t is None or branch_tbar is None:
        return None, stats

    return {
        0: branch_t["b"],
        1: branch_tbar["b"],
        2: branch_t["u"],
        3: branch_tbar["u"],
        4: branch_t["d"],
        5: branch_tbar["d"],
    }, stats


@dataclass
class Counters:
    total_events: int = 0
    jet_preselected: int = 0
    parton_available: int = 0
    fully_matched: int = 0
    btag_unmatched: int = 0
    recluster_unmatched_events: int = 0
    top_pair: int = 0
    bw_found: int = 0
    ud_found: int = 0


def _constituent_flags(pid: int, charge: int) -> Tuple[int, int, int, int, int]:
    is_e = 1 if abs(pid) == 11 else 0
    is_mu = 1 if abs(pid) == 13 else 0
    is_ph = 1 if pid == 22 else 0
    if is_e or is_mu or is_ph:
        is_ch = 0
        is_neu = 0
    else:
        is_ch = 1 if charge != 0 else 0
        is_neu = 1 if charge == 0 else 0
    return is_e, is_mu, is_ph, is_ch, is_neu


def _constituent_energy(c) -> float:
    if hasattr(c, "e"):
        return float(c.e)
    p = c.pt * math.cosh(c.eta)
    return float(math.sqrt(p * p + c.mass * c.mass))


def _build_event_features(jets_sorted, max_constituents: int, ht: float, btags: List[float]):
    jet_feats: List[List[float]] = []
    const_feats: List[List[List[float]]] = []

    for idx_j, jet in enumerate(jets_sorted):
        pt_val = float(jet.pt)
        jet_eta = float(jet.eta)
        jet_phi = float(jet.phi)
        pt_over_ht = pt_val / ht if ht > 0 else 0.0
        btag_val = float(btags[idx_j]) if idx_j < len(btags) else 0.0

        const_list = list(jet.constituents())
        const_list.sort(key=lambda c: c.pt, reverse=True)
        const_vecs: List[List[float]] = []

        ptd_val = compute_ptd_from_constituents(const_list)
        s1, s2 = major_minor_axes_from_constituents(const_list, jet_eta, jet_phi)
        frac_ch, frac_ph, frac_neu, frac_e, frac_mu = compute_frac_pt_from_constituents(const_list)
        jet_feats.append(
            [
                pt_val,
                jet_eta,
                jet_phi,
                pt_over_ht,
                btag_val,
                ptd_val,
                s1,
                s2,
                frac_ch,
                frac_ph,
                frac_neu,
                frac_e,
                frac_mu,
            ]
        )

        for c in const_list[:max_constituents]:
            pid = int(getattr(c, "pid", 0))
            charge = int(getattr(c, "charge", 0))
            is_e, is_mu, is_ph, is_ch, is_neu = _constituent_flags(pid, charge)
            const_vecs.append(
                [
                    float(c.eta) - jet_eta,
                    wrap_dphi(float(c.phi) - jet_phi),
                    float(c.pt),
                    _constituent_energy(c),
                    float(charge),
                    float(is_e),
                    float(is_mu),
                    float(is_ph),
                    float(is_ch),
                    float(is_neu),
                ]
            )
        const_feats.append(const_vecs)
    return jet_feats, const_feats


def process_file(
    file_path: Path | List[Path],
    output_path: Path,
    cfg: SelectionConfig,
    chunk: int = 500,
    max_events: int | None = None,
    progress_cb: Callable[[int], None] | None = None,
    disable_tqdm: bool = False,
    output_path_cant: Path | None = None,
    return_summary: bool = False,
):
    file_paths = [file_path] if isinstance(file_path, (str, Path)) else list(file_path)
    file_paths = [Path(p) for p in file_paths]

    total_entries = 0
    for path in file_paths:
        with uproot.open(path) as f:
            total_entries += f["Delphes"].num_entries

    counters = Counters(total_events=total_entries)
    kept_jet_features: List[List[List[float]]] = []
    kept_const_features: List[List[List[List[float]]]] = []
    kept_labels: List[List[int]] = []
    kept_cant_jets: List[List[List[float]]] = []
    kept_cant_consts: List[List[List[List[float]]]] = []

    branches_parts = [
        "Particle.PID",
        "Particle.Status",
        "Particle.PT",
        "Particle.Eta",
        "Particle.Phi",
        "Particle.Mass",
        "Particle.M1",
        "Particle.M2",
        "Particle.Charge",
    ]

    total_for_bar = counters.total_events if max_events is None else min(counters.total_events, max_events)
    processed = 0

    with tqdm(total=total_for_bar, desc="Processing events", disable=disable_tqdm) as pbar:
        def tick():
            pbar.update(1)
            if progress_cb is not None:
                progress_cb(1)

        for path in file_paths:
            with uproot.open(path) as f:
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
                pf_iter = tree.iterate(branches_pf, step_size=chunk, library="np")
                part_iter = tree.iterate(branches_parts, step_size=chunk, library="np")

                for pf_chunk, parts_chunk in zip(pf_iter, part_iter):
                    n_chunk_events = len(pf_chunk["EFlowTrack/EFlowTrack.PT"])
                    for i in range(n_chunk_events):
                        if max_events is not None and processed >= max_events:
                            break
                        processed += 1

                        if processed % 10000 == 0:
                            frac_top = counters.top_pair / processed
                            frac_bw = counters.bw_found / processed
                            frac_ud = counters.ud_found / processed
                            frac_pre = counters.jet_preselected / processed
                            frac_map = counters.parton_available / processed
                            frac_full = counters.fully_matched / processed
                            tqdm.write(
                                f"Processed={processed} "
                                f"top_pair={counters.top_pair} ({frac_top:.4f}) "
                                f"bW={counters.bw_found} ({frac_bw:.4f}) "
                                f"ud={counters.ud_found} ({frac_ud:.4f}) "
                                f"preselected={counters.jet_preselected} ({frac_pre:.4f}) "
                                f"reclu_unmatched={counters.recluster_unmatched_events} "
                                f"mapped6={counters.parton_available} ({frac_map:.4f}) "
                                f"fully_matched={counters.fully_matched} ({frac_full:.4f})",
                                file=sys.stderr,
                            )

                        cands = build_pf_candidates(pf_chunk, i)
                        seq = cluster(cands, R=cfg.jet_R, p=-1)
                        jets_all = seq.inclusive_jets(ptmin=0.0)
                        jets = [j for j in jets_all if j.pt > cfg.min_jet_pt and abs(j.eta) < cfg.max_jet_eta]
                        jets_sorted = sorted(jets, key=lambda j: j.pt, reverse=True)
                        pts_sel = np.array([j.pt for j in jets_sorted], dtype=np.float64)
                        etas_sel = np.array([j.eta for j in jets_sorted], dtype=np.float64)
                        phis_sel = np.array([j.phi for j in jets_sorted], dtype=np.float64)

                        if (pts_sel > cfg.high_pt_threshold).sum() < cfg.min_high_pt_jets:
                            tick()
                            continue

                        ht = float(pts_sel.sum())
                        if ht < cfg.min_ht:
                            tick()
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
                        btags, unmatched_b = propagate_btag(jets_sorted, delphes_jets, dr_match=cfg.btag_match_dr)
                        counters.btag_unmatched += len(unmatched_b)

                        if unmatched_b:
                            counters.recluster_unmatched_events += 1
                            tick()
                            continue

                        if not any(b > cfg.min_btag for b in btags):
                            tick()
                            continue

                        counters.jet_preselected += 1

                        pids = parts_chunk["Particle.PID"][i]
                        status = parts_chunk["Particle.Status"][i]
                        pt_p = parts_chunk["Particle.PT"][i]
                        eta_p = parts_chunk["Particle.Eta"][i]
                        phi_p = parts_chunk["Particle.Phi"][i]
                        m1 = parts_chunk["Particle.M1"][i]
                        m2 = parts_chunk["Particle.M2"][i]

                        mapping, stats = find_top_branches(pids, status, m1, m2, cfg)
                        if stats.get("top_pair"):
                            counters.top_pair += 1
                        if stats.get("bw_found"):
                            counters.bw_found += 1
                        if stats.get("ud_found"):
                            counters.ud_found += 1

                        jet_feats, const_feats = _build_event_features(
                            jets_sorted,
                            cfg.max_constituents,
                            ht,
                            btags,
                        )

                        if mapping is None:
                            if jet_feats:
                                kept_cant_jets.append(jet_feats)
                                kept_cant_consts.append(const_feats)
                            tick()
                            continue
                        counters.parton_available += 1

                        jets_used = np.zeros(len(pts_sel), dtype=bool)
                        jet_classes: List[int] = [6] * len(pts_sel)
                        full_match = True
                        for cls_idx in range(6):
                            p_idx = mapping[cls_idx]
                            best_j = None
                            best_dr = cfg.parton_match_dr
                            for j in range(len(pts_sel)):
                                if jets_used[j]:
                                    continue
                                dr = delta_r(etas_sel[j], phis_sel[j], eta_p[p_idx], phi_p[p_idx])
                                if dr < best_dr:
                                    best_dr = dr
                                    best_j = j
                            if best_j is None:
                                full_match = False
                                break
                            jet_classes[best_j] = cls_idx
                            jets_used[best_j] = True

                        if full_match:
                            counters.fully_matched += 1
                            kept_jet_features.append(jet_feats)
                            kept_const_features.append(const_feats)
                            kept_labels.append(jet_classes)
                        else:
                            if jet_feats:
                                kept_cant_jets.append(jet_feats)
                                kept_cant_consts.append(const_feats)
                        tick()
                    if max_events is not None and processed >= max_events:
                        break
            if max_events is not None and processed >= max_events:
                break

    feat_dim = len(JET_FEATURE_NAMES)
    const_dim = len(CONSTITUENT_FEATURE_NAMES)
    class_dim = len(CLASS_NAMES)

    if kept_jet_features:
        max_jets = max(len(ev) for ev in kept_jet_features)
        n_events = len(kept_jet_features)
        jet_features = np.zeros((n_events, max_jets, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((n_events, max_jets, class_dim), dtype=np.int8)
        jet_mask = np.zeros((n_events, max_jets), dtype=np.int8)
        const_features = np.zeros(
            (n_events, max_jets, cfg.max_constituents, const_dim), dtype=np.float32
        )
        const_mask = np.zeros((n_events, max_jets, cfg.max_constituents), dtype=np.int8)

        for i, (jets_ev, const_ev, classes) in enumerate(
            zip(kept_jet_features, kept_const_features, kept_labels)
        ):
            for j, (jet_feat, const_list, cls_idx) in enumerate(zip(jets_ev, const_ev, classes)):
                jet_features[i, j, :] = jet_feat
                jet_labels[i, j, cls_idx] = 1
                jet_mask[i, j] = 1
                for k, cfeat in enumerate(const_list[: cfg.max_constituents]):
                    const_features[i, j, k, :] = cfeat
                    const_mask[i, j, k] = 1
    else:
        max_jets = 0
        n_events = 0
        jet_features = np.zeros((0, 0, feat_dim), dtype=np.float32)
        jet_labels = np.zeros((0, 0, class_dim), dtype=np.int8)
        jet_mask = np.zeros((0, 0), dtype=np.int8)
        const_features = np.zeros((0, 0, cfg.max_constituents, const_dim), dtype=np.float32)
        const_mask = np.zeros((0, 0, cfg.max_constituents), dtype=np.int8)

    metadata = {
        "feature_names": JET_FEATURE_NAMES,
        "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "max_jets": max_jets,
        "max_constituents": cfg.max_constituents,
        "num_events": n_events,
        "counters": asdict(counters),
        "selection": asdict(cfg),
        "fractions": {
            "jet_preselection_over_total": counters.jet_preselected / counters.total_events,
            "full_match_over_total": counters.fully_matched / counters.total_events,
            "full_match_over_preselected": counters.fully_matched / max(counters.jet_preselected, 1),
        },
    }

    with open(output_path, "wb") as f:
        pickle.dump(
            {
                "jet_features": jet_features,
                "jet_labels": jet_labels,
                "jet_mask": jet_mask,
                "constituent_features": const_features,
                "constituent_mask": const_mask,
                "metadata": metadata,
            },
            f,
        )

    if kept_cant_jets:
        max_jets_cant = max(len(ev) for ev in kept_cant_jets)
        n_events_cant = len(kept_cant_jets)
        jet_features_cant = np.zeros((n_events_cant, max_jets_cant, feat_dim), dtype=np.float32)
        jet_mask_cant = np.zeros((n_events_cant, max_jets_cant), dtype=np.int8)
        const_features_cant = np.zeros(
            (n_events_cant, max_jets_cant, cfg.max_constituents, const_dim), dtype=np.float32
        )
        const_mask_cant = np.zeros((n_events_cant, max_jets_cant, cfg.max_constituents), dtype=np.int8)
        for i, (jets_ev, const_ev) in enumerate(zip(kept_cant_jets, kept_cant_consts)):
            for j, (jet_feat, const_list) in enumerate(zip(jets_ev, const_ev)):
                jet_features_cant[i, j, :] = jet_feat
                jet_mask_cant[i, j] = 1
                for k, cfeat in enumerate(const_list[: cfg.max_constituents]):
                    const_features_cant[i, j, k, :] = cfeat
                    const_mask_cant[i, j, k] = 1
        metadata_cant = {
            "feature_names": JET_FEATURE_NAMES,
            "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
            "max_jets": max_jets_cant,
            "max_constituents": cfg.max_constituents,
            "num_events": n_events_cant,
            "selection": asdict(cfg),
            "counters": asdict(counters),
        }
        if output_path_cant is not None:
            with open(output_path_cant, "wb") as f:
                pickle.dump(
                    {
                        "jet_features": jet_features_cant,
                        "jet_mask": jet_mask_cant,
                        "constituent_features": const_features_cant,
                        "constituent_mask": const_mask_cant,
                        "metadata": metadata_cant,
                    },
                    f,
                )

    if return_summary:
        return {
            "main": {
                "num_events": n_events,
                "max_jets": max_jets,
                "counters": asdict(counters),
                "total_entries": total_entries,
            },
            "cant": {
                "num_events": len(kept_cant_jets),
                "max_jets": max(len(ev) for ev in kept_cant_jets) if kept_cant_jets else 0,
                "total_entries": total_entries,
            },
        }
    if not return_summary:
        print(f"Saved dataset to {output_path}")
        print(
            f"Events: total={counters.total_events}, preselected={counters.jet_preselected}, "
            f"reclu_unmatched={counters.recluster_unmatched_events}, "
            f"parton_available={counters.parton_available}, fully_matched={counters.fully_matched}"
        )
        print(
            f"max_jets={max_jets}, jet_features shape={jet_features.shape}, "
            f"constituent_features shape={const_features.shape}"
        )
        if output_path_cant is not None and kept_cant_jets:
            print(
                f"Saved CantReconstruct dataset to {output_path_cant} "
                f"(events={len(kept_cant_jets)}, max_jets={max_jets_cant})"
            )


def main():
    parser = argparse.ArgumentParser(description="Build ttbar dataset with GNN-friendly jet/constituent features.")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[Path("ttbar_prod_1/Events/run_01_decayed_1/tag_2_delphes_events.root")],
        help="One or more paths to Delphes ROOT files (merged into a single dataset)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ttbar_dataset_gnn.pkl"),
        help="Output pickle path",
    )
    parser.add_argument(
        "--output-cant",
        type=Path,
        default=None,
        help="Optional output path for CantReconstruct dataset",
    )
    parser.add_argument("--step", type=int, default=500, help="Uproot iterate step size")
    parser.add_argument("--max-events", type=int, default=None, help="Optional limit on events to process")
    args = parser.parse_args()

    if args.output_cant is None:
        args.output_cant = args.output.with_name(args.output.stem + "_CantReconstruct" + args.output.suffix)

    cfg = SelectionConfig()
    process_file(
        args.input,
        args.output,
        cfg,
        chunk=args.step,
        max_events=args.max_events,
        output_path_cant=args.output_cant,
    )


if __name__ == "__main__":
    main()
