"""
CMS-inspired preselection + truth-matching for ttbar fully hadronic events (GNN-style output).

This variant differs from `Code/ttbar/preselection/utils/data_loader_forGNN.py` in the event selection:
  - HLT-like multijet thresholds (paper-style)
  - Offline 6-jet pT thresholds (60/50/40) within |eta|<2.4
  - b-tagging logic is the same as `data_loader_forGNN.py`:
      propagate Delphes Jet/Jet.BTag onto reclustered jets via greedy ΔR matching
  - Require >=2 b-tagged jets
  - Kinematic fit (energy-scale-only approximation) with P(chi2) > 0.09

Output format matches `Code/ttbar/preselection/utils/data_loader_forGNN.py`:
  - jet_features, jet_labels (one-hot), jet_mask
  - constituent_features, constituent_mask
  - metadata + counters
and an optional CantReconstruct dataset for preselected-but-not-fully-matched events.
"""

from __future__ import annotations

import itertools
import math
import pickle
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np
import uproot
from pyjet import cluster
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist
from tqdm import tqdm

import sys

_SHARED_UTILS_DIR = Path(__file__).resolve().parents[2] / "preselection" / "utils"
if str(_SHARED_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_UTILS_DIR))

from bTag_utils import build_delphes_jets, propagate_btag
from data_loader_forGNN import (
    CLASS_NAMES,
    CONSTITUENT_FEATURE_NAMES,
    JET_FEATURE_NAMES,
    SelectionConfig,
    _build_event_features,
    build_pf_candidates,
    delta_r,
    find_top_branches,
)


@dataclass
class CMSSelectionConfig:
    # HLT thresholds (paper-style; for unknown period we OR the paths)
    hlt_pt4: float = 50.0
    hlt_pt5: float = 40.0
    hlt_pt6: float = 30.0
    hlt_eta_max: float | None = 3.0

    # Offline thresholds
    off_eta_max: float = 2.4
    off_pt1_4: float = 60.0
    off_pt5: float = 50.0
    off_pt6: float = 40.0
    fit_pt_min: float = 30.0

    # b-tag (use propagated Delphes Jet/Jet.BTag; threshold comes from SelectionConfig.min_btag)
    nb_tag_min: int = 2

    # Kinematic fit configuration
    mw: float = 80.4
    pchi2_cut: float = 0.09
    rel_sigma_e_light: float = 0.10
    rel_sigma_e_b: float = 0.12
    max_jets_for_fit_pool: int | None = 8  # None => use all jets with pt>fit_pt_min


def _pass_hlt(jets_all: list, cms: CMSSelectionConfig) -> bool:
    jets = jets_all
    if cms.hlt_eta_max is not None:
        jets = [j for j in jets if abs(float(j.eta)) < cms.hlt_eta_max]
    jets = sorted(jets, key=lambda j: float(j.pt), reverse=True)

    cond1 = (
        len(jets) >= 5
        and all(float(j.pt) > cms.hlt_pt4 for j in jets[:4])
        and float(jets[4].pt) > cms.hlt_pt5
    )
    cond2 = (
        len(jets) >= 6
        and all(float(j.pt) > cms.hlt_pt4 for j in jets[:4])
        and float(jets[4].pt) > cms.hlt_pt5
        and float(jets[5].pt) > cms.hlt_pt6
    )
    return cond1 or cond2


def _pass_offline_6jet(jets_off: list, cms: CMSSelectionConfig) -> bool:
    if len(jets_off) < 6:
        return False
    if not all(float(j.pt) > cms.off_pt1_4 for j in jets_off[:4]):
        return False
    if float(jets_off[4].pt) <= cms.off_pt5:
        return False
    if float(jets_off[5].pt) <= cms.off_pt6:
        return False
    return True


def _p4_from_ptetaphim(pt: float, eta: float, phi: float, m: float):
    px = pt * math.cos(phi)
    py = pt * math.sin(phi)
    pz = pt * math.sinh(eta)
    p2 = px * px + py * py + pz * pz
    E = math.sqrt(max(p2 + m * m, 0.0))
    return (E, px, py, pz)


def _add_p4(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def _inv_mass(p4) -> float:
    E, px, py, pz = p4
    m2 = E * E - (px * px + py * py + pz * pz)
    return math.sqrt(max(m2, 0.0))


def _all_pairings4(idxs4):
    a, b, c, d = idxs4
    return [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]


def _rel_sigma_e(is_bjet: bool, cms: CMSSelectionConfig) -> float:
    return cms.rel_sigma_e_b if is_bjet else cms.rel_sigma_e_light


def _solve_kinfit_energy_scales(
    jets6: list,
    is_btag6: list[bool],
    w_pair1: tuple[int, int],
    w_pair2: tuple[int, int],
    b1: int,
    b2: int,
    cms: CMSSelectionConfig,
):
    p4_0 = [
        _p4_from_ptetaphim(float(j.pt), float(j.eta), float(j.phi), float(j.mass))
        for j in jets6
    ]
    relsig = [_rel_sigma_e(is_btag6[i], cms) for i in range(6)]

    def scaled_p4(i: int, s):
        E, px, py, pz = p4_0[i]
        si = float(s[i])
        return (si * E, si * px, si * py, si * pz)

    def m_jj(pair, s):
        return _inv_mass(_add_p4(scaled_p4(pair[0], s), scaled_p4(pair[1], s)))

    def m_bjj(bi, pair, s):
        return _inv_mass(_add_p4(scaled_p4(bi, s), _add_p4(scaled_p4(pair[0], s), scaled_p4(pair[1], s))))

    def objective(s):
        chi2 = 0.0
        for i in range(6):
            chi2 += ((float(s[i]) - 1.0) / relsig[i]) ** 2
        return chi2

    cons = [
        {"type": "eq", "fun": lambda s: m_jj(w_pair1, s) - cms.mw},
        {"type": "eq", "fun": lambda s: m_jj(w_pair2, s) - cms.mw},
        {"type": "eq", "fun": lambda s: m_bjj(b1, w_pair1, s) - m_bjj(b2, w_pair2, s)},
    ]

    x0 = np.ones(6, dtype=np.float64)
    bounds = [(0.2, 3.0)] * 6
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            message=r"Values in x were outside bounds during a minimize step, clipping to bounds",
        )
        res = minimize(
            objective,
            x0,
            method="SLSQP",
            constraints=cons,
            bounds=bounds,
            options={"maxiter": 200, "ftol": 1e-6, "disp": False},
        )
    if not res.success:
        return None, False
    return float(res.fun), True


def _kinfit_pass(jets_pool: list, tags_pool: list[bool], cms: CMSSelectionConfig) -> bool:
    b_idxs = [i for i, t in enumerate(tags_pool) if t]
    l_idxs = [i for i, t in enumerate(tags_pool) if not t]
    if len(b_idxs) < 2 or len(l_idxs) < 4:
        return False

    best_chi2 = None

    # dof estimate for this approximation (same convention as the test script)
    dof = 3

    for ib1, ib2 in itertools.combinations(b_idxs, 2):
        for lj4 in itertools.combinations(l_idxs, 4):
            for (j1, j2), (j3, j4) in _all_pairings4(lj4):
                for wA, wB in [((j1, j2), (j3, j4)), ((j3, j4), (j1, j2))]:
                    idx6 = [ib1, ib2, wA[0], wA[1], wB[0], wB[1]]
                    jets6 = [jets_pool[k] for k in idx6]
                    tags6 = [tags_pool[k] for k in idx6]
                    chi2_val, ok = _solve_kinfit_energy_scales(
                        jets6=jets6,
                        is_btag6=tags6,
                        w_pair1=(2, 3),
                        w_pair2=(4, 5),
                        b1=0,
                        b2=1,
                        cms=cms,
                    )
                    if not ok:
                        continue
                    if best_chi2 is None or chi2_val < best_chi2:
                        best_chi2 = chi2_val

    if best_chi2 is None:
        return False
    return bool(chi2_dist.sf(best_chi2, dof) > cms.pchi2_cut)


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

    # Extra (CMS-specific) cutflow counters (kept in metadata only)
    pass_hlt: int = 0
    pass_offline_6jet: int = 0
    pass_ge2_btag: int = 0
    pass_kinfit: int = 0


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
    cms_cfg: CMSSelectionConfig | None = None,
):
    if cms_cfg is None:
        cms_cfg = CMSSelectionConfig()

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
        "Particle.M1",
        "Particle.M2",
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

                        cands = build_pf_candidates(pf_chunk, i)
                        seq = cluster(cands, R=cfg.jet_R, p=-1)
                        jets_all = list(seq.inclusive_jets(ptmin=0.0))

                        if not _pass_hlt(jets_all, cms_cfg):
                            tick()
                            continue
                        counters.pass_hlt += 1

                        jets_off = [j for j in jets_all if abs(float(j.eta)) < cms_cfg.off_eta_max]
                        jets_off.sort(key=lambda j: float(j.pt), reverse=True)
                        if not _pass_offline_6jet(jets_off, cms_cfg):
                            tick()
                            continue
                        counters.pass_offline_6jet += 1

                        # Feature/matching jet collection: all jets with pt>30, |eta|<2.4 (same base as original)
                        jets_sorted = [j for j in jets_off if float(j.pt) > cfg.min_jet_pt]
                        if not jets_sorted:
                            tick()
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
                        btags, unmatched_b = propagate_btag(jets_sorted, delphes_jets, dr_match=cfg.btag_match_dr)
                        counters.btag_unmatched += len(unmatched_b)
                        if unmatched_b:
                            counters.recluster_unmatched_events += 1
                            tick()
                            continue

                        tags_all = [float(b) > cfg.min_btag for b in btags]
                        if sum(tags_all) < cms_cfg.nb_tag_min:
                            tick()
                            continue
                        counters.pass_ge2_btag += 1

                        # Kinfit pool: pt>30 jets, optionally capped to top-N by pT
                        pool_pairs = [
                            (j, float(b))
                            for j, b in zip(jets_sorted, btags)
                            if float(j.pt) > cms_cfg.fit_pt_min
                        ]
                        if cms_cfg.max_jets_for_fit_pool is not None:
                            pool_pairs = pool_pairs[: cms_cfg.max_jets_for_fit_pool]
                        pool = [j for j, _ in pool_pairs]
                        if len(pool) < 6:
                            tick()
                            continue

                        tags_pool = [b > cfg.min_btag for _, b in pool_pairs]
                        if not _kinfit_pass(pool, tags_pool, cms_cfg):
                            tick()
                            continue
                        counters.pass_kinfit += 1

                        counters.jet_preselected += 1

                        pids = parts_chunk["Particle.PID"][i]
                        status = parts_chunk["Particle.Status"][i]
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

                        # Fully matched: greedy unique matching of the 6 partons to distinct jets
                        pts_sel = np.array([float(j.pt) for j in jets_sorted], dtype=np.float64)
                        etas_sel = np.array([float(j.eta) for j in jets_sorted], dtype=np.float64)
                        phis_sel = np.array([float(j.phi) for j in jets_sorted], dtype=np.float64)
                        jets_used = np.zeros(len(pts_sel), dtype=bool)
                        jet_classes: List[int] = [6] * len(pts_sel)
                        full_match = True
                        for cls_idx in range(6):
                            p_idx = int(mapping[cls_idx])
                            best_j = None
                            best_dr = cfg.parton_match_dr
                            for j in range(len(pts_sel)):
                                if jets_used[j]:
                                    continue
                                dr = delta_r(etas_sel[j], phis_sel[j], float(eta_p[p_idx]), float(phi_p[p_idx]))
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
        const_features = np.zeros((n_events, max_jets, cfg.max_constituents, const_dim), dtype=np.float32)
        const_mask = np.zeros((n_events, max_jets, cfg.max_constituents), dtype=np.int8)
        for i, (jets_ev, const_ev, labels_ev) in enumerate(zip(kept_jet_features, kept_const_features, kept_labels)):
            for j, (jet_feat, const_list) in enumerate(zip(jets_ev, const_ev)):
                jet_features[i, j, :] = jet_feat
                jet_mask[i, j] = 1
                jet_labels[i, j, labels_ev[j]] = 1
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

    fractions = {
        "jet_preselection_over_total": counters.jet_preselected / counters.total_events if counters.total_events else 0.0,
        "full_match_over_total": counters.fully_matched / counters.total_events if counters.total_events else 0.0,
        "full_match_over_preselected": counters.fully_matched / max(counters.jet_preselected, 1),
    }

    metadata = {
        "feature_names": JET_FEATURE_NAMES,
        "constituent_feature_names": CONSTITUENT_FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "max_jets": max_jets,
        "max_constituents": cfg.max_constituents,
        "num_events": n_events,
        "selection": asdict(cfg),
        "cms_selection": asdict(cms_cfg),
        "counters": asdict(counters),
        "fractions": fractions,
        "total_entries": total_entries,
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

    # CantReconstruct dataset (preselected but mapping/match failed)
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
            "cms_selection": asdict(cms_cfg),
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
    return None
