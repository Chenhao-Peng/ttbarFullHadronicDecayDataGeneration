"""
Utilities to align reclustered jets with Delphes jets and propagate b-tag information.

Functions:
- delta_r: compute angular distance.
- build_delphes_jets: build a simple list of Delphes jets from branch arrays with optional pt/eta cuts.
- match_jets_greedy: one-to-one greedy ΔR matching, returns pairs and unmatched indices.
- propagate_btag: copy b-tag flags from matched Delphes jets onto reclustered jets (unmatched -> 0).
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def delta_r(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    """Compute ΔR between two (eta, phi)."""
    dphi = phi1 - phi2
    while dphi > math.pi:
        dphi -= 2 * math.pi
    while dphi < -math.pi:
        dphi += 2 * math.pi
    deta = eta1 - eta2
    return math.hypot(deta, dphi)


def build_delphes_jets(
    pt: Sequence[float],
    eta: Sequence[float],
    phi: Sequence[float],
    btag: Sequence[float],
    pt_min: float | None = None,
    eta_max: float | None = None,
) -> List[dict]:
    """Collect Delphes jets as a list of dicts with optional pt/eta preselection."""
    jets: List[dict] = []
    for i in range(len(pt)):
        pt_i = float(pt[i])
        eta_i = float(eta[i])
        if pt_min is not None and pt_i <= pt_min:
            continue
        if eta_max is not None and abs(eta_i) >= eta_max:
            continue
        jets.append({"pt": pt_i, "eta": eta_i, "phi": float(phi[i]), "btag": float(btag[i])})
    return jets


def match_jets_greedy(reclustered, delphes: List[dict], dr_max: float) -> Tuple[list, list, list]:
    """
    One-to-one greedy matching of reclustered jets to Delphes jets within dr_max.
    Returns (pairs, unmatched_reclustered, unmatched_delphes) where pairs is (irec, jdel, dr, rel_pt_diff).
    """
    used = [False] * len(delphes)
    pairs = []
    for i, jet in enumerate(reclustered):
        best = None
        best_dr = dr_max
        for j, dj in enumerate(delphes):
            if used[j]:
                continue
            dr = delta_r(jet.eta, jet.phi, dj["eta"], dj["phi"])
            if dr < best_dr:
                best_dr = dr
                best = j
        if best is not None:
            used[best] = True
            rel_pt_diff = (jet.pt - delphes[best]["pt"]) / delphes[best]["pt"] if delphes[best]["pt"] > 0 else 0.0
            pairs.append((i, best, best_dr, rel_pt_diff))
    matched_re = {p[0] for p in pairs}
    unmatched_re = [i for i in range(len(reclustered)) if i not in matched_re]
    unmatched_delphes = [j for j, flag in enumerate(used) if not flag]
    return pairs, unmatched_re, unmatched_delphes


def propagate_btag(reclustered, delphes: List[dict], dr_match: float):
    """
    Copy b-tag flags from Delphes jets to reclustered jets via greedy ΔR matching.
    Unmatched reclustered jets get btag=0.0.
    Returns (btags, unmatched_reclustered_indices).
    """
    used = [False] * len(delphes)
    btags: List[float] = []
    unmatched: List[int] = []
    for idx, jet in enumerate(reclustered):
        best_idx = None
        best_dr = dr_match
        for j, dj in enumerate(delphes):
            if used[j]:
                continue
            dr = delta_r(jet.eta, jet.phi, dj["eta"], dj["phi"])
            if dr < best_dr:
                best_dr = dr
                best_idx = j
        if best_idx is None:
            btags.append(0.0)
            unmatched.append(idx)
        else:
            used[best_idx] = True
            btags.append(float(delphes[best_idx]["btag"]))
    return btags, unmatched
