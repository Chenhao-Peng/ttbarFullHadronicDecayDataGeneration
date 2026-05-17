"""
Jet shape helpers for Delphes jets using Particle branch constituents.

Functions:
- compute_ptd: sqrt(sum pt^2) / sum pt
- major_minor_axes: pt-weighted covariance eigenvalues -> s1 (major), s2 (minor)
- compute_frac_pt: pt fractions for charged hadron / photon / neutral hadron / electron / muon

Inputs:
- cons_idx: indices from Jet.Constituents pointing into Particle arrays
- part_*: Particle.* arrays (PT, Eta, Phi, PID, Charge, ...)
- eta_jet / phi_jet: jet axis
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def wrap_dphi(dphi: np.ndarray) -> np.ndarray:
    """Wrap delta phi to [-pi, pi]."""
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def compute_ptd(cons_idx: np.ndarray, part_pt: np.ndarray) -> float:
    """Compute pTD = sqrt(sum pt^2) / sum pt."""
    if cons_idx.size == 0:
        return 0.0
    valid = (cons_idx >= 0) & (cons_idx < len(part_pt))
    cons_idx = cons_idx[valid]
    if cons_idx.size == 0:
        return 0.0
    pt_i = part_pt[cons_idx]
    sum_pt = pt_i.sum()
    if sum_pt <= 0:
        return 0.0
    return float(math.sqrt(np.sum(pt_i * pt_i)) / sum_pt)


def major_minor_axes(
    cons_idx: np.ndarray,
    part_eta: np.ndarray,
    part_phi: np.ndarray,
    part_pt: np.ndarray,
    eta_jet: float,
    phi_jet: float,
) -> Tuple[float, float]:
    """Compute pt-weighted covariance eigenvalues -> axis lengths s1 (major), s2 (minor)."""
    if cons_idx.size == 0:
        return 0.0, 0.0
    valid = (cons_idx >= 0) & (cons_idx < len(part_pt))
    cons_idx = cons_idx[valid]
    if cons_idx.size == 0:
        return 0.0, 0.0
    eta_i = part_eta[cons_idx]
    phi_i = part_phi[cons_idx]
    pt_i = part_pt[cons_idx]
    sum_pt = pt_i.sum()
    if sum_pt <= 0 or cons_idx.size < 2:
        return 0.0, 0.0
    deta = eta_i - eta_jet
    dphi = wrap_dphi(phi_i - phi_jet)
    c11 = np.sum(pt_i * deta * deta) / sum_pt
    c22 = np.sum(pt_i * dphi * dphi) / sum_pt
    c12 = np.sum(pt_i * deta * dphi) / sum_pt
    cov = np.array([[c11, c12], [c12, c22]], dtype=np.float64)
    evals = np.linalg.eigvalsh(cov)
    evals = np.clip(evals, 0.0, None)
    s2 = math.sqrt(evals[0])
    s1 = math.sqrt(evals[1])
    return float(s1), float(s2)


def compute_frac_pt(
    cons_idx: np.ndarray,
    part_pt: np.ndarray,
    part_pid: np.ndarray,
    part_charge: np.ndarray | None = None,
) -> Tuple[float, float, float, float, float]:
    """
    Compute pt fractions for (charged had, photon, neutral had, electron, muon).
    Neutrinos are skipped. Unknowns go to neutral hadrons.
    """
    if cons_idx.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    valid = (cons_idx >= 0) & (cons_idx < len(part_pt))
    cons_idx = cons_idx[valid]
    if cons_idx.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    pt_i = part_pt[cons_idx]
    pid_i = part_pid[cons_idx]
    q_i = part_charge[cons_idx] if part_charge is not None else None
    sum_pt = pt_i.sum()
    if sum_pt <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    apid = np.abs(pid_i)

    # masks for leptons/photons/neutrinos
    mask_ph = pid_i == 22
    mask_e = apid == 11
    mask_mu = apid == 13
    mask_nu = np.isin(apid, [12, 14, 16])

    if q_i is not None:
        # classify remaining hadrons by charge sign
        mask_known = mask_ph | mask_e | mask_mu | mask_nu
        mask_had = ~mask_known
        mask_ch_had = mask_had & (q_i != 0)
        mask_neu_had = mask_had & (q_i == 0)
    else:
        # fallback to PDG lists
        charged_list = {211, 321, 2212, 3222, 3112, 3312, 3334, 411, 421, 431, 4122, 521, 531}
        neutral_list = {130, 2112, 310, 3122, 3212, 3322}
        mask_known = mask_ph | mask_e | mask_mu | mask_nu
        mask_ch_had = np.array([apid_i in charged_list for apid_i in apid]) & ~mask_known
        mask_neu_had = np.array([apid_i in neutral_list for apid_i in apid]) & ~mask_known
        # anything else (strongly interacting but not listed) -> neutral bucket
        mask_neu_had = mask_neu_had | (~mask_known & ~mask_ch_had)

    frac_ch = float(pt_i[mask_ch_had].sum() / sum_pt)
    frac_ph = float(pt_i[mask_ph].sum() / sum_pt)
    frac_neu = float(pt_i[mask_neu_had].sum() / sum_pt)
    frac_e = float(pt_i[mask_e].sum() / sum_pt)
    frac_mu = float(pt_i[mask_mu].sum() / sum_pt)

    return frac_ch, frac_ph, frac_neu, frac_e, frac_mu


def compute_ptd_from_constituents(constituents) -> float:
    """pTD for a list of pyjet PseudoJet constituents."""
    const_list = list(constituents)
    if not const_list:
        return 0.0
    pt = np.array([c.pt for c in const_list], dtype=np.float64)
    sum_pt = pt.sum()
    if sum_pt <= 0:
        return 0.0
    return float(np.sqrt(np.sum(pt * pt)) / sum_pt)


def major_minor_axes_from_constituents(constituents, eta_jet: float, phi_jet: float) -> Tuple[float, float]:
    """pt-weighted covariance eigenvalues -> s1/s2 for pyjet PseudoJet constituents."""
    const_list = list(constituents)
    if len(const_list) < 2:
        return 0.0, 0.0
    eta_i = np.array([c.eta for c in const_list], dtype=np.float64)
    phi_i = np.array([c.phi for c in const_list], dtype=np.float64)
    pt_i = np.array([c.pt for c in const_list], dtype=np.float64)
    sum_pt = pt_i.sum()
    if sum_pt <= 0:
        return 0.0, 0.0
    deta = eta_i - eta_jet
    dphi = wrap_dphi(phi_i - phi_jet)
    c11 = np.sum(pt_i * deta * deta) / sum_pt
    c22 = np.sum(pt_i * dphi * dphi) / sum_pt
    c12 = np.sum(pt_i * deta * dphi) / sum_pt
    cov = np.array([[c11, c12], [c12, c22]], dtype=np.float64)
    evals = np.linalg.eigvalsh(cov)
    evals = np.clip(evals, 0.0, None)
    s2 = float(math.sqrt(evals[0]))
    s1 = float(math.sqrt(evals[1]))
    return s1, s2


def compute_frac_pt_from_constituents(constituents) -> Tuple[float, float, float, float, float]:
    """
    pt fractions for (charged had, photon, neutral had, electron, muon) from pyjet PseudoJet list.
    Assumes each constituent has attributes pid and charge.
    """
    const_list = list(constituents)
    if not const_list:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    pt = np.array([c.pt for c in const_list], dtype=np.float64)
    pid = np.array([c.pid for c in const_list], dtype=np.int64)
    charge = np.array([getattr(c, "charge", 0) for c in const_list], dtype=np.int64)
    sum_pt = pt.sum()
    if sum_pt <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    apid = np.abs(pid)
    mask_ph = pid == 22
    mask_e = apid == 11
    mask_mu = apid == 13
    mask_known = mask_ph | mask_e | mask_mu
    mask_ch_had = (~mask_known) & (charge != 0)
    mask_neu_had = (~mask_known) & (charge == 0)

    frac_ch = float(pt[mask_ch_had].sum() / sum_pt)
    frac_ph = float(pt[mask_ph].sum() / sum_pt)
    frac_neu = float(pt[mask_neu_had].sum() / sum_pt)
    frac_e = float(pt[mask_e].sum() / sum_pt)
    frac_mu = float(pt[mask_mu].sum() / sum_pt)
    return frac_ch, frac_ph, frac_neu, frac_e, frac_mu


__all__ = [
    "compute_ptd",
    "major_minor_axes",
    "compute_frac_pt",
    "compute_ptd_from_constituents",
    "major_minor_axes_from_constituents",
    "compute_frac_pt_from_constituents",
    "wrap_dphi",
]
