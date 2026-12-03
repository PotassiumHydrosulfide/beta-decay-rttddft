"""Channel-resolved initialisation after the sudden beta decay (Phase 1 follow-up, Phase 2 design).

Phase 1 showed that the branching of the fragments is fixed at the decay instant (sudden
projection) and that Ehrenfest dynamics from the sudden (mixed) state loses it.  Here the decayed
parent Kohn-Sham determinant is expanded in daughter determinants and every trajectory starts in
ONE daughter configuration.

Expansion
---------
Closed-shell parent determinant |Phi_p> with occupied orbitals C_p (AO, parent basis); daughter
orbitals C_d (AO, daughter basis, all MOs).  With the cross overlap S_dp and
O = C_d^T S_dp C_p,occ  (nmo_d x nocc), the amplitude of the daughter spin-orbital determinant with
alpha string I and beta string J is  det(O[I]) det(O[J])  (each string = nocc daughter MOs).
By Cauchy-Binet sum_I det(O[I])^2 = det(O^T O) = 1 when the daughter MOs span the parent space
(shared/union basis), so the channel weights below sum to one over all strings.

A *channel* is an unordered pair {I, J}; its weight is d_I^2 d_J^2 (I == J, closed shell) or
2 d_I^2 d_J^2 (I != J, the singlet and the M_S = 0 triplet component share it; the initial state
is the single broken-symmetry determinant |I_alpha J_beta>).  Strings are enumerated up to
``max_exc`` excitations from the daughter ground string.

Initial state per channel: ``frozen`` = the daughter ground-state orbitals with the channel
occupation (no relaxation), or ``mom`` = UKS/UHF Delta-SCF with maximum-overlap occupation,
started from the frozen determinant (same functional, grid and DF settings as the propagation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from pyscf import gto, scf

from .hamiltonian import make_mf


@dataclass
class Channel:
    I: tuple                 # alpha string (daughter MO indices)
    J: tuple                 # beta string
    weight: float
    label: str = ""
    extra: dict = field(default_factory=dict)


def _strings(nocc, nmo, max_exc):
    occ = tuple(range(nocc))
    out = [occ]
    vir = range(nocc, nmo)
    for n in range(1, max_exc + 1):
        for h in combinations(occ, n):
            for p in combinations(vir, n):
                s = sorted(set(occ) - set(h) | set(p))
                out.append(tuple(s))
    return out


def _label(s, nocc):
    """'0' for the ground string, else 'h>p' lists (0-based, HOMO = nocc-1)."""
    occ = set(range(nocc))
    h, p = sorted(occ - set(s)), sorted(set(s) - occ)
    return "0" if not h else ",".join(map(str, h)) + ">" + ",".join(map(str, p))


def string_amplitudes(C_d, C_p_occ, S_dp, max_exc=2):
    """[(string, det O[string])] for daughter alpha strings up to ``max_exc`` excitations."""
    O = C_d.T @ S_dp @ C_p_occ
    nmo, nocc = O.shape
    return [(s, float(np.linalg.det(O[list(s)]))) for s in _strings(nocc, min(nmo, O.shape[0]), max_exc)], O


def channels(C_d, C_p_occ, S_dp, max_exc=2, wmin=5e-3):
    """Channels with weight >= ``wmin`` (descending) and the total weight of all enumerated ones."""
    amps, O = string_amplitudes(C_d, C_p_occ, S_dp, max_exc)
    nocc = O.shape[1]
    w = [(s, d * d) for s, d in amps]
    out, tot = [], 0.0
    for a in range(len(w)):
        for b in range(a, len(w)):
            wt = w[a][1] * w[b][1] * (1.0 if a == b else 2.0)
            tot += wt
            if wt >= wmin:
                out.append(Channel(w[a][0], w[b][0], wt, f"{_label(w[a][0], nocc)}|{_label(w[b][0], nocc)}"))
    out.sort(key=lambda c: -c.weight)
    return out, tot


def channel_state(mol_d, C_d, ch: Channel, xc, df=False, mode="mom", grid_level=3, max_memory=4000):
    """UKS/UHF (mo_coeff (2,nao,nmo), mo_occ (2,nmo)) for one channel, plus diagnostics."""
    nmo = C_d.shape[1]
    occ = np.zeros((2, nmo))
    occ[0, list(ch.I)] = 1.0
    occ[1, list(ch.J)] = 1.0
    mo = np.array([C_d, C_d])
    info = dict(mode=mode, converged=True, overlap=1.0)
    mf = make_mf(mol_d, xc, restricted=False, df=df, grid_level=grid_level, max_memory=max_memory)
    if mode == "frozen":
        info["E"] = float(mf.energy_tot(mf.make_rdm1(mo, occ)))
        return mo, occ, info
    if mode != "mom":
        raise ValueError(mode)
    is_ground = ch.I == ch.J == tuple(range(len(ch.I)))
    if not is_ground:
        mf = scf.addons.mom_occ(mf, mo, occ)
    mf.max_cycle = 200
    mf.kernel(dm0=mf.make_rdm1(mo, occ))
    mo2, occ2 = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    S = mol_d.intor("int1e_ovlp")
    ov = 1.0
    for s in range(2):
        A = mo[s][:, occ[s] > 0].T @ S @ mo2[s][:, occ2[s] > 0]
        ov *= abs(np.linalg.det(A))
    info.update(converged=bool(mf.converged), overlap=float(ov), E=float(mf.e_tot))
    return mo2, occ2, info


def decay_channels(pair, xc, df=False, max_exc=2, wmin=5e-3, grid_level=3, max_memory=4000):
    """Parent SCF (restricted) and daughter ground SCF (restricted) for a DecayPair; channels.

    Returns (channels, total_enumerated_weight, C_d, mf_d).
    """
    mfp = make_mf(pair.parent, xc, True, df, grid_level=grid_level, max_memory=max_memory)
    mfp.kernel()
    mfd = make_mf(pair.daughter, xc, True, df, grid_level=grid_level, max_memory=max_memory)
    mfd.kernel()
    if not (mfp.converged and mfd.converged):
        raise RuntimeError("parent or daughter SCF did not converge")
    S_dp = gto.intor_cross("int1e_ovlp", pair.daughter, pair.parent)
    Cp = mfp.mo_coeff[:, mfp.mo_occ > 0]
    chs, tot = channels(mfd.mo_coeff, Cp, S_dp, max_exc, wmin)
    return chs, tot, mfd.mo_coeff, mfd
