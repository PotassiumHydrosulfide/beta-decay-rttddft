"""Observables for propagated states."""
from __future__ import annotations

import numpy as np


def _Ptot(P):
    return P if P.ndim == 2 else P[0] + P[1]


def mulliken_charges(mol, P, S):
    PS = (_Ptot(P) @ S).real
    pop = np.zeros(mol.natm)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        pop[ia] = np.trace(PS[p0:p1, p0:p1])
    return mol.atom_charges() - pop


def lowdin_charges(mol, P, S, Xinv=None):
    if Xinv is None:
        e, V = np.linalg.eigh(S)
        Xinv = (V * np.sqrt(e)) @ V.T
    Po = (Xinv @ _Ptot(P) @ Xinv).real
    pop = np.zeros(mol.natm)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        pop[ia] = np.trace(Po[p0:p1, p0:p1])
    return mol.atom_charges() - pop


def dipole(mol, P):
    """Electronic + nuclear dipole (a.u.) about the origin."""
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    el = -np.einsum("xij,ji->x", r, _Ptot(P)).real
    nuc = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    return el + nuc


def determinant_overlap(C1_ao, C2_ao, S):
    """<Phi_1|Phi_2> for single-spin Slater determinants given occupied AO coefficients."""
    return np.linalg.det(C1_ao.conj().T @ S @ C2_ao)


def survival_probability(Cref_ao, C_ao, S, restricted=True):
    """|<Phi_ref|Phi>|^2 for closed-shell (restricted: same orbitals for both spins) or per-spin lists."""
    if restricted:
        d = determinant_overlap(Cref_ao, C_ao, S)
        return float(abs(d) ** 4)
    p = 1.0
    for a, b in zip(Cref_ao, C_ao):
        p *= abs(determinant_overlap(a, b, S)) ** 2
    return float(p)
