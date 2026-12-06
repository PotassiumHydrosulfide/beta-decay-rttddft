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


def free_atom_dms(mol):
    """Spherically averaged neutral free-atom density matrices (PySCF atomic HF, the same blocks as
    ``init_guess_by_atom``), returned as a list of (p0, p1, D_A) per atom in the molecule's own basis
    on that centre (for the decaying centre: the union basis and the daughter element, i.e. He)."""
    from pyscf import scf
    dm = scf.hf.init_guess_by_atom(mol)
    return [(p0, p1, np.array(dm[p0:p1, p0:p1])) for _, _, p0, p1 in mol.aoslice_by_atom()]


def hirshfeld(mol, grids, P, atom_dms=None, max_memory=2000):
    """Hirshfeld charges and spin populations on the given (Becke) grid.

    Promolecule = neutral, spherically averaged free atoms (``free_atom_dms``) centred on the current
    nuclei; w_A(r) = rho_A^0(r) / sum_B rho_B^0(r).  ``P``: AO density matrix (nao, nao) or per spin
    (2, nao, nao), complex allowed (the real part carries the density).  Returns (q, s, n_grid) with
    q_A = Z_A - int w_A rho, s_A = int w_A (rho_a - rho_b) (zeros for a closed-shell P) and n_grid the
    integrated electron count (quadrature check)."""
    from pyscf.dft import numint
    if atom_dms is None:
        atom_dms = free_atom_dms(mol)
    Ps = [np.asarray(P).real] if np.ndim(P) == 2 else [np.asarray(p).real for p in P]
    Ps = [0.5 * (p + p.T) for p in Ps]
    nat = mol.natm
    pop = np.zeros((len(Ps), nat))
    ni = numint.NumInt()
    nao = mol.nao_nr()
    if grids.coords is None:
        grids.build(with_non0tab=True)
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, 0, max_memory):
        rho0 = np.empty((nat, weight.size))
        for ia, (p0, p1, D) in enumerate(atom_dms):
            a = ao[:, p0:p1]
            rho0[ia] = np.einsum("gi,gi->g", a @ D, a)
        tot = rho0.sum(axis=0)
        w = np.where(tot > 1e-30, rho0 / np.where(tot > 1e-30, tot, 1.0), 0.0)
        for s, p in enumerate(Ps):
            rho = numint.eval_rho(mol, ao, p, mask, "LDA", hermi=1)
            pop[s] += w @ (rho * weight)
    ne = pop.sum(axis=0)
    q = mol.atom_charges() - ne
    spin = pop[0] - pop[1] if len(Ps) == 2 else np.zeros(nat)
    return q, spin, float(ne.sum())
