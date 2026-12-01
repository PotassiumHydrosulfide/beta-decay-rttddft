# Copied verbatim from the predecessor project ~/projects/beta-decay/src/betadecay/electronic.py
# Original sha256: 7e89c6a31a1547f67906af699734337d4cac1fb9b26725aee3ad28598dc3de94 (see data/legacy_manifest.csv). Do not edit; wrap or rewrite elsewhere.
from itertools import combinations_with_replacement

import numpy as np
from pyscf import gto
from scipy.optimize import linear_sum_assignment


def singlet_hamiltonian(h, g):
    num_orb=h.shape[0]
    pairs = list(combinations_with_replacement(range(num_orb), 2))
    H = np.empty((len(pairs), len(pairs)), dtype=np.result_type(h, g))

    def B(p, q, r, s):
        return(
            h[p, r] * (q == s) 
            + h[q, s] * (p == r) 
            + g[p, r, q, s]
        )
    for i, (p, q) in enumerate(pairs):
        for j, (r, s) in enumerate(pairs):
            norm = np.sqrt((1 + (p == q)) * (1 + (r == s)))
            H[i, j] = (B(p, q, r, s) + B(p, q, s, r)) / norm

    return pairs, H


def singlet_basis_overlap(left, right):
    S_lr = gto.intor_cross("int1e_ovlp", left["mol"], right["mol"])
    O = left["X"].conj().T @ S_lr @ right["X"]

    pairs = left["pairs"]
    G = np.empty((len(pairs), len(pairs)), dtype=O.dtype)
    for i, (p, q) in enumerate(pairs):
        for j, (r, s) in enumerate(pairs):
            norm = np.sqrt((1 + (p == q)) * (1 + (r == s)))
            G[i, j] = (O[p, r]*O[q, s] + O[p, s]*O[q, r]) / norm
    return G


def solve_geom(mol, mol_d):
    if mol.nelec != (1, 1) or mol_d.nelec != (1, 1):
        raise ValueError("Both molecules must have one alpha and one beta electron.")
    S=mol.intor("int1e_ovlp")
    h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri = mol.intor("int2e", aosym="s1")
    E_nn = mol.energy_nuc()

    s, U = np.linalg.eigh(S)
    X = U @ np.diag(1 / np.sqrt(s)) @ U.T

    h_orth = X.conj().T @ h @ X
    eri_orth = np.einsum(
        "ap,bq,cr,ds,abcd->pqrs",
        X.conj(),
        X,
        X.conj(),
        X,
        eri,
        optimize=True,
    )

    pairs, H_ci = singlet_hamiltonian(h_orth,eri_orth)
    E_elec, C = np.linalg.eigh(H_ci)

    S_pd = gto.intor_cross("int1e_ovlp", mol, mol_d)
    np.testing.assert_allclose(X.conj().T @ S_pd @ X, np.eye(X.shape[1]), atol=1e-12, rtol=0)


    h_d = mol_d.intor("int1e_kin") + mol_d.intor("int1e_nuc")
    h_d_orth=X.conj().T @ h_d @ X

    pairs_d, H_d = singlet_hamiltonian(h_d_orth, eri_orth)

    E_elec_d, C_d = np.linalg.eigh(H_d)

    a = C_d.conj().T @ C[:, 0]
    P = np.abs(a)**2
    np.testing.assert_allclose(P.sum(), 1.0, atol= 1e-12, rtol= 0)

    U_parent = E_elec[0] + E_nn
    U_daughter = E_elec_d + mol_d.energy_nuc()

    state = {"mol": mol, "X": X, "pairs": pairs, "cp": C[:, 0], "Cd": C_d}

    return U_parent, U_daughter, a, state

def track_states(states, U_d_raw):
    if len(states) == 0:
        raise ValueError("At least one geometry is required.")
    
    cp_prev = states[0]["cp"]
    Cd_prev = states[0]["Cd"]
    U_d_raw = np.asarray(U_d_raw)

    if U_d_raw.shape != (len(states), Cd_prev.shape[1]):
        raise ValueError("U_d_raw must have shape (n_geometries, n_daughter_states).")

    U_d_tracked = [U_d_raw[0]]
    a_tracked = [Cd_prev.conj().T @ cp_prev]

    for i in range(1, len(states)):
        cur = states[i]
        G = singlet_basis_overlap(states[i - 1], cur)

        cp_prev, Cd_prev, Ud, a = align_next(
            G, cp_prev, Cd_prev, cur["cp"], cur["Cd"], U_d_raw[i]
        )
        U_d_tracked.append(Ud)
        a_tracked.append(a)

    return np.stack(U_d_tracked), np.stack(a_tracked)


def track_amplitude(states, amplitude): # Obsolete
    cp_prev = states[0]["cp"]
    Cd_prev = states[0]["Cd"]
    a_tracked = np.empty_like(amplitude)
    a_tracked[0] = amplitude[0]  # 첫 점 부호 기준

    for i in range(1, len(states)):
        cur = states[i]
        G = singlet_basis_overlap(states[i - 1], cur)
        m_p = np.vdot(cp_prev, G @ cur["cp"])
        M_d = Cd_prev.conj().T @ G @ cur["Cd"]
        np.testing.assert_array_equal(
            np.argmax(np.abs(M_d), axis=1), np.arange(M_d.shape[0])
        )
        cp = cur["cp"] * (-1 if m_p < 0 else 1)
        signs = np.where(np.diag(M_d) < 0, -1, 1)
        Cd = cur["Cd"] * signs[None, :]

        # 이웃한 상태의 overlap이 양수인지 확인
        assert np.vdot(cp_prev, G @ cp) > 0
        assert np.all(np.diag(Cd_prev.conj().T @ G @ Cd) > 0)

        a_tracked[i] = Cd.conj().T @ cp
        cp_prev, Cd_prev = cp, Cd

    return a_tracked

def align_next(G, cp_prev, Cd_prev, cp, Cd, Ud):
    M = Cd_prev.conj().T @ G @ Cd
    row, perm = linear_sum_assignment(np.abs(M), maximize=True)

    # 지금의 실수 CI 벡터에서 parent와 daughter의 부호를 각각 맞춤
    sp = 1.0 if np.vdot(cp_prev, G @ cp).real >= 0 else -1.0
    sd = np.where(M[row, perm].real >= 0, 1.0, -1.0)

    cp = cp * sp
    Cd = Cd[:, perm] * sd[None, :]
    return cp, Cd, Ud[perm], Cd.conj().T @ cp

if __name__ == "__main__":
    pass