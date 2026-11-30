"""Nuclear forces for the Löwdin-carried Ehrenfest scheme.

E(C', R) = E_KS[P(R); R] with P = X(R) C' n C'^dagger X(R)^T, X = S^{-1/2}. At fixed C':

    dE/dR = dE/dR|_P  +  Re Tr[F dP/dR|_C']
    dE/dR|_P  : Hellmann-Feynman + basis-derivative terms of h, J, K, Vxc (no overlap/W term)
    Re Tr[F dP/dR|_C'] = 2 Re Tr[F dX X^{-1} P] = -2 Re Tr[F X dY P],  Y = S^{1/2}

The imaginary (antisymmetric) density part enters only through exact exchange.
"""
from __future__ import annotations

import numpy as np
from pyscf import lib


def _grad_obj(ham, grid_response=False):
    if ham._grad is None or getattr(ham._grad, "_gr", None) != grid_response:
        g = ham.mf.nuc_grad_method()
        g.verbose = 0
        if ham.is_dft:
            g.grid_response = grid_response
        g._gr = grid_response
        ham._grad = g
    return ham._grad


def _aux_of(v, natm):
    a = getattr(v, "aux", None)
    if a is None:
        return 0.0
    return np.asarray(a).reshape(-1, natm, 3).sum(axis=0)


def _imag_exchange_deriv(ham, g, A):
    """Derivative exchange matrices for the antisymmetric density part.

    Returns (vk, aux): vk (3,nao,nao) [restricted] or (2,3,nao,nao) [unrestricted], already scaled
    by the exchange coefficients; aux = DF auxiliary-basis response (natm,3) or 0.
    """
    k_full = ham.hyb
    k_lr = (ham.alpha - ham.hyb) if ham.omega != 0 else 0.0
    if (k_full == 0 and k_lr == 0) or np.abs(A).max() == 0:
        return None, 0.0
    natm = ham.mol.natm

    def one(dm):
        vk, aux = 0.0, 0.0
        if k_full != 0:
            v = g.get_k(ham.mol, dm, hermi=0)
            vk = vk + k_full * np.asarray(v); aux = aux + k_full * _aux_of(v, natm)
        if k_lr != 0:
            v = g.get_k(ham.mol, dm, hermi=0, omega=ham.omega)
            vk = vk + k_lr * np.asarray(v); aux = aux + k_lr * _aux_of(v, natm)
        return vk, aux

    if A.ndim == 2:
        return one(A)
    out = [one(A[s]) for s in range(2)]
    return np.array([o[0] for o in out]), [o[1] for o in out]


def lowdin_term(ham, P, F):
    """-2 Re Tr[F X dY P] for every atom/direction -> (natm, 3)."""
    mol = ham.mol
    e, V = ham.s_eig, ham.s_vec
    se = np.sqrt(e)
    Et = 1.0 / (se[:, None] + se[None, :])
    if P.ndim == 2:
        PFX = P @ F @ ham.X
    else:
        PFX = sum(P[s] @ F[s] @ ham.X for s in range(2))
    G = V.T @ PFX @ V
    Q = V @ (G * Et) @ V.T                      # complex (nao, nao)
    s1 = -mol.intor("int1e_ipovlp", comp=3)     # s1[x, mu, nu] = d<mu|nu>/dR_x for mu on the atom
    out = np.zeros((mol.natm, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        t1 = np.einsum("ij,xji->x", Q[:, p0:p1], s1[:, p0:p1, :])
        t2 = np.einsum("ij,xij->x", Q[p0:p1, :], s1[:, p0:p1, :])
        out[ia] = -2.0 * (t1 + t2).real
    return out


def energy_gradient(ham, P, F, grid_response=False):
    """dE/dR (natm, 3) at fixed orthonormal coefficients C'."""
    mol = ham.mol
    g = _grad_obj(ham, grid_response)
    R = np.ascontiguousarray(P.real)
    A = np.ascontiguousarray(P.imag)
    hcore_deriv = g.hcore_generator(mol)
    vhf = g.get_veff(mol, R)
    vkA, auxA = _imag_exchange_deriv(ham, g, A)
    de = np.zeros((mol.natm, 3))
    Rtot = R if R.ndim == 2 else R[0] + R[1]
    envs = {"vhf": vhf, "mol": mol, "dm0": R, "mf_grad": g, "log": lib.logger.new_logger(g, 0)}
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[ia] += np.einsum("xij,ij->x", hcore_deriv(ia), Rtot)
        if R.ndim == 2:
            de[ia] += 2.0 * np.einsum("xij,ij->x", vhf[:, p0:p1], R[p0:p1])
            if vkA is not None:
                de[ia] += 2.0 * np.einsum("xij,ij->x", -0.5 * vkA[:, p0:p1], A[p0:p1])
        else:
            de[ia] += 2.0 * np.einsum("sxij,sij->x", vhf[:, :, p0:p1], R[:, p0:p1])
            if vkA is not None:
                de[ia] += 2.0 * np.einsum("sxij,sij->x", -vkA[:, :, p0:p1], A[:, p0:p1])
        # grid response (DFT, if enabled) and DF auxiliary-basis response for the real part
        de[ia] += g.extra_force(ia, envs)
    # DF auxiliary-basis response of the imaginary exchange term.
    # PySCF 2.15.1 (df.grad.rhf.get_jk, hermi=0) returns vk.aux with the opposite sign for an
    # antisymmetric density matrix (verified against finite differences, scripts/phase0/diag_df_aux_sign.py; the 3-centre
    # part is correct). Hence +0.5 / +1 here instead of the -0.5 / -1 used for the real part.
    if vkA is not None:
        if R.ndim == 2:
            de += 0.5 * auxA
        else:
            de += auxA[0] + auxA[1]
    de += g.grad_nuc(mol)
    de += lowdin_term(ham, P, F)
    return de
