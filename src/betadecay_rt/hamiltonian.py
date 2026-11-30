"""Kohn-Sham / Hartree-Fock Fock matrix and energy for a complex Hermitian density matrix.

For P = R + iA (R real symmetric, A real antisymmetric) the density rho(r) depends on R only,
so Hartree and XC terms use R. Exact exchange picks up the A part:

    E_x(RKS, total P) = -(k/4) (Tr[K[R] R] - Tr[K[A] A]),     Tr[K P] = sum_ij K_ij P_ji
    F = h + J[R] + Vxc[R] - (k/2) K[R] - i (k/2) K[A]          (restricted)
    F_s = h + J[R_a+R_b] + Vxc_s - k K[R_s] - i k K[A_s]        (unrestricted)

with k = hybrid fraction (and the analogous long-range term for range-separated hybrids).
F satisfies dE = Re Tr[F dP], so i dP'/dt = [F', P'] conserves E.
"""
from __future__ import annotations

import numpy as np
from pyscf import dft, scf


def make_mf(mol, xc: str = "HF", restricted: bool = True, df: bool = False, auxbasis=None,
            grid_level: int = 3, max_memory: int = 8000):
    if xc.upper() == "HF":
        mf = scf.RHF(mol) if restricted else scf.UHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc) if restricted else dft.UKS(mol, xc=xc)
        mf.grids.level = grid_level
    if df:
        # cc-pVXZ-JKFIT sets have no He functions; def2-universal-jkfit covers H-Rn
        mf = mf.density_fit(auxbasis=auxbasis or "def2-universal-jkfit")
    mf.verbose = 0
    mf.max_memory = max_memory
    mf.conv_tol = 1e-10          # the initial (parent) state should be well converged
    return mf


def exchange_coeffs(mf):
    """(omega, alpha, hyb): K scale = hyb (full range) + (alpha - hyb) (long range, omega)."""
    if not hasattr(mf, "xc"):
        return 0.0, 1.0, 1.0
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    return omega, alpha, hyb


def lowdin(S):
    e, V = np.linalg.eigh(S)
    if e.min() < 1e-9:
        raise ValueError(f"near-singular overlap (min eigenvalue {e.min():.2e})")
    X = (V / np.sqrt(e)) @ V.T
    Xinv = (V * np.sqrt(e)) @ V.T
    return X, Xinv, e, V


class Hamiltonian:
    """Electronic Hamiltonian at one nuclear geometry (rebuild with :meth:`set_geometry`)."""

    def __init__(self, mol, xc="HF", restricted=True, df=False, auxbasis=None, grid_level=3,
                 max_memory=8000):
        self.xc = xc
        self.restricted = restricted
        self.mf = make_mf(mol, xc, restricted, df, auxbasis, grid_level, max_memory)
        self.is_dft = hasattr(self.mf, "xc")
        self.omega, self.alpha, self.hyb = exchange_coeffs(self.mf)
        self.set_geometry(mol)

    # -- geometry ---------------------------------------------------------------------------
    def set_geometry(self, mol):
        self.mol = mol
        self.mf.reset(mol)
        self.h1 = self.mf.get_hcore()
        self.S = self.mf.get_ovlp()
        self.X, self.Xinv, self.s_eig, self.s_vec = lowdin(self.S)
        if self.is_dft:
            self.mf.grids.build(with_non0tab=True)
        if hasattr(self.mf, "with_df"):
            self.mf.with_df.build()
        self._grad = None
        return self

    # -- Fock / energy ----------------------------------------------------------------------
    def _k_imag(self, A):
        """Effective exchange matrix built from the antisymmetric (imaginary) density part."""
        mol, mf = self.mol, self.mf
        k_full = self.hyb
        k_lr = (self.alpha - self.hyb) if self.omega != 0 else 0.0
        if k_full == 0 and k_lr == 0:
            return None
        K = 0.0
        if k_full != 0:
            K = k_full * mf.get_k(mol, A, hermi=0)
        if k_lr != 0:
            K = K + k_lr * mf.get_k(mol, A, hermi=0, omega=self.omega)
        return K

    def fock_energy(self, P):
        """Return (F_ao complex, E_total) for complex Hermitian P (nao,nao) or (2,nao,nao)."""
        R = np.ascontiguousarray(P.real)
        A = np.ascontiguousarray(P.imag)
        veff = self.mf.get_veff(self.mol, R)
        E = self.mf.energy_tot(dm=R, h1e=self.h1, vhf=veff)
        F = (self.h1 + veff).astype(np.complex128) if self.restricted else \
            (self.h1[None] + veff).astype(np.complex128)
        if np.abs(A).max() > 0:
            KA = self._k_imag(A)
            if KA is not None:
                if self.restricted:
                    F -= 0.5j * KA
                    E += 0.25 * np.einsum("ij,ji->", KA, A).real
                else:
                    F -= 1j * KA
                    E += 0.5 * np.einsum("sij,sji->", KA, A).real
        return F, float(E)

    def to_orth(self, F):
        X = self.X
        if F.ndim == 2:
            return X.T @ F @ X
        return np.einsum("pi,spq,qj->sij", X, F, X)
