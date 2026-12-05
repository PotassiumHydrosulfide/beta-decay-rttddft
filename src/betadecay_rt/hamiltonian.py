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

import ctypes
import os

import numpy as np
from pyscf import dft, lib, scf
from pyscf.ao2mo import _ao2mo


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
                 max_memory=8000, k_mode=None):
        self.xc = xc
        # "density": PySCF get_veff on Re P plus a separate K[Im P] (full-density DF path, cost ~naux nao^3)
        # "orbital": K[P] from the complex occupied orbitals in one DF pass (cost ~naux nao^2 nocc); used
        #            when the caller passes orbitals, DF is on and the functional has exact exchange
        # default "orbital" (validated 2026-12-05: |dF| < 1e-12, identical trajectories); BDRT_K_MODE overrides
        self.k_mode = k_mode or os.environ.get("BDRT_K_MODE", "orbital")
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

    def _k_orb(self, orbs):
        """Exchange matrices K[P_s] (complex, scaled by the exchange coefficients) for
        P_s = C_s diag(n_s) C_s^dagger, from the complex AO orbitals in one pass over the DF tensor.

        K_mn = sum_L (B_L C)_mi (B_L C)*_ni  ->  with b = (L i | n) for Re C and Im C:
        Re K = br^T br + bi^T bi,  Im K = bi^T br - (bi^T br)^T.
        """
        mol = self.mol
        nao = mol.nao_nr()
        cols = []
        for C, n in orbs:
            keep = np.abs(n) > 0
            c = C[:, keep] * np.sqrt(np.abs(n[keep]))[None, :]
            sgn = np.sign(n[keep])
            if np.any(sgn < 0):
                raise ValueError("negative occupation in orbital exchange")
            cols.append((np.asfortranarray(c.real), np.asfortranarray(c.imag)))
        fdrv = _ao2mo.libao2mo.AO2MOnr_e2_drv
        ftrans = _ao2mo.libao2mo.AO2MOtranse2_nr_s2
        fmmm = _ao2mo.libao2mo.AO2MOmmm_bra_nr_s2
        null = lib.c_null_ptr()

        def one_df(dfobj, scale, out):
            max_memory = self.mf.max_memory - lib.current_memory()[0]
            nocc_max = max(cr.shape[1] for cr, _ in cols)
            blksize = max(4, int(min(dfobj.blockdim, max_memory * .3e6 / 16 / (nao * nocc_max + 1))))
            br = np.empty((blksize * nocc_max, nao))
            bi = np.empty((blksize * nocc_max, nao))
            for eri1 in dfobj.loop(blksize):
                naux = eri1.shape[0]
                for s, (cr, ci) in enumerate(cols):
                    nocc = cr.shape[1]
                    if nocc == 0:
                        continue
                    for orb, buf in ((cr, br), (ci, bi)):
                        fdrv(ftrans, fmmm, buf.ctypes.data_as(ctypes.c_void_p),
                             eri1.ctypes.data_as(ctypes.c_void_p), orb.ctypes.data_as(ctypes.c_void_p),
                             ctypes.c_int(naux), ctypes.c_int(nao), (ctypes.c_int * 4)(0, nocc, 0, nao),
                             null, ctypes.c_int(0))
                    b_r = br[:naux * nocc]; b_i = bi[:naux * nocc]
                    kr = lib.dot(b_r.T, b_r)
                    kr = lib.dot(b_i.T, b_i, 1.0, kr, 1.0)
                    m = lib.dot(b_i.T, b_r)
                    out[s] += scale * (kr + 1j * (m - m.T))

        out = [np.zeros((nao, nao), dtype=np.complex128) for _ in cols]
        k_full = self.hyb
        k_lr = (self.alpha - self.hyb) if self.omega != 0 else 0.0
        dfobj = self.mf.with_df
        if k_full != 0:
            one_df(dfobj, k_full, out)
        if k_lr != 0:
            with dfobj.range_coulomb(self.omega) as rsh_df:
                one_df(rsh_df, k_lr, out)
        return out

    def _fock_energy_orbital(self, P, orbs):
        mol, mf = self.mol, self.mf
        R = np.ascontiguousarray(P.real)
        Rtot = R if self.restricted else R[0] + R[1]
        vj = mf.get_j(mol, Rtot)
        exc, vxc = 0.0, 0.0
        if self.is_dft:
            if mf.do_nlc():
                raise NotImplementedError("NLC functionals are not supported in k_mode='orbital'")
            ni = mf._numint
            if self.restricted:
                _, exc, vxc = ni.nr_rks(mol, mf.grids, mf.xc, R, max_memory=mf.max_memory)
            else:
                _, exc, vxc = ni.nr_uks(mol, mf.grids, mf.xc, R, max_memory=mf.max_memory)
        K = self._k_orb(orbs)
        E = mf.energy_nuc() + np.einsum("ij,ji->", self.h1, Rtot) + 0.5 * np.einsum("ij,ji->", vj, Rtot) + exc
        if self.restricted:
            F = (self.h1 + vj + vxc).astype(np.complex128) - 0.5 * K[0]
            E += -0.25 * np.einsum("ij,ji->", K[0], P).real
        else:
            F = (self.h1[None] + vj[None] + vxc).astype(np.complex128) - np.array(K)
            E += -0.5 * sum(np.einsum("ij,ji->", K[s], P[s]).real for s in range(2))
        return F, float(E.real if np.iscomplexobj(E) else E)

    def fock_energy(self, P, orbs=None):
        """Return (F_ao complex, E_total) for complex Hermitian P (nao,nao) or (2,nao,nao).

        orbs: optional list (one per spin block) of (C_ao complex (nao,nocc), occupations) with
        P_s = C diag(n) C^dagger; used for the exchange build when k_mode == "orbital".
        """
        if (orbs is not None and self.k_mode == "orbital" and hasattr(self.mf, "with_df")
                and (self.hyb != 0 or (self.omega != 0 and self.alpha != 0))):
            return self._fock_energy_orbital(P, orbs)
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
        # two GEMMs per spin block (a three-operand np.einsum here runs as an unoptimised O(n^4) loop)
        return np.array([X.T @ f @ X for f in F])
