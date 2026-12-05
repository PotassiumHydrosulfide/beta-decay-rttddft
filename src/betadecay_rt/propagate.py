"""Electronic propagation in the Löwdin-orthonormal basis.

State: orthonormal occupied-orbital coefficients C' (one block per spin channel) and occupation
numbers. AO density P = X C' n C'^dagger X^T with X = S^{-1/2}. Under Ehrenfest motion C' is carried
unchanged across a geometry update (Löwdin-carried scheme; forces in :mod:`forces` are the exact
gradient of E(C', R) for this scheme).

Propagator: second-order Magnus (exponential midpoint) with predictor-corrector on F'(t+dt/2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ElectronState:
    C: list            # per spin: (nao, nocc) complex orthonormal-basis coefficients
    occ: list          # per spin: (nocc,) occupations (2.0 restricted, 1.0 unrestricted)
    restricted: bool = True
    t: float = 0.0
    F_prev: object = field(default=None, repr=False)   # F'(t - dt) for extrapolation
    F_now: object = field(default=None, repr=False)    # F'(t)
    E: float = np.nan

    def copy(self):
        return ElectronState([c.copy() for c in self.C], [o.copy() for o in self.occ],
                             self.restricted, self.t, None, None, self.E)


def state_from_mos(ham, mo_coeff, mo_occ):
    """Orthonormal-basis state from AO MO coefficients (e.g. the converged parent SCF)."""
    if ham.restricted:
        occ = mo_occ[mo_occ > 0]
        C = ham.Xinv @ mo_coeff[:, mo_occ > 0]
        return ElectronState([C.astype(np.complex128)], [occ.astype(float)], True)
    Cs, occs = [], []
    for s in range(2):
        m = mo_occ[s] > 0
        Cs.append((ham.Xinv @ mo_coeff[s][:, m]).astype(np.complex128))
        occs.append(mo_occ[s][m].astype(float))
    return ElectronState(Cs, occs, False)


def density_ao(ham, st: ElectronState):
    X = ham.X
    Ps = [X @ (c * o) @ c.conj().T @ X.T for c, o in zip(st.C, st.occ)]
    return Ps[0] if st.restricted else np.array(Ps)


def orbitals_ao(ham, st: ElectronState):
    """Per-spin (AO coefficients X C', occupations), P_s = C diag(n) C^dagger."""
    return [(ham.X @ c, o) for c, o in zip(st.C, st.occ)]


def fock_of(ham, st: ElectronState):
    """(F_ao, E) for the state; passes the orbitals so the Hamiltonian can use the orbital K path."""
    return ham.fock_energy(density_ao(ham, st), orbs=orbitals_ao(ham, st))


def _expm_h(Fp, dt):
    e, V = np.linalg.eigh(Fp)
    return (V * np.exp(-1j * dt * e)) @ V.conj().T


def _blocks(Fp, restricted):
    return [Fp] if restricted else [Fp[0], Fp[1]]


def refresh(ham, st: ElectronState, keep_history: bool = False):
    """Rebuild F'(t) and E at the current geometry (after a geometry change).

    keep_history=True keeps F'(t-dt), F'(t-2dt) for the extrapolation/interpolation of the next
    step (used inside Ehrenfest runs, where the geometry changes by O(v dT) between segments).
    """
    F, E = fock_of(ham, st)
    st.F_now, st.E = ham.to_orth(F), E
    if not keep_history:
        st.F_prev = None
        st.F_prev2 = None
    return F


def magnus2_step(ham, st: ElectronState, dt: float, tol: float = 1e-7, maxiter: int = 10):
    """Advance st by dt at fixed nuclei. Returns (F_ao(t+dt), number of Fock builds)."""
    if st.F_now is None:
        refresh(ham, st)
    Fmid = st.F_now if st.F_prev is None else 1.5 * st.F_now - 0.5 * st.F_prev
    nfock = 0
    for it in range(maxiter):
        U = [_expm_h(f, dt) for f in _blocks(Fmid, st.restricted)]
        Cnew = [u @ c for u, c in zip(U, st.C)]
        trial = ElectronState(Cnew, st.occ, st.restricted)
        F_ao, E = fock_of(ham, trial)
        nfock += 1
        Fp_new = ham.to_orth(F_ao)
        Fmid_new = 0.5 * (st.F_now + Fp_new)
        err = np.abs(Fmid_new - Fmid).max()
        Fmid = Fmid_new
        if err < tol:
            break
    st.C = Cnew
    st.F_prev, st.F_now, st.E = st.F_now, Fp_new, E
    st.t += dt
    st.last_err, st.last_iter = err, it + 1
    return F_ao, nfock


_C1, _C2 = 0.5 - 3 ** 0.5 / 6, 0.5 + 3 ** 0.5 / 6           # Gauss-Legendre nodes
_A1, _A2 = (3 - 2 * 3 ** 0.5) / 12, (3 + 2 * 3 ** 0.5) / 12     # CF4 weights (Blanes & Moan 2006)


def _interp(hist, Fp, s):
    """F(t + s dt) by Lagrange interpolation through the known F at t-2dt, t-dt, t and the iterated F(t+dt).

    ``hist`` = [F(t-2dt), F(t-dt), F(t)] (missing entries are None at the start of a run). With all
    four points the interpolant is cubic (error O(dt^4)), which keeps CFM4 globally fourth order.
    """
    pts = [(-2.0, hist[0]), (-1.0, hist[1]), (0.0, hist[2]), (1.0, Fp)]
    pts = [(x, f) for x, f in pts if f is not None]
    out = 0.0
    for i, (xi, fi) in enumerate(pts):
        w = 1.0
        for j, (xj, _) in enumerate(pts):
            if j != i:
                w *= (s - xj) / (xi - xj)
        out = out + w * fi
    return out


def cfm4_step(ham, st: ElectronState, dt: float, tol: float = 1e-7, maxiter: int = 10):
    """Fourth-order commutator-free Magnus step (two exponentials), self-consistent in F(t+dt).

    EXPERIMENTAL. Globally fourth order for short times (verified), but F at the Gauss nodes comes
    from polynomial interpolation over past steps, so the scheme is not time symmetric and the energy
    drifts secularly (HT/6-31G HF: -3.9e-2 Eh over 40 a.u. at dt = 0.2). Use magnus2 for production.

    C(t+dt) = exp(-i dt (a1 F1 + a2 F2)) exp(-i dt (a2 F1 + a1 F2)) C(t),  F_k = F(t + c_k dt),
    with F at the Gauss nodes interpolated from F(t-dt), F(t) and the iterated F(t+dt).
    """
    if st.F_now is None:
        refresh(ham, st)
    hist = [getattr(st, "F_prev2", None), st.F_prev, st.F_now]
    if hist[1] is None:
        hist[0] = None
    F0 = st.F_now
    # predictor for F(t+dt): polynomial extrapolation through the known points
    Fp = _interp([None] + hist[:2], F0, 2.0) if hist[1] is not None else F0
    nfock = 0
    for it in range(maxiter):
        F1, F2 = _interp(hist, Fp, _C1), _interp(hist, Fp, _C2)
        Ua = [_expm_h(f, dt) for f in _blocks(_A2 * F1 + _A1 * F2, st.restricted)]
        Ub = [_expm_h(f, dt) for f in _blocks(_A1 * F1 + _A2 * F2, st.restricted)]
        Cnew = [ub @ (ua @ c) for ua, ub, c in zip(Ua, Ub, st.C)]
        trial = ElectronState(Cnew, st.occ, st.restricted)
        F_ao, E = fock_of(ham, trial)
        nfock += 1
        Fp_new = ham.to_orth(F_ao)
        err = np.abs(Fp_new - Fp).max()
        Fp = Fp_new
        if err < tol:
            break
    st.C = Cnew
    st.F_prev2, st.F_prev, st.F_now, st.E = st.F_prev, F0, Fp, E
    st.t += dt
    st.last_err, st.last_iter = err, it + 1
    return F_ao, nfock


STEPPERS = {"magnus2": magnus2_step, "cfm4": cfm4_step}


def run_fixed(ham, st: ElectronState, dt: float, nsteps: int, observe=None, every: int = 1,
              tol: float = 1e-7, method: str = "magnus2"):
    """Fixed-nuclei propagation. ``observe(ham, st, P) -> dict`` is called every ``every`` steps."""
    rows = []
    if st.F_now is None:
        refresh(ham, st)
    def rec():
        row = {"t": st.t, "E": st.E}
        if observe is not None:
            row.update(observe(ham, st, density_ao(ham, st)))
        rows.append(row)
    rec()
    nf = 0
    step = STEPPERS[method]
    for i in range(1, nsteps + 1):
        _, n = step(ham, st, dt, tol=tol)
        nf += n
        if i % every == 0:
            rec()
    return rows, nf
