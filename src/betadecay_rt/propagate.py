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


def _expm_h(Fp, dt):
    e, V = np.linalg.eigh(Fp)
    return (V * np.exp(-1j * dt * e)) @ V.conj().T


def _blocks(Fp, restricted):
    return [Fp] if restricted else [Fp[0], Fp[1]]


def refresh(ham, st: ElectronState):
    """Rebuild F'(t) and E at the current geometry (after a geometry change)."""
    F, E = ham.fock_energy(density_ao(ham, st))
    st.F_now, st.F_prev, st.E = ham.to_orth(F), None, E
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
        F_ao, E = ham.fock_energy(density_ao(ham, trial))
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


def run_fixed(ham, st: ElectronState, dt: float, nsteps: int, observe=None, every: int = 1,
              tol: float = 1e-7):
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
    for i in range(1, nsteps + 1):
        _, n = magnus2_step(ham, st, dt, tol=tol)
        nf += n
        if i % every == 0:
            rec()
    return rows, nf
