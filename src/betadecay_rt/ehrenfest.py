"""Ehrenfest dynamics (classical nuclei, RT-TDHF/TDDFT electrons), Löwdin-carried scheme.

One nuclear step of length dT = n_e * dt is the symmetric (Strang) composition

    kick(dT/2) -> drift(dT/2) -> electrons(n_e Magnus steps at fixed R) -> drift(dT/2) -> kick(dT/2)

of the flows of H = T_nuc(v) + E(C', R). It is second order and time reversible; the conserved
quantity is E(C', R) + sum_A M_A v_A^2 / 2.

Optional linear constraint ``U`` (natm, 3): nuclei move only along R(q) = R_ref + q U (one
collective coordinate, e.g. the CM-fixed bond stretch of the Phase 1 1D models). Velocities stay
v = qdot U and the force is projected, qddot = -(grad . U) / mu with mu = sum_A M_A |U_A|^2, so
the conserved energy is unchanged in form.
"""
from __future__ import annotations

import numpy as np

from .forces import energy_gradient
from .pair import at_geometry
from .propagate import STEPPERS, density_ao, refresh


class EhrenfestRun:
    def __init__(self, ham, st, coords, vel, masses, dt, n_e=5, grid_response=False, tol=1e-7,
                 method="magnus2", U=None):
        self.ham, self.st = ham, st
        self.U = None if U is None else np.asarray(U, dtype=float)
        self.R = np.array(coords, dtype=float)          # Bohr (natm, 3)
        self.v = np.array(vel, dtype=float)
        self.M = np.asarray(masses, dtype=float)[:, None]
        if self.U is not None:
            self.v = self._project(self.v)
        self.dt, self.n_e, self.tol = dt, n_e, tol
        self.grid_response = grid_response
        self.stepper = STEPPERS[method]
        self.nfock = 0
        self._set_R(self.R)
        F = refresh(ham, st)
        self.nfock += 1
        self.grad = energy_gradient(ham, density_ao(ham, st), F, grid_response)
        self.t = st.t

    def _set_R(self, R):
        self.ham.set_geometry(at_geometry(self.ham.mol, R))

    def _project(self, vec):
        """Component of a velocity along U (mass-weighted projection gives the same for v = qdot U)."""
        M = getattr(self, "M", None)
        w = np.ones((len(vec), 1)) if M is None else M
        mu = float(np.sum(w * self.U ** 2))
        return (float(np.sum(w * vec * self.U)) / mu) * self.U

    def _accel(self):
        if self.U is None:
            return self.grad / self.M
        mu = float(np.sum(self.M * self.U ** 2))
        return (float(np.sum(self.grad * self.U)) / mu) * self.U

    def kinetic(self):
        return 0.5 * float(np.sum(self.M * self.v ** 2))

    def total_energy(self):
        return self.st.E + self.kinetic()

    def step(self):
        dT = self.n_e * self.dt
        self.v -= 0.5 * dT * self._accel()
        self.R = self.R + 0.5 * dT * self.v
        self._set_R(self.R)
        refresh(self.ham, self.st, keep_history=True); self.nfock += 1
        for _ in range(self.n_e):
            _, n = self.stepper(self.ham, self.st, self.dt, tol=self.tol)
            self.nfock += n
        self.R = self.R + 0.5 * dT * self.v
        self._set_R(self.R)
        F = refresh(self.ham, self.st, keep_history=True); self.nfock += 1
        self.grad = energy_gradient(self.ham, density_ao(self.ham, self.st), F, self.grid_response)
        self.v -= 0.5 * dT * self._accel()
        self.t = self.st.t
        return self

    def run(self, nsteps, observe=None, every=1):
        rows = []
        def rec():
            row = {"t": self.t, "E_el": self.st.E, "E_kin": self.kinetic(), "E_tot": self.total_energy(),
                   "R": self.R.copy(), "v": self.v.copy()}
            if observe is not None:
                row.update(observe(self.ham, self.st, density_ao(self.ham, self.st)))
            rows.append(row)
        rec()
        for i in range(1, nsteps + 1):
            self.step()
            if i % every == 0:
                rec()
        return rows
