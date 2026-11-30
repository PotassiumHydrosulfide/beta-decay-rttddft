"""Regression of betadecay_rt against TiDES (Kretchmer group, Apache-2.0) for the T -> 3He quench.

Run in an environment that has TiDES (pip install git+https://github.com/jskretchmer/TIDES) and
PySCF 2.15.1; betadecay_rt is imported from ../../src. Writes tests/data/tides_reference.npz and a
summary table to stdout.

Cases
  A. fixed nuclei, HTO 6-31G, RHF and PBE0: energy and dipole over 20 a.u. (dt = 0.1)
  B. Ehrenfest, HT 6-31G, RHF: internuclear distance over 40 a.u. (TiDES masses, dt = 0.05 and 0.02)
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pyscf import data  # noqa: E402
from tides import rt_integrators, rt_scf as tides_rt_scf, rt_ehrenfest as tides_ehr  # noqa: E402

from betadecay_rt import (EhrenfestRun, Hamiltonian, build_pair, run_fixed,  # noqa: E402
                          state_from_mos)
from betadecay_rt.analysis import dipole  # noqa: E402

HTO = [("O", (0, 0, 0.117)), ("H", (0, 0.757, -0.469)), ("H", (0, -0.757, -0.469))]
HT = [("H", (0, 0, 0)), ("H", (0, 0, 0.741))]


def _record_tides(kind):
    """Wrap the TiDES integrator so every step is recorded."""
    rec = []
    orig = rt_integrators.INTEGRATORS["magnus_interpol"]

    def wrapped(r):
        orig(r)
        if kind == "fixed":
            rec.append((r.current_time, r._scf.energy_tot(dm=r.den_ao),
                        np.asarray(r._scf.dip_moment(mol=r._scf.mol, dm=r.den_ao.real, unit="A.U.", verbose=0))))
        else:
            pos = r.nuc.pos
            rec.append((r.current_time, np.linalg.norm(pos[1] - pos[0])))
    rt_integrators.INTEGRATORS["magnus_interpol"] = wrapped
    return rec, orig


def case_fixed(xc, dt=0.1, T=20.0):
    pair = build_pair(HTO, 2, "6-31g")
    hp = Hamiltonian(pair.parent, xc=xc); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc=xc)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    rows, _ = run_fixed(hd, st, dt, int(round(T / dt)), tol=1e-10,
                        observe=lambda h, s, P: {"mu": dipole(h.mol, P)})
    t_o = np.array([r["t"] for r in rows]); E_o = np.array([r["E"] for r in rows])
    mu_o = np.array([r["mu"] for r in rows])
    mfd = Hamiltonian(pair.daughter, xc=xc).mf
    mfd.mo_coeff, mfd.mo_occ, mfd.mo_energy = hp.mf.mo_coeff, hp.mf.mo_occ, hp.mf.mo_energy
    chk = os.path.join(tempfile.mkdtemp(), "tides.chk")
    rt = tides_rt_scf.RT_SCF(mfd, dt, T, chkfile=chk, verbose=0)
    rt.magnus_tolerance, rt.magnus_maxiter = 1e-12, 200
    rec, orig = _record_tides("fixed")
    try:
        rt.kernel()
    finally:
        rt_integrators.INTEGRATORS["magnus_interpol"] = orig
    E_t = np.array([r[1] for r in rec]); mu_t = np.array([r[2] for r in rec])
    n = min(len(E_t), len(E_o) - 1)
    dE = np.abs(E_o[1:n + 1] - E_t[:n]).max()
    dmu = np.abs(mu_o[1:n + 1] - mu_t[:n]).max()
    print(f"A  fixed  {xc:5s}  steps={n}  max|dE|={dE:.2e} Eh  max|dmu|={dmu:.2e} a.u.", flush=True)
    return dict(t=t_o, E=E_o, mu=mu_o, dE=dE, dmu=dmu)


def case_ehrenfest(dt, T=40.0):
    pair = build_pair(HT, 1, "6-31g", decay_basis="parent")
    hp = Hamiltonian(pair.parent, xc="HF"); hp.mf.kernel()
    masses = np.array([data.elements.COMMON_ISOTOPE_MASSES[int(z)] * data.nist.AMU2AU
                       for z in pair.daughter.atom_charges()])          # TiDES convention
    hd = Hamiltonian(pair.daughter, xc="HF")
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    ours = EhrenfestRun(hd, st, pair.daughter.atom_coords(), np.zeros((2, 3)), masses, dt, n_e=1, tol=1e-10)
    rows = ours.run(int(round(T / dt)))
    r_o = np.array([np.linalg.norm(r["R"][1] - r["R"][0]) for r in rows])
    mfd = Hamiltonian(pair.daughter, xc="HF").mf
    mfd.mo_coeff, mfd.mo_occ, mfd.mo_energy = hp.mf.mo_coeff, hp.mf.mo_occ, hp.mf.mo_energy
    chk = os.path.join(tempfile.mkdtemp(), "tides.chk")
    rt = tides_ehr.RT_Ehrenfest(mfd, dt, T, chkfile=chk, verbose=0, Ne_step=1, N_step=1)
    rt.magnus_tolerance, rt.magnus_maxiter = 1e-12, 200
    rec, orig = _record_tides("ehr")
    try:
        rt.kernel()
    finally:
        rt_integrators.INTEGRATORS["magnus_interpol"] = orig
    r_t = np.array([r[1] for r in rec])
    n = min(len(r_t), len(r_o) - 1)
    dr = np.abs(r_o[1:n + 1] - r_t[:n]).max()
    print(f"B  Ehrenfest HT RHF dt={dt}: r(T) ours={r_o[n]:.6f} TiDES={r_t[n-1]:.6f}  max|dr|={dr:.2e} bohr",
          flush=True)
    return dict(r=r_o, dr=dr)


if __name__ == "__main__":
    out = {}
    for xc in ["HF", "pbe0"]:
        res = case_fixed(xc)
        out[f"fixed_{xc}_t"], out[f"fixed_{xc}_E"], out[f"fixed_{xc}_mu"] = res["t"], res["E"], res["mu"]
    for dt in [0.05, 0.02]:
        res = case_ehrenfest(dt)
        out[f"ehr_dt{dt}_r"] = res["r"]
    np.savez(os.path.join(ROOT, "tests", "data", "tides_reference.npz"), **out)
    print("saved tests/data/tides_reference.npz")
