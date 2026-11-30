"""Phase 0: Ehrenfest energy conservation over 20 fs after the T -> 3He quench.

usage: python ehrenfest_conservation.py {HT,HTO,CH3T} [--xc pbe0] [--dt 0.1] [--ne 5] [--fs 20]
Single trajectory from the equilibrium-like geometry with zero velocities (no ZPE sampling, no
recoil) -- a numerical test, not a physical result. Writes data/phase0/ehr_<sys>_dt<dt>_ne<ne>.npz
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from betadecay_rt import AU_PER_FS, EhrenfestRun, Hamiltonian, build_pair, state_from_mos  # noqa: E402
from betadecay_rt.analysis import mulliken_charges  # noqa: E402
from systems import SYSTEMS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system"); ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--dt", type=float, default=0.1); ap.add_argument("--ne", type=int, default=5)
    ap.add_argument("--fs", type=float, default=20.0)
    a = ap.parse_args()
    atoms, didx, basis = SYSTEMS[a.system]
    pair = build_pair(atoms, didx, basis)
    hp = Hamiltonian(pair.parent, xc=a.xc, df=True); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc=a.xc, df=True)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    t0 = time.perf_counter()
    run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), np.zeros((len(atoms), 3)),
                       pair.masses_daughter, a.dt, n_e=a.ne, grid_response=True)
    nsteps = int(round(a.fs * AU_PER_FS / (a.dt * a.ne)))
    every = max(1, int(round(1.0 / (a.dt * a.ne))))             # sample every ~1 a.u.
    obs = lambda h, s, P: {"qHe": mulliken_charges(h.mol, P, h.S)[didx]}
    rows = run.run(nsteps, observe=obs, every=every)
    wall = time.perf_counter() - t0
    t = np.array([r["t"] for r in rows]); Et = np.array([r["E_tot"] for r in rows])
    R = np.array([r["R"] for r in rows]); q = np.array([r["qHe"] for r in rows])
    d_He = np.linalg.norm(R[:, didx] - R[:, 0], axis=1)
    out = os.path.join(ROOT, "data", "phase0", f"ehr_{a.system}_dt{a.dt}_ne{a.ne}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, t=t, E_tot=Et, E_el=[r["E_el"] for r in rows], E_kin=[r["E_kin"] for r in rows],
             R=R, qHe=q, d_He=d_He)
    print(f"{a.system} {a.xc} dt={a.dt} ne={a.ne} T={t[-1]:.1f} a.u.: E_tot max-min={Et.max()-Et.min():.2e} "
          f"end-start={Et[-1]-Et[0]:.2e} Eh; d(He-atom0) {d_He[0]:.3f}->{d_He[-1]:.3f} bohr; "
          f"qHe {q[0]:.3f}->{q[-1]:.3f}; fock/e-step={run.nfock/(nsteps*a.ne):.2f}; wall={wall:.0f}s", flush=True)
