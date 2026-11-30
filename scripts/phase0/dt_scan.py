"""Phase 0: time-step / Magnus-tolerance scan at fixed nuclei after the T -> 3He quench.

usage: python dt_scan.py {HT,HTO,CH3T} [--xc pbe0] [--T 208]
Reference: dt = 0.025 a.u., tol = 1e-10. Observables sampled every 0.4 a.u.:
total energy, Mulliken charge of the He centre, dipole vector.
Writes data/phase0/dt_scan_<sys>.csv and dt_scan_<sys>.npz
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
from betadecay_rt import Hamiltonian, build_pair, run_fixed, state_from_mos  # noqa: E402
from betadecay_rt.analysis import dipole, mulliken_charges  # noqa: E402
from systems import SYSTEMS  # noqa: E402

SAMPLE = 0.4


def run(name, xc, T, dt, tol, hp, pair, didx):
    hd = Hamiltonian(pair.daughter, xc=xc, df=True)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    every = int(round(SAMPLE / dt))
    obs = lambda h, s, P: {"qHe": mulliken_charges(h.mol, P, h.S)[didx], "mu": dipole(h.mol, P)}
    t0 = time.perf_counter()
    rows, nf = run_fixed(hd, st, dt, int(round(T / dt)), observe=obs, every=every, tol=tol)
    wall = time.perf_counter() - t0
    return (np.array([r["E"] for r in rows]), np.array([r["qHe"] for r in rows]),
            np.array([r["mu"] for r in rows]), nf / int(round(T / dt)), wall)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system"); ap.add_argument("--xc", default="pbe0"); ap.add_argument("--T", type=float, default=208.0)
    a = ap.parse_args()
    atoms, didx, basis = SYSTEMS[a.system]
    pair = build_pair(atoms, didx, basis)
    hp = Hamiltonian(pair.parent, xc=a.xc, df=True); hp.mf.kernel()
    out_dir = os.path.join(ROOT, "data", "phase0"); os.makedirs(out_dir, exist_ok=True)
    Eref, qref, muref, nfr, wr = run(a.system, a.xc, a.T, 0.025, 1e-10, hp, pair, didx)
    print(f"{a.system} ref done: nao={pair.daughter.nao} fock/step={nfr:.2f} wall={wr:.0f}s", flush=True)
    lines = ["system,xc,nao,dt,tol,fock_per_step,wall_s,max_dq_He,max_dmu,E_drift,E_offset"]
    series = {"Eref": Eref, "qref": qref, "muref": muref}
    for dt in (0.4, 0.2, 0.1, 0.05):
        for tol in (1e-5, 1e-7):
            E, q, mu, nf, w = run(a.system, a.xc, a.T, dt, tol, hp, pair, didx)
            line = (f"{a.system},{a.xc},{pair.daughter.nao},{dt},{tol:.0e},{nf:.3f},{w:.1f},"
                    f"{np.abs(q-qref).max():.3e},{np.abs(mu-muref).max():.3e},{E.max()-E.min():.3e},"
                    f"{np.abs(E-Eref).max():.3e}")
            lines.append(line); print(line, flush=True)
            series[f"q_dt{dt}_tol{tol:.0e}"] = q
            series[f"E_dt{dt}_tol{tol:.0e}"] = E
    open(os.path.join(out_dir, f"dt_scan_{a.system}.csv"), "w").write("\n".join(lines) + "\n")
    np.savez(os.path.join(out_dir, f"dt_scan_{a.system}.npz"), t=np.arange(len(Eref)) * SAMPLE, **series)
