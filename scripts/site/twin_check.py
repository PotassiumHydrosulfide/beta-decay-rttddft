"""Cross-site twin check: run a fixed short HT Ehrenfest trajectory and compare with the stored
reference (tests/data/twin_reference.npz, recorded on the x86 reference machine).

    python scripts/site/twin_check.py [--write-reference] [--json out.json]

Identical numerics keys should agree bitwise (max diffs 0); different architectures/BLAS kernels are
expected to agree to round-off amplified by the propagation (well below the tolerances below).
Exit code 0 if within tolerance, 1 otherwise.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
REF = os.path.join(ROOT, "tests", "data", "twin_reference.npz")
TOL = {"R": 1e-6, "v": 1e-7, "E_tot": 1e-7, "q": 1e-6}      # bohr, a.u., Eh, e
NSTEP = 20


def run():
    from betadecay_rt import EhrenfestRun, Hamiltonian, build_pair, state_from_mos
    from betadecay_rt.analysis import lowdin_charges
    from betadecay_rt.propagate import density_ao
    HT = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.741))]
    pair = build_pair(HT, 1, "6-31g")
    hp = Hamiltonian(pair.parent, xc="pbe0", df=True); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc="pbe0", df=True)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    v = np.array([[0.0, 0.0, -2e-4], [0.0, 0.0, 3e-4]])
    r = EhrenfestRun(hd, st, pair.daughter.atom_coords(), v, pair.masses_daughter, 0.05, n_e=10,
                     grid_response=True, tol=1e-7)
    R, V, E, Q = [], [], [], []
    for _ in range(NSTEP):
        r.step()
        P = density_ao(hd, r.st)
        R.append(r.R.copy()); V.append(r.v.copy()); E.append(r.total_energy())
        Q.append(lowdin_charges(hd.mol, P, hd.S, hd.Xinv))
    return dict(R=np.array(R), v=np.array(V), E_tot=np.array(E), q=np.array(Q), nfock=r.nfock)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-reference", action="store_true"); ap.add_argument("--json")
    o = ap.parse_args()
    from betadecay_rt.sites import fingerprint
    fp = fingerprint()
    out = run()
    if o.write_reference:
        np.savez(REF, **out, numerics_key=fp["numerics_key"], arch=fp["arch"], cpu=fp["cpu_model"])
        print("wrote", REF); return 0
    ref = np.load(REF)
    diffs = {k: float(np.max(np.abs(out[k] - ref[k]))) for k in TOL}
    ok = all(diffs[k] <= TOL[k] for k in TOL)
    res = dict(ok=ok, diffs=diffs, tol=TOL, nfock=int(out["nfock"]), nfock_ref=int(ref["nfock"]),
               numerics_key=fp["numerics_key"], ref_numerics_key=str(ref["numerics_key"]),
               arch=fp["arch"], ref_arch=str(ref["arch"]), cpu=fp["cpu_model"])
    print(json.dumps(res))
    if o.json:
        json.dump(res, open(o.json, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
