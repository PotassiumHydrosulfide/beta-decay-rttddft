"""Phase 2.0: parent geometry, Hessian and zero-point Wigner ensemble for HTO / CH3T / C2H5T.

    python scripts/phase2/prep_parent.py SYS [--procs 12] [--nsamp 200] [--seed 20261204]
        -> data/phase2/parent_<SYS>.npz

Electronic structure = production settings (docs/research_plan.md section 4): PBE0, RI-JK
(def2-universal-jkfit), union basis on the tritium centre (betadecay_rt.pair, PHASE2_BASIS),
conv_tol 1e-10; for the optimisation and Hessian the XC grid is level 4 with grid response.
Optimisation: scipy BFGS on Cartesian coordinates with analytic gradients (max |g| <= 2e-5 Eh/bohr).
Hessian: central differences of analytic gradients (step 0.005 bohr), symmetrised, in parallel.
Normal modes / Wigner: betadecay_rt.sampling.harmonic_wigner with the parent (tritium) masses,
T = 0 K.  Stored: coords (bohr), symbols, decay_index, masses, E, gmax, hessian, freq_cm, X, P.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt.pair import build_pair                     # noqa: E402
from betadecay_rt.sampling import harmonic_wigner, normal_modes  # noqa: E402
from betadecay_rt.systems import PHASE2_BASIS, SYSTEMS       # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
HARTREE_CM = 219474.6313705
_CTX = {}


def _mf(mol):
    from pyscf import dft
    mf = dft.RKS(mol, xc="pbe0").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    mf.verbose = 0
    return mf


def _pair_at(X):
    atoms, didx, _ = SYSTEMS[_CTX["sys"]]
    atoms = [(s, tuple(x)) for (s, _), x in zip(atoms, X)]
    return build_pair(atoms, didx, PHASE2_BASIS[_CTX["sys"]], unit="Bohr", decay_basis="union", max_memory=1500)


def energy_grad(X, dm0=None):
    mf = _mf(_pair_at(X).parent)
    e = mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError("parent SCF not converged")
    g = mf.nuc_grad_method()
    g.grid_response = True
    g.verbose = 0
    return e, g.kernel(), mf.make_rdm1()


def _fd_worker(args):
    i, k, s, X, sysname = args
    _CTX["sys"] = sysname
    Xp = X.copy(); Xp[i, k] += s
    return i, k, s, energy_grad(Xp)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sys"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--nsamp", type=int, default=200); ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--step", type=float, default=0.005)
    o = ap.parse_args()
    _CTX["sys"] = o.sys
    from pyscf import lib
    from scipy.optimize import minimize
    t0 = time.time()
    atoms, didx, _ = SYSTEMS[o.sys]
    X0 = np.array([x for _, x in atoms]) / 0.52917721092
    lib.num_threads(o.procs)
    cache = {"dm": None, "n": 0}

    def fg(x):
        e, g, dm = energy_grad(x.reshape(-1, 3), cache["dm"])
        cache["dm"] = dm; cache["n"] += 1
        return e, g.ravel()

    res = minimize(fg, X0.ravel(), jac=True, method="BFGS", options=dict(gtol=2e-5, maxiter=300))
    X = res.x.reshape(-1, 3)
    E, G, _ = energy_grad(X)
    gmax = float(np.abs(G).max())
    print(f"{o.sys}: opt {cache['n']} gradients, E={E:.8f}, max|g|={gmax:.1e} ({time.time() - t0:.0f} s)", flush=True)
    lib.num_threads(1)
    jobs = [(i, k, s, X, o.sys) for i in range(len(X)) for k in range(3) for s in (o.step, -o.step)]
    with Pool(o.procs) as pool:
        out = pool.map(_fd_worker, jobs)
    n = 3 * len(X)
    H = np.zeros((n, n))
    gp = {(i, k, s): g for i, k, s, g in out}
    for i in range(len(X)):
        for k in range(3):
            H[3 * i + k] = (gp[(i, k, o.step)] - gp[(i, k, -o.step)]).ravel() / (2 * o.step)
    asym = float(np.abs(H - H.T).max())
    H = 0.5 * (H + H.T)
    M = _pair_at(X).masses_parent
    w, _ = normal_modes(H, M, X)
    rng = np.random.default_rng(o.seed)
    Xs, Ps = harmonic_wigner(X, M, H, o.nsamp, rng, temperature=0.0)
    os.makedirs(os.path.join(ROOT, "data", "phase2"), exist_ok=True)
    path = os.path.join(ROOT, "data", "phase2", f"parent_{o.sys}.npz")
    np.savez(path, coords=X, symbols=np.array([s for s, _ in atoms]), decay_index=didx, masses=M, E=E, gmax=gmax,
             hessian=H, hess_asym=asym, freq_cm=w * HARTREE_CM, X=Xs, P=Ps, seed=o.seed, basis=PHASE2_BASIS[o.sys],
             xc="pbe0", zpe=0.5 * w.sum())
    print(f"{o.sys}: Hessian asym {asym:.1e}, freqs (cm-1) {np.round(w * HARTREE_CM, 1).tolist()}, "
          f"ZPE {0.5 * w.sum() * 27.211386:.3f} eV, {o.nsamp} Wigner samples -> {path} ({time.time() - t0:.0f} s)",
          flush=True)


if __name__ == "__main__":
    main()
