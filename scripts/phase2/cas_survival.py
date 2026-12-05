"""Phase 2.0 / F2: correlated sudden survival probability w0 from common-orbital CASCI.

    python scripts/phase2/cas_survival.py SYS [--ngeo 4] [--threads 12] [--out DIR]   (SYS: HT1D, HTO, CH3T, C2H5T)
        -> DIR/cas_survival_<SYS>.csv

Parent and daughter share the AO basis (union basis on the decay centre), so CASCI of both
Hamiltonians in the SAME orbital set gives CI vectors in the same determinant space and
w0 = (c_parent . c_daughter)^2 (frozen core identical in both).  Orbital sets:
  parent : parent RHF canonical orbitals; active = valence occupied + lowest virtuals;
  mixed  : parent occupied, then the part of the daughter RHF occupied space orthogonal to it
           (n_val vectors), then the remaining parent virtual space semicanonicalised with the
           parent Fock matrix; active = parent valence occupied + daughter complement + virtuals.
           The smallest mixed space (2 n_val electrons in 2 n_val orbitals) already contains both
           RHF determinants exactly.
Active spaces grow with extra virtuals; HT1D (1D model at the parent equilibrium, aug-cc-pVTZ
union) runs up to the full space, which is the exact 2-electron FCI value in that basis.
Also reported: the RHF determinant overlap |det(C_d,occ^T S C_p,occ)|^2.
Geometries: optimised parent (k = -1) for both schemes and all sizes; Wigner samples 0..ngeo-1 with
the mixed scheme at one size (MID_SIZE).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SIZES = {"HT1D": [2, 4, 8, 16, 32, None], "HTO": [8, 12, 16, 20], "CH3T": [8, 12, 16, 20], "C2H5T": [14]}
MID_SIZE = {"HT1D": 8, "HTO": 16, "CH3T": 16, "C2H5T": 14}


def _pair(sysname, k):
    from betadecay_rt.pair import build_pair
    if sysname == "HT1D":
        from betadecay_rt import model1d as m
        mod = m.get_model("HT")
        R = 1.4 if k < 0 else float(np.load(os.path.join(ROOT, "data", "phase1", "samples_HT.npz"))["R0"][k])
        atoms = [("H", tuple(x)) for x in mod.coords(R)]
        return build_pair(atoms, mod.decay_index, "aug-cc-pvtz", unit="Bohr", decay_basis="union"), 0
    d = np.load(os.path.join(ROOT, "data", "phase2", f"parent_{sysname}.npz"))
    X = d["coords"] if k < 0 else d["X"][k]
    atoms = [(str(s), tuple(x)) for s, x in zip(d["symbols"], X)]
    nheavy = sum(str(s) not in ("H", "T") for s in d["symbols"])
    return build_pair(atoms, int(d["decay_index"]), str(d["basis"]), unit="Bohr", decay_basis="union"), nheavy


def _orth(C, S, keep=None):
    M = C.T @ S @ C
    e, v = np.linalg.eigh(M)
    idx = np.argsort(-e)[: (keep if keep is not None else int((e > 1e-8).sum()))]
    return C @ v[:, idx] / np.sqrt(e[idx])


def orbitals(mfp, mfd, ncore, scheme):
    S = mfp.mol.intor("int1e_ovlp")
    nocc = int((mfp.mo_occ > 0).sum())
    if scheme == "parent":
        return mfp.mo_coeff, nocc
    Cp = mfp.mo_coeff[:, :nocc]
    Cd = mfd.mo_coeff[:, :nocc]
    nval = nocc - ncore
    D = _orth(Cd - Cp @ (Cp.T @ S @ Cd), S, keep=nval)
    B = np.hstack([Cp, D])
    V0 = mfp.mo_coeff[:, nocc:]
    V = _orth(V0 - B @ (B.T @ S @ V0), S, keep=mfp.mo_coeff.shape[1] - nocc - nval)
    F = mfp.get_fock()
    e, u = np.linalg.eigh(V.T @ F @ V)
    return np.hstack([Cp, D, V @ u]), nocc


def casci(mol, mo, ncore, ncas, nelec):
    from pyscf import mcscf, scf
    mc = mcscf.CASCI(scf.RHF(mol), ncas, nelec, ncore=ncore)
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-10
    mc.fcisolver.max_cycle = 300
    mc.fcisolver.spin = 0
    e = mc.kernel(mo)[0]
    return float(e), np.asarray(mc.ci)


def run_geom(sysname, k, schemes, sizes):
    from pyscf import scf
    pair, ncore = _pair(sysname, k)
    mfp = scf.RHF(pair.parent); mfp.conv_tol = 1e-10; mfp.verbose = 0; mfp.kernel()
    mfd = scf.RHF(pair.daughter); mfd.conv_tol = 1e-10; mfd.verbose = 0; mfd.kernel()
    S = pair.parent.intor("int1e_ovlp")
    nocc = int((mfp.mo_occ > 0).sum())
    w_hf = float(np.linalg.det(mfd.mo_coeff[:, :nocc].T @ S @ mfp.mo_coeff[:, :nocc]) ** 4)   # alpha x beta, squared
    rows = []
    for scheme in schemes:
        mo, _ = orbitals(mfp, mfd, ncore, scheme)
        nval = nocc - ncore
        for size in sizes:
            ncas = (mo.shape[1] - ncore) if size is None else size
            t0 = time.time()
            ep, cp = casci(pair.parent, mo, ncore, ncas, 2 * nval)
            ed, cd = casci(pair.daughter, mo, ncore, ncas, 2 * nval)
            w0 = float(np.dot(cp.ravel(), cd.ravel()) ** 2)
            rows.append(dict(system=sysname, k=k, scheme=scheme, ncas=ncas, nelecas=2 * nval, ncore=ncore,
                             nmo=mo.shape[1], ndet=cp.size, w0_cas=w0, w0_hfdet=w_hf, E_parent=ep, E_daughter=ed,
                             E_rhf_p=float(mfp.e_tot), E_rhf_d=float(mfd.e_tot), wall_s=time.time() - t0))
            print(f"{sysname} k={k:3d} {scheme:6s} CAS({2 * nval},{ncas}) ndet={cp.size:9d} w0={w0:.5f} "
                  f"(RHF det {w_hf:.5f}) {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sys"); ap.add_argument("--ngeo", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--out", default=".")
    o = ap.parse_args()
    from pyscf import lib
    lib.num_threads(o.threads)
    rows = run_geom(o.sys, -1, ("parent", "mixed"), SIZES[o.sys])
    for k in range(o.ngeo):
        rows += run_geom(o.sys, k, ("mixed",), [MID_SIZE[o.sys]])
    with open(os.path.join(o.out, f"cas_survival_{o.sys}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
