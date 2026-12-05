"""Phase 2.0 / F1: sudden-channel survey for HTO, CH3T, C2H5T (Kohn-Sham / HF determinant expansion).

    python scripts/phase2/channel_survey.py SYS [SYS ...] [--ngeo 10] [--procs 12] [--out DIR]
        -> DIR/channel_survey.csv (one row per geometry x method), DIR/channel_list.csv

Geometries: the optimised parent (k = -1) and the first ``ngeo`` zero-point Wigner samples of
data/phase2/parent_<SYS>.npz.  Methods: PBE0 and HF, RI-JK (def2-universal-jkfit), union basis
(production settings).  For each: ground-channel weight w0 = |<Phi0_d|Phi_p>|^2, coverage of the
expansion truncated at 1 and 2 excitations (exact channel weight, Cauchy-Binet), number and total
weight of channels >= WMIN, weight of 'continuum-like' channels (a daughter virtual with
orbital energy > 0 Eh is occupied), and the lowest daughter triplet (UKS/UHF) relative to the
daughter singlet (RKS/RHF) at that geometry.
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
WMIN = 5e-3


def task(args):
    sysname, k, xc = args
    from pyscf import lib
    lib.num_threads(1)
    from betadecay_rt.channels import channel_virtuals, decay_channels, is_ground
    from betadecay_rt.hamiltonian import make_mf
    from betadecay_rt.pair import build_pair
    d = np.load(os.path.join(ROOT, "data", "phase2", f"parent_{sysname}.npz"))
    X = d["coords"] if k < 0 else d["X"][k]
    atoms = [(str(s), tuple(x)) for s, x in zip(d["symbols"], X)]
    pair = build_pair(atoms, int(d["decay_index"]), str(d["basis"]), unit="Bohr", decay_basis="union",
                      max_memory=1500)
    t0 = time.time()
    info = {}
    chs, tot, Cd, mfd = decay_channels(pair, xc, df=True, max_exc=2, wmin=WMIN, max_memory=1500, info=info)
    nocc = int((mfd.mo_occ > 0).sum())
    eps = mfd.mo_energy
    cont = [any(eps[a] > 0 for a in channel_virtuals(c, nocc)) for c in chs]
    w0 = next((c.weight for c in chs if is_ground(c)), 0.0)
    molt = pair.daughter.copy()
    molt.spin = 2
    molt.build(False, False)
    mft = make_mf(molt, xc, restricted=False, df=True, max_memory=1500)
    mft.kernel()
    row = dict(system=sysname, k=k, xc=xc, nao=pair.daughter.nao, nocc=nocc, w0=w0,
               cov_exc1=info["cov_exc1"], cov_exc2=info["cov_exc2"], n_strings=info["n_strings"],
               n_ch=len(chs), w_kept=sum(c.weight for c in chs),
               w_cont=sum(c.weight for c, f in zip(chs, cont) if f),
               homo_d=float(eps[nocc - 1]), lumo_d=float(eps[nocc]),
               E_parent=info["E_parent"], E_daughter_S=info["E_daughter"],
               dE_T_S_eV=(float(mft.e_tot) - info["E_daughter"]) * 27.211386 if mft.converged else np.nan,
               wall_s=time.time() - t0)
    lst = [dict(system=sysname, k=k, xc=xc, rank=i, label=c.label, weight=c.weight, continuum=int(f),
                eps_max=max([float(eps[a]) for a in channel_virtuals(c, nocc)] or [np.nan]))
           for i, (c, f) in enumerate(zip(chs, cont))]
    return row, lst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+"); ap.add_argument("--ngeo", type=int, default=10)
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--out", default=".")
    o = ap.parse_args()
    jobs = [(s, k, xc) for s in o.systems for k in range(-1, o.ngeo) for xc in ("pbe0", "hf")]
    with Pool(o.procs) as pool:
        res = pool.map(task, jobs, chunksize=1)
    rows = [r for r, _ in res]
    lst = [x for _, l in res for x in l]
    for name, data in (("channel_survey.csv", rows), ("channel_list.csv", lst)):
        with open(os.path.join(o.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for s in o.systems:
        for xc in ("pbe0", "hf"):
            R = [r for r in rows if r["system"] == s and r["xc"] == xc]
            eq = [r for r in R if r["k"] == -1][0]
            wig = [r for r in R if r["k"] >= 0]
            print(f"{s:6s} {xc:4s} eq: w0={eq['w0']:.4f} cov1={eq['cov_exc1']:.4f} cov2={eq['cov_exc2']:.4f} "
                  f"n_ch={eq['n_ch']} w_kept={eq['w_kept']:.4f} w_cont={eq['w_cont']:.4f} T-S={eq['dE_T_S_eV']:.2f} eV | "
                  f"Wigner({len(wig)}): <w0>={np.mean([r['w0'] for r in wig]):.4f} "
                  f"<cov2>={np.mean([r['cov_exc2'] for r in wig]):.4f} <n_ch>={np.mean([r['n_ch'] for r in wig]):.1f} "
                  f"<w_cont>={np.mean([r['w_cont'] for r in wig]):.4f}", flush=True)


if __name__ == "__main__":
    main()
