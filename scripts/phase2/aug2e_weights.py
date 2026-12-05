"""Phase 2.0 / F3a: sudden channel weights in the aug-cc-pVTZ union basis for the 1D HT / H2T+ models.

    python scripts/phase2/aug2e_weights.py [--n 100] [--procs 12] [--out DIR]  -> DIR/aug2e_weights.csv

For the first n shared Wigner samples (data/phase1/samples_<sys>.npz): exact 2-electron FCI
survival w0 (full-space CASCI of parent and daughter in a common orbital set, i.e. FCI in that
basis), and the PBE0 / HF determinant weights with the production settings (RI-JK) together with
the PBE0 continuum-like weight (channels occupying a daughter virtual with orbital energy > 0).
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def task(args):
    name, k = args
    from pyscf import fci, lib, scf
    lib.num_threads(1)
    from betadecay_rt import model1d as m
    from betadecay_rt.channels import channel_virtuals, decay_channels, is_ground
    from betadecay_rt.pair import build_pair
    mod = m.get_model(name)
    R0 = float(np.load(os.path.join(ROOT, "data", "phase1", f"samples_{name.replace('+', 'p')}.npz"))["R0"][k])
    atoms = [("H", tuple(x)) for x in mod.coords(R0)]
    pair = build_pair(atoms, mod.decay_index, "aug-cc-pvtz", charge=mod.charge_parent, unit="Bohr",
                      decay_basis="union", max_memory=1500)
    # exact 2e FCI in the common (parent RHF) orbital basis
    mfp = scf.RHF(pair.parent); mfp.conv_tol = 1e-10; mfp.verbose = 0; mfp.kernel()
    C = mfp.mo_coeff
    vec = []
    for mol in (pair.parent, pair.daughter):
        h1 = C.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ C
        eri = __import__("pyscf").ao2mo.full(mol, C)
        e, c = fci.direct_spin0.kernel(h1, eri, C.shape[1], (1, 1), tol=1e-12, max_cycle=300)
        vec.append(c)
    w0_fci = float(np.dot(vec[0].ravel(), vec[1].ravel()) ** 2)
    row = dict(system=name, k=k, R0=R0, nmo=C.shape[1], w0_fci=w0_fci)
    for xc in ("pbe0", "hf"):
        info = {}
        chs, tot, Cd, mfd = decay_channels(pair, xc, df=True, wmin=5e-3, max_memory=1500, info=info)
        nocc = int((mfd.mo_occ > 0).sum())
        cont = [any(mfd.mo_energy[a] > 0 for a in channel_virtuals(c, nocc)) for c in chs]
        row[f"w0_{xc}"] = next((c.weight for c in chs if is_ground(c)), 0.0)
        row[f"wcont_{xc}"] = sum(c.weight for c, f in zip(chs, cont) if f)
        row[f"nch_{xc}"] = len(chs)
        row[f"wkept_{xc}"] = sum(c.weight for c in chs)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--out", default=".")
    o = ap.parse_args()
    jobs = [(s, k) for s in ("HT", "H2T+") for k in range(o.n)]
    with Pool(o.procs) as pool:
        rows = pool.map(task, jobs, chunksize=2)
    with open(os.path.join(o.out, "aug2e_weights.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for s in ("HT", "H2T+"):
        R = [r for r in rows if r["system"] == s]
        mean = lambda key: np.mean([r[key] for r in R])
        print(f"{s:5s} n={len(R)} <w0> FCI {mean('w0_fci'):.4f} PBE0 {mean('w0_pbe0'):.4f} HF {mean('w0_hf'):.4f} | "
              f"continuum PBE0 {mean('wcont_pbe0'):.4f} | kept PBE0 {mean('wkept_pbe0'):.4f} n_ch {mean('nch_pbe0'):.1f}",
              flush=True)


if __name__ == "__main__":
    main()
