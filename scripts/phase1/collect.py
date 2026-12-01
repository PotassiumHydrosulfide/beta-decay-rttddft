"""Collect finished Phase 1 TDHF/TDDFT-Ehrenfest trajectories of a campaign into one npz.

    python scripts/phase1/collect.py <campaign_dir> <out.npz>

Per manifest group (e.g. HT_pbe0_r+0): R(t) along the 1D coordinate (mass-weighted projection
on U), Löwdin charge on the 3He centre, total-energy drift, sample index. Only DONE
trajectories are included; the count per group is stored so partial campaigns are explicit.
"""
import csv
import os
import sys

import h5py
import numpy as np


def main(cdir, out):
    with open(os.path.join(cdir, "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        td = os.path.join(cdir, "traj", r["traj_id"])
        if not os.path.exists(os.path.join(td, "DONE")):
            continue
        ini = np.load(os.path.join(cdir, "init", f"{r['traj_id']}.npz"))
        U, k, di = ini["U"], int(ini["sample_index"]), int(ini["decay_index"])
        with h5py.File(os.path.join(td, "obs.h5"), "r") as h:
            t, Rxyz, Et = h["t"][()], h["R"][()], h["E_tot"][()]
            qhe = h["q_lowdin"][:, di]
        Mw = np.ones(len(U))   # U has no x/y part; any positive weights give the same q on the line
        base = Rxyz[0] - (np.sum(Mw[:, None] * Rxyz[0] * U) / np.sum(Mw[:, None] * U * U)) * U
        q = np.einsum("tax,ax->t", Rxyz - base, U * Mw[:, None]) / np.sum(Mw[:, None] * U * U)
        g = groups.setdefault(r["group"], dict(t=t, R=[], qHe=[], dE=[], k=[], meta=r))
        g["R"].append(q); g["qHe"].append(qhe); g["dE"].append(Et - Et[0]); g["k"].append(k)
    arrs = {}
    for name, g in groups.items():
        n = min(len(x) for x in g["R"])
        arrs[f"{name}_t"] = g["t"][:n]
        arrs[f"{name}_R"] = np.array([x[:n] for x in g["R"]], dtype=np.float32)
        arrs[f"{name}_qHe"] = np.array([x[:n] for x in g["qHe"]], dtype=np.float32)
        arrs[f"{name}_dE"] = np.array([x[:n] for x in g["dE"]], dtype=np.float32)
        arrs[f"{name}_k"] = np.array(g["k"])
        print(f"{name:16s} n={len(g['k']):4d} max|dE|={np.abs(arrs[name + '_dE']).max():.1e}")
    np.savez_compressed(out, groups=np.array(sorted(groups)), **arrs)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
