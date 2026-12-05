"""Collect a harvested channel-resolved campaign (coordinator home) into one npz.

    python scripts/phase1/collect_cr.py <coord_home> <out.npz> [group_substring]

Per group: R(t) on the 1D coordinate, Löwdin charge on 3He, energy drift, sample index k,
channel label/index, sudden weight w and per-sample renormalised weight wt = w / sum_c w (over
the channels of that sample that finished).  Samples with an unfinished or failed channel are
dropped entirely (counted in <group>_ndrop) so that every kept sample has its full channel set.
"""
import csv
import json
import os
import sys

import h5py
import numpy as np


def main(home, out, group_filter=None):
    with open(os.path.join(home, "master", "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    by = {}
    for r in rows:
        if group_filter and group_filter not in r["group"]:
            continue
        tid = r["traj_id"]
        k = int(tid.split("_")[-2])
        by.setdefault((r["group"], k), []).append(r)
    groups = {}
    for (grp, k), rs in sorted(by.items()):
        g = groups.setdefault(grp, dict(R=[], qHe=[], dE=[], k=[], c=[], lab=[], w=[], wt=[], mf=[], t=None, ndrop=0))
        recs, ok = [], True
        for r in rs:
            rd = os.path.join(home, "results", r["traj_id"])
            hv = os.path.join(rd, "HARVEST.json")
            if not (os.path.exists(os.path.join(rd, "DONE")) and os.path.exists(hv)):
                ok = False; break
            ini = np.load(os.path.join(home, "master", "init", f"{r['traj_id']}.npz"))
            U, di = ini["U"], int(ini["decay_index"])
            with h5py.File(os.path.join(rd, "obs.h5"), "r") as h:
                t, Rxyz, Et, qhe = h["t"][()], h["R"][()], h["E_tot"][()], h["q_lowdin"][:, di]
            base = Rxyz[0] - (np.sum(Rxyz[0] * U) / np.sum(U * U)) * U
            q = np.einsum("tax,ax->t", Rxyz - base, U) / np.sum(U * U)
            recs.append((q, qhe, Et - Et[0], int(ini["channel_index"]), str(ini["channel"]),
                         float(ini["weight"]), int(ini["mom_fail"]), t))
        if not ok:
            g["ndrop"] += 1
            continue
        wsum = sum(x[5] for x in recs)
        for q, qhe, dE, ci, lab, w, mf, t in recs:
            g["R"].append(q); g["qHe"].append(qhe); g["dE"].append(dE); g["k"].append(k); g["c"].append(ci)
            g["lab"].append(lab); g["w"].append(w); g["wt"].append(w / wsum); g["mf"].append(mf)
            g["t"] = t if g["t"] is None or len(t) < len(g["t"]) else g["t"]
    arrs = {}
    for name, g in groups.items():
        if not g["R"]:
            continue
        n = min(len(x) for x in g["R"])
        arrs[f"{name}_t"] = g["t"][:n]
        for key in ("R", "qHe", "dE"):
            arrs[f"{name}_{key}"] = np.array([x[:n] for x in g[key]], dtype=np.float32)
        for key in ("k", "c", "w", "wt", "mf"):
            arrs[f"{name}_{key}"] = np.array(g[key])
        arrs[f"{name}_lab"] = np.array(g["lab"])
        arrs[f"{name}_ndrop"] = g["ndrop"]
        print(f"{name:22s} samples={len(set(g['k'])):4d} traj={len(g['k']):5d} dropped={g['ndrop']:3d} "
              f"max|dE|={np.abs(arrs[name + '_dE']).max():.1e} mom_fallback={sum(g['mf'])}")
    np.savez_compressed(out, groups=np.array(sorted(k for k in groups if groups[k]["R"])), **arrs)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
