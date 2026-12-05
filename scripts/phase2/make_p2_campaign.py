"""Phase 2 campaign builder: channel-resolved, stratified initial conditions for HTO / CH3T / C2H5T.

    python scripts/phase2/make_p2_campaign.py SYS OUTDIR [--k0 0] [--ngeo 50] [--xc pbe0] [--t-fs 50]
                                              [--recoil sampled|none] [--trial] [--procs 12] [--seed S]

Design (docs/phase1_cr_report.md section 5, adopted 2026-12-04):
* nuclei: zero-point Wigner samples of data/phase2/parent_<SYS>.npz (sample k = k0 .. k0+ngeo-1);
* recoil: one 3He recoil vector per sample from the beta spectrum and the e-nu angular correlation
  (betadecay_rt.sampling.sample_recoil, isotropic), added to the decaying atom; COM motion removed;
* electrons: parent KS determinant expanded in daughter (singlet RKS) determinants
  (betadecay_rt.channels, up to double excitations; no weight cutoff: the excited channel is drawn
  exactly with betadecay_rt.channels.sample_excited); continuum-like channels (a daughter virtual
  with orbital energy > 0 Eh) are excluded from the dynamics and their weight is recorded;
  stratified selection: per sample the ground channel (weight W0) and ONE excited channel
  (weight Wx), both renormalised over the non-continuum weight;
* channel states: frozen daughter orbitals; ground channel RKS (restricted=1), other channels
  broken-symmetry UKS (restricted=0);
* numerics: production settings (dt 0.05, n_e 10, tol 1e-5, RI-JK, grid response, 5 mEh drift).
``--trial`` (Phase 2.0 / F4): per sample the ground channel, the highest-weight excited channel
both frozen and MOM-relaxed, and the stratified excited channel (diagnostic set, not an ensemble).
Writes OUTDIR (campaign) and OUTDIR/strata.csv (per-sample weights, excluded continuum weight).
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
WMIN = 5e-3


def task(args):
    sysname, k, xc, trial, seed = args
    from pyscf import lib
    lib.num_threads(1)
    from betadecay_rt.channels import Channel, channel_state, channel_virtuals, decay_channels, is_ground, sample_excited
    from betadecay_rt.pair import build_pair
    d = np.load(os.path.join(ROOT, "data", "phase2", f"parent_{sysname}.npz"))
    atoms = [(str(s), tuple(x)) for s, x in zip(d["symbols"], d["X"][k])]
    pair = build_pair(atoms, int(d["decay_index"]), str(d["basis"]), unit="Bohr", decay_basis="union",
                      max_memory=1500)
    info = {}
    chs, tot, Cd, mfd = decay_channels(pair, xc, df=True, wmin=WMIN, max_memory=1500, info=info)
    nocc = int((mfd.mo_occ > 0).sum())
    cont = lambda c: any(mfd.mo_energy[a] > 0 for a in channel_virtuals(c, nocc))
    rng = np.random.default_rng([seed, k])
    cont_orbs = [a for a in range(nocc, len(mfd.mo_energy)) if mfd.mo_energy[a] > 0]
    exc, strata = sample_excited(info["strings"], info["string_w"], nocc, rng, cont_orbs=cont_orbs)
    keep = 1.0 - strata["Wcont"]
    ground = Channel(tuple(range(nocc)), tuple(range(nocc)), strata["W0"], "0|0")
    picks = [(ground, strata["W0"] / keep), (exc, strata["Wx"] / keep)]
    excl = strata["Wcont"]
    plan = [(c, w, "frozen", "strat") for c, w in picks]
    if trial:
        top = next((c for c in chs if not is_ground(c) and not cont(c)), None)
        if top is not None:
            plan += [(top, 0.0, "frozen", "top"), (top, 0.0, "mom", "top")]
    out = []
    for c, w, mode, role in plan:
        if is_ground(c):
            mo, occ, inf = Cd, mfd.mo_occ.copy(), dict(E=float(mfd.e_tot), overlap=1.0, converged=True)
            restricted = 1
        else:
            mo, occ, inf = channel_state(pair.daughter, Cd, c, xc, df=True, mode=mode, max_memory=1500)
            restricted = 0
        out.append(dict(label=c.label, w_channel=c.weight, w_stratum=w, mode=mode, role=role, mo=mo, occ=occ,
                        E=inf["E"], overlap=inf["overlap"], converged=inf["converged"], restricted=restricted))
    stratum = dict(system=sysname, k=k, w0=next((c.weight for c in chs if is_ground(c)), 0.0),
                   w_cont=excl, w_kept=sum(c.weight for c in chs), n_ch=len(chs), cov_exc2=info["cov_exc2"],
                   picked=";".join(f"{c.label}:{w:.4f}" for c, w in picks))
    return k, out, stratum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sys"); ap.add_argument("outdir")
    ap.add_argument("--k0", type=int, default=0); ap.add_argument("--ngeo", type=int, default=50)
    ap.add_argument("--xc", default="pbe0"); ap.add_argument("--t-fs", type=float, default=50.0)
    ap.add_argument("--recoil", default="sampled", choices=["sampled", "none"])
    ap.add_argument("--trial", action="store_true"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261205)
    o = ap.parse_args()
    from betadecay_rt.campaign import write_campaign
    from betadecay_rt.pair import build_pair
    from betadecay_rt.sampling import apply_decay, sample_recoil
    d = np.load(os.path.join(ROOT, "data", "phase2", f"parent_{o.sys}.npz"))
    didx = int(d["decay_index"])
    ks = list(range(o.k0, o.k0 + o.ngeo))
    prec, Te = sample_recoil(len(d["X"]), np.random.default_rng(o.seed))      # one per Wigner sample index
    if o.recoil == "none":
        prec = np.zeros_like(prec)
    jobs = [(o.sys, k, o.xc, o.trial, o.seed) for k in ks]
    with Pool(o.procs) as pool:
        res = sorted(pool.map(task, jobs, chunksize=1), key=lambda x: x[0])
    atoms0 = [(str(s), tuple(x)) for s, x in zip(d["symbols"], d["coords"])]
    md = build_pair(atoms0, didx, str(d["basis"]), unit="Bohr", decay_basis="union").masses_daughter
    syms = np.array([str(s) for s in d["symbols"]]); syms[didx] = "T"
    tag = "trial" if o.trial else f"{o.xc}"
    inits, rows, strata = [], [], []
    for k, out, st in res:
        strata.append(st)
        vel = apply_decay(d["P"][k], md, didx, p_recoil=prec[k])
        for i, c in enumerate(out):
            tid = f"{o.sys}_{tag}_{k:04d}_c{i}"
            inits.append(dict(coords=d["X"][k], vel=vel, symbols=syms, decay_index=didx, charge=0, decay_basis="union",
                              sample_index=k, recoil=prec[k], T_beta_keV=Te[k], mo_coeff=c["mo"], mo_occ=c["occ"],
                              channel=c["label"], channel_index=i, weight=c["w_stratum"], w_channel=c["w_channel"],
                              mode=c["mode"], role=c["role"], E_channel=c["E"], overlap=c["overlap"],
                              mom_fail=int(not c["converged"]), w_cont=st["w_cont"]))
            rows.append(dict(traj_id=tid, system=o.sys, basis=str(d["basis"]), xc=o.xc, df=1, dt=0.05, n_e=10,
                             t_fs=o.t_fs, method="magnus2", grid_response=1, obs_every_au=1.0, e_drift_max=5e-3,
                             tol=1e-5, restricted=c["restricted"], group=f"{o.sys}_{tag}_{c['role']}_{c['mode']}"))
    write_campaign(o.outdir, inits, rows, note=f"phase2 {o.sys} {tag} k={o.k0}..{o.k0 + o.ngeo - 1} recoil={o.recoil}")
    with open(os.path.join(o.outdir, "strata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(strata[0])); w.writeheader(); w.writerows(strata)
    print(f"{o.outdir}: {len(rows)} trajectories from {len(ks)} samples; <w0>={np.mean([s['w0'] for s in strata]):.4f} "
          f"<w_cont>={np.mean([s['w_cont'] for s in strata]):.4f} <n_ch>={np.mean([s['n_ch'] for s in strata]):.1f}")


if __name__ == "__main__":
    main()
