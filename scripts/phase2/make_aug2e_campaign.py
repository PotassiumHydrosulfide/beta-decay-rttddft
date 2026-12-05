"""Phase 2.0 / F3b: stratified channel-resolved PBE0-Ehrenfest for the 1D HT / H2T+ models in the
aug-cc-pVTZ union basis (RI-JK), to compare the bound fraction with the exact 2e FCI survival w0.

    python scripts/phase2/make_aug2e_campaign.py OUTDIR [--ngeo 50] [--procs 12]

Same 1D models, Wigner samples (k = 0..ngeo-1), numerics and 10 fs as Phase 1; no recoil.
Per sample: ground channel (RKS, weight W0) + one excited channel drawn in proportion to its weight
(frozen BS-UKS, weight 1 - W0); continuum-like channels excluded (weight recorded in strata.csv).
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SEED, WMIN = 20261206, 5e-3


def task(args):
    name, k = args
    from pyscf import lib
    lib.num_threads(1)
    from betadecay_rt import model1d as m
    from betadecay_rt.channels import channel_state, channel_virtuals, decay_channels, is_ground, stratified_pick
    from betadecay_rt.pair import build_pair
    mod = m.get_model(name)
    smp = np.load(os.path.join(ROOT, "data", "phase1", f"samples_{name.replace('+', 'p')}.npz"))
    atoms = [("H", tuple(x)) for x in mod.coords(smp["R0"][k])]
    pair = build_pair(atoms, mod.decay_index, "aug-cc-pvtz", charge=mod.charge_parent, unit="Bohr",
                      decay_basis="union", max_memory=1500)
    chs, tot, Cd, mfd = decay_channels(pair, "pbe0", df=True, wmin=WMIN, max_memory=1500)
    nocc = int((mfd.mo_occ > 0).sum())
    cont = lambda c: any(mfd.mo_energy[a] > 0 for a in channel_virtuals(c, nocc))
    picks, excl = stratified_pick(chs, np.random.default_rng([SEED, k, len(name)]), exclude=cont)
    out = []
    for c, w in picks:
        if is_ground(c):
            out.append((c.label, w, Cd, mfd.mo_occ.copy(), float(mfd.e_tot), 1))
        else:
            mo, occ, inf = channel_state(pair.daughter, Cd, c, "pbe0", df=True, mode="frozen", max_memory=1500)
            out.append((c.label, w, mo, occ, inf["E"], 0))
    st = dict(system=name, k=k, w0=next((c.weight for c in chs if is_ground(c)), 0.0), w_cont=excl,
              w_kept=sum(c.weight for c in chs), n_ch=len(chs), picked=";".join(f"{c.label}:{w:.4f}" for c, w in picks))
    return name, k, out, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("--ngeo", type=int, default=50); ap.add_argument("--procs", type=int, default=12)
    o = ap.parse_args()
    from betadecay_rt import model1d as m
    from betadecay_rt.campaign import write_campaign
    jobs = [(s, k) for s in ("HT", "H2T+") for k in range(o.ngeo)]
    with Pool(o.procs) as pool:
        res = pool.map(task, jobs, chunksize=1)
    inits, rows, strata = [], [], []
    for name, k, out, st in res:
        strata.append(st)
        mod = m.get_model(name)
        smp = np.load(os.path.join(ROOT, "data", "phase1", f"samples_{name.replace('+', 'p')}.npz"))
        syms = np.array(["H"] * len(mod.masses_d)); syms[mod.decay_index] = "T"
        tag = name.replace("+", "p")
        for i, (lab, w, mo, occ, E, restricted) in enumerate(out):
            inits.append(dict(coords=mod.coords(smp["R0"][k]), vel=(smp["P0"][k] / mod.mu_d) * mod.U, symbols=syms,
                              decay_index=mod.decay_index, charge=mod.charge_parent, decay_basis="union", U=mod.U,
                              sample_index=k, recoil=0, mo_coeff=mo, mo_occ=occ, channel=lab, channel_index=i,
                              weight=w, E_channel=E, mom_fail=0, w_cont=st["w_cont"]))
            rows.append(dict(traj_id=f"{tag}_augstrat_r+0_{k:04d}_c{i}", system=name, basis="aug-cc-pvtz", xc="pbe0",
                             df=1, dt=0.05, n_e=10, t_fs=10.0, method="magnus2", grid_response=1, obs_every_au=1.0,
                             e_drift_max=5e-3, tol=1e-5, restricted=restricted, group=f"{tag}_augstrat_r+0"))
    write_campaign(o.outdir, inits, rows, note=f"phase2.0 F3b aug stratified ngeo={o.ngeo}")
    with open(os.path.join(o.outdir, "strata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(strata[0])); w.writeheader(); w.writerows(strata)
    for s in ("HT", "H2T+"):
        S = [x for x in strata if x["system"] == s]
        print(f"{s}: {sum(r['system'] == s for r in rows)} trajectories, <w0>={np.mean([x['w0'] for x in S]):.4f} "
              f"<w_cont>={np.mean([x['w_cont'] for x in S]):.4f}")


if __name__ == "__main__":
    main()
