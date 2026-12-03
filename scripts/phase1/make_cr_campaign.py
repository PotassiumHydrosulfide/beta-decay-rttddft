"""Channel-resolved TDHF/TDDFT-Ehrenfest campaign on the 6-31G 1D models (Phase 1 follow-up).

    python scripts/phase1/make_cr_campaign.py <outdir> [--ngeo 100] [--nrec 50] [--procs 6]

For the first ``ngeo`` shared Wigner samples (data/phase1/samples_<sys>.npz, same k as the Phase 1
C/D runs) the decayed parent KS/HF determinant is expanded in daughter determinants
(betadecay_rt.channels, weight >= WMIN, up to double excitations), and one UKS/UHF Ehrenfest
trajectory per channel is written, started from the frozen or MOM-relaxed channel determinant.
Ensemble averages weight trajectory (k, c) by w_kc / sum_c w_kc.

Groups (<sys>_<xc><mode>_r<s>): pbe0 mom / pbe0 frozen / hf mom without recoil (ngeo samples), and
pbe0 mom with recoil -/+ (nrec samples).  Numerical settings as Phase 1 (dt 0.05, n_e 10,
tol 1e-5, 10 fs, model basis 6-31G on every centre).  Also writes <outdir>/channels.csv (all kept
channels per sample, with Delta-SCF diagnostics).
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt import model1d as m                    # noqa: E402
from betadecay_rt.campaign import write_campaign          # noqa: E402
from betadecay_rt.channels import channel_state, decay_channels  # noqa: E402
from betadecay_rt.pair import build_pair                  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
WMIN, T_FS, MOM_OVL_MIN = 5e-3, 10.0, 0.8
GROUPS = [("pbe0", "mom", 0, "ngeo"), ("pbe0", "frozen", 0, "ngeo"), ("hf", "mom", 0, "ngeo"),
          ("pbe0", "mom", -1, "nrec"), ("pbe0", "mom", 1, "nrec")]


def _pair(name, R0):
    mod = m.get_model(name)
    atoms = [("H", tuple(x)) for x in mod.coords(R0)]
    return mod, build_pair(atoms, mod.decay_index, "6-31g", charge=mod.charge_parent,
                           decay_basis="parent", unit="Bohr")


def task(args):
    """Channels + channel states for one (system, xc, sample k, modes)."""
    name, xc, k, R0, modes = args
    mod, pair = _pair(name, R0)
    chs, tot, Cd, _ = decay_channels(pair, xc, max_exc=2, wmin=WMIN)
    res = []
    for ci, ch in enumerate(chs):
        st = {}
        for mode in modes:
            mo, occ, info = channel_state(pair.daughter, Cd, ch, xc, mode=mode)
            if mode == "mom" and (not info["converged"] or info["overlap"] < MOM_OVL_MIN):
                mo, occ, info2 = channel_state(pair.daughter, Cd, ch, xc, mode="frozen")
                info = dict(info2, mom_fail=1, mom_overlap=info["overlap"])
            st[mode] = (mo, occ, info)
        res.append((ci, ch.label, ch.weight, st))
    return name, xc, k, tot, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("--ngeo", type=int, default=100)
    ap.add_argument("--nrec", type=int, default=50); ap.add_argument("--procs", type=int, default=6)
    o = ap.parse_args()
    nsamp = {"ngeo": o.ngeo, "nrec": o.nrec}
    smp = {n: np.load(os.path.join(ROOT, "data", "phase1", f"samples_{n.replace('+', 'p')}.npz"))
           for n in ("HT", "H2T+")}
    need = {}                                   # (name, xc, k) -> set(modes)
    for name in ("HT", "H2T+"):
        for xc, mode, s, nk in GROUPS:
            for k in range(nsamp[nk]):
                need.setdefault((name, xc, k), set()).add(mode)
    jobs = [(n, xc, k, float(smp[n]["R0"][k]), sorted(md)) for (n, xc, k), md in need.items()]
    with Pool(o.procs) as pool:
        done = {(n, xc, k): (tot, res) for n, xc, k, tot, res in pool.imap_unordered(task, jobs, chunksize=4)}

    inits, rows, chrows = [], [], []
    for (n, xc, k), (tot, res) in sorted(done.items()):
        for ci, lab, w, st in res:
            for mode, (mo, occ, info) in st.items():
                chrows.append(dict(system=n, xc=xc, k=k, mode=mode, c=ci, label=lab, weight=f"{w:.6e}",
                                   w_enum=f"{tot:.8f}", E=f"{info['E']:.8f}", overlap=f"{info['overlap']:.5f}",
                                   converged=int(info["converged"]), mom_fail=info.get("mom_fail", 0)))
    for name in ("HT", "H2T+"):
        mod = m.get_model(name)
        syms = np.array(["H"] * len(mod.masses_d)); syms[mod.decay_index] = "T"
        for xc, mode, s, nk in GROUPS:
            group = f"{name.replace('+', 'p')}_{xc}{mode}_r{s:+d}"
            for k in range(nsamp[nk]):
                tot, res = done[(name, xc, k)]
                P = smp[name]["P0"][k] + m.recoil_wavevector(mod, s)
                for ci, lab, w, st in res:
                    mo, occ, info = st[mode]
                    inits.append(dict(coords=mod.coords(smp[name]["R0"][k]), vel=(P / mod.mu_d) * mod.U,
                                      symbols=syms, decay_index=mod.decay_index, charge=mod.charge_parent,
                                      decay_basis="parent", U=mod.U, sample_index=k, recoil=s,
                                      mo_coeff=mo, mo_occ=occ, channel=lab, channel_index=ci, weight=w,
                                      w_enum=tot, E_channel=info["E"], mom_fail=info.get("mom_fail", 0)))
                    rows.append(dict(traj_id=f"{group}_{k:04d}_c{ci}", system=name, basis="6-31g", xc=xc, df=0,
                                     dt=0.05, n_e=10, t_fs=T_FS, method="magnus2", grid_response=1,
                                     obs_every_au=1.0, e_drift_max=5e-3, tol=1e-5, restricted=0, group=group))
    order = np.argsort([int(r["traj_id"].split("_")[-2]) for r in rows], kind="stable")
    write_campaign(o.outdir, [inits[i] for i in order], [rows[i] for i in order],
                   note=f"phase1 channel-resolved ngeo={o.ngeo} nrec={o.nrec} wmin={WMIN}")
    with open(os.path.join(o.outdir, "channels.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(chrows[0])); wr.writeheader(); wr.writerows(chrows)
    nfail = sum(int(r["mom_fail"]) for r in chrows)
    print(f"{o.outdir}: {len(rows)} trajectories, {len(chrows)} channel states, mom fallbacks {nfail}")
    for g in sorted({r["group"] for r in rows}):
        print(f"  {g:22s} {sum(r['group'] == g for r in rows)}")


if __name__ == "__main__":
    main()
