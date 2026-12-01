"""Phase 1: shared Wigner samples and TDHF/TDDFT-Ehrenfest campaigns for the 1D HT / H2T+ models.

    python scripts/phase1/make_campaigns.py samples                 # data/phase1/samples_<sys>.npz
    python scripts/phase1/make_campaigns.py campaign <set> <outdir>   # set: local | gcp

Samples: exact Wigner distribution of the 6-31G FCI parent vibrational ground state chi_p(R)
(model1d), seed fixed, shared by B (FCI-Ehrenfest) and C/D so that the comparison is paired:
trajectory k of every method starts from the same (R_k, P_k). Recoil s = -1/0/+1 adds the axial
predecessor kick s * 37.31 a.u. on 3He (P_R += s p mu_d / m_He3).

Sets (docs/research_plan.md, Phase 1):
  local : 6-31G model basis (H 6-31G on every centre, = A/B), HF, PBE0 (200) and LDA, PBE,
          CAM-B3LYP (100) without recoil; HF and PBE0 with recoil -/+ (100 each)
  gcp   : aug-cc-pVTZ union basis (RI), HF, PBE0, CAM-B3LYP (100) without recoil;
          PBE0 with recoil -/+ (100 each)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt import model1d as m                    # noqa: E402
from betadecay_rt.campaign import write_campaign          # noqa: E402
from betadecay_rt.sampling import wigner_1d               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
NSAMP, SEED, T_FS = 2000, 20261201, 10.0
SETS = {
    "local": dict(basis="6-31g", decay_basis="parent", df=0, runs=[
        ("hf", 0, 200), ("pbe0", 0, 200), ("lda,vwn", 0, 100), ("pbe", 0, 100), ("camb3lyp", 0, 100),
        ("hf", -1, 100), ("hf", 1, 100), ("pbe0", -1, 100), ("pbe0", 1, 100)]),
    "gcp": dict(basis="aug-cc-pvtz", decay_basis="union", df=1, runs=[
        ("hf", 0, 100), ("pbe0", 0, 100), ("camb3lyp", 0, 100), ("pbe0", -1, 100), ("pbe0", 1, 100)]),
}
TAG = {"hf": "hf", "pbe0": "pbe0", "lda,vwn": "lda", "pbe": "pbe", "camb3lyp": "cam"}


def sample_path(name):
    return os.path.join(ROOT, "data", "phase1", f"samples_{name.replace('+', 'p')}.npz")


def make_samples():
    os.makedirs(os.path.join(ROOT, "data", "phase1"), exist_ok=True)
    for name in ("HT", "H2T+"):
        g = m.build_grid(m.get_model(name), 0.4, 25.0, 0.01)
        E0, chi = m.ground_state(g.R, g.Up, g.model.mu_p)
        rng = np.random.default_rng(SEED)
        R0, P0, info = wigner_1d(g.R, chi, NSAMP, rng)
        np.savez(sample_path(name), R0=R0, P0=P0, seed=SEED, E0_parent=E0, wigner_norm=info["norm"],
                 wigner_neg=info["neg"], r_fixed=np.nan if g.model.r is None else g.model.r)
        print(name, "samples", len(R0), "<R>", R0.mean(), "neg", info["neg"])


def make_campaign(set_name, outdir):
    cfg = SETS[set_name]
    inits, rows = [], []
    for name in ("HT", "H2T+"):
        mod = m.get_model(name)
        smp = np.load(sample_path(name))
        syms = np.array(["H"] * len(mod.masses_d))
        syms[mod.decay_index] = "T"
        for xc, s, n in cfg["runs"]:
            group = f"{name.replace('+', 'p')}_{TAG[xc]}_r{s:+d}"
            for k in range(n):
                P = smp["P0"][k] + m.recoil_wavevector(mod, s)
                inits.append(dict(coords=mod.coords(smp["R0"][k]), vel=(P / mod.mu_d) * mod.U, symbols=syms,
                                  decay_index=mod.decay_index, charge=mod.charge_parent,
                                  decay_basis=cfg["decay_basis"], U=mod.U, sample_index=k, recoil=s))
                rows.append(dict(traj_id=f"{group}_{k:04d}", system=name, basis=cfg["basis"], xc=xc,
                                 df=cfg["df"], dt=0.05, n_e=10, t_fs=T_FS, method="magnus2", grid_response=1,
                                 obs_every_au=1.0, e_drift_max=5e-3, tol=1e-5, restricted=1, group=group))
    # interleave groups so that a partial run covers every method
    order = np.argsort([int(r["traj_id"][-4:]) for r in rows], kind="stable")
    write_campaign(outdir, [inits[i] for i in order], [rows[i] for i in order],
                   note=f"phase1 set={set_name} wigner seed={SEED}")
    print(outdir, len(rows), "trajectories")


if __name__ == "__main__":
    if sys.argv[1] == "samples":
        make_samples()
    else:
        make_campaign(sys.argv[2], sys.argv[3])
