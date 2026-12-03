"""Channel-resolved initialisation vs exact dynamics on the 1D HT / H2T+ 6-31G models.

    python scripts/phase1/analyze_cr.py <data_dir> <out_dir>

Inputs in <data_dir>: AB_<sys>.npz (exact A, plain FCI-Ehrenfest B; run_AB.py), CRB_<sys>.npz
(channel-resolved FCI-Ehrenfest; run_cr_fci.py), CR_631g.npz (channel-resolved TDHF/TDDFT
Ehrenfest; collect_cr.py), CD_631g.npz (Phase 1 plain TDHF/TDDFT Ehrenfest; collect.py),
channels.csv (KS channel weights; make_cr_campaign.py).

All ensembles are compared at T_CMP = 410 a.u. (9.92 fs, the last stored A density) with the
three-bin R distribution (R < 4 bound, 4-8 intermediate, > 8 bohr dissociating; absorbed A norm
counted as > 8), <R>(t), and P(R < 6).  Channel-resolved ensembles are weighted by the per-sample
renormalised sudden weights.  Standard errors: per-sample (cluster) bootstrap, 1000 resamples.
Outputs: cr_table.csv, cr_weights.csv, phase1_cr.png.
"""
import os
import sys

import numpy as np
import pandas as pd

FS = 0.024188843265857
T_CMP = 410.0
BINS = (4.0, 8.0)
TAGS = (("HT", "HT"), ("H2Tp", "H2T+"))
LABEL = {"exact": "A exact", "B": "FCI-Ehrenfest", "B-CR": "FCI-Ehrenfest, CR (exact channels)",
         "pbe0": "PBE0-Ehrenfest", "hf": "TDHF-Ehrenfest", "pbe0mom": "PBE0-Ehrenfest, CR (MOM)",
         "pbe0frozen": "PBE0-Ehrenfest, CR (frozen)", "hfmom": "TDHF-Ehrenfest, CR (MOM)"}


def _bins(R, w):
    return np.array([np.sum(w * (R < BINS[0])), np.sum(w * ((R >= BINS[0]) & (R <= BINS[1]))),
                     np.sum(w * (R > BINS[1]))]) / np.sum(w)


def ens_stats(t_au, R, k, wt, rng, nboot=1000):
    """R (ntraj, nt); k sample index per trajectory; wt weight (renormalised per sample)."""
    i = int(np.argmin(np.abs(t_au - T_CMP)))
    ks, inv = np.unique(k, return_inverse=True)
    meanR = (wt[:, None] * R).sum(0) / wt.sum()
    b = _bins(R[:, i], wt)
    pb6 = np.sum(wt * (R[:, i] < 6)) / wt.sum()
    # cluster bootstrap over samples
    S = np.zeros((len(ks), 4))
    np.add.at(S, inv, np.c_[wt * (R[:, i] < BINS[0]), wt * ((R[:, i] >= BINS[0]) & (R[:, i] <= BINS[1])),
                            wt * (R[:, i] > BINS[1]), wt * R[:, i]])
    W = np.bincount(inv, weights=wt)
    bs = []
    for _ in range(nboot):
        j = rng.integers(0, len(ks), len(ks))
        bs.append(S[j].sum(0) / W[j].sum())
    se = np.std(bs, axis=0)
    return dict(n_samp=len(ks), n_traj=len(k), meanR=meanR, i=i, bins=b, bins_se=se[:3], R_cmp=meanR[i],
                R_cmp_se=se[3], Pb6=pb6, t_fs=t_au * FS, Rf=R[:, i], wf=wt)


def load(d, rng):
    out = {}
    cr = np.load(os.path.join(d, "CR_631g.npz")) if os.path.exists(os.path.join(d, "CR_631g.npz")) else None
    cd = np.load(os.path.join(d, "CD_631g.npz"))
    for tag, name in TAGS:
        ab = np.load(os.path.join(d, f"AB_{tag}.npz"))
        crb = np.load(os.path.join(d, f"CRB_{tag}.npz"))
        Rg = ab["R_grid"]; dRg = Rg[1] - Rg[0]
        for s in (-1, 0, 1):
            key = f"r{s:+d}"
            # exact A: density snapshots every 10 a.u. on every 5th grid point
            tA = ab[f"A_{key}_t"]
            tr = tA[::10]
            ir = int(np.argmin(np.abs(tr - T_CMP)))
            rho = ab[f"A_{key}_rho"][ir]
            iA = int(np.argmin(np.abs(tA - tr[ir])))
            absb = ab[f"A_{key}_absorbed"][iA]
            p = np.array([rho[Rg < BINS[0]].sum(), rho[(Rg >= BINS[0]) & (Rg <= BINS[1])].sum(),
                          rho[Rg > BINS[1]].sum()]) * dRg
            p[2] += absb
            out[(name, s, "exact")] = dict(t_fs=tA * FS, meanR=ab[f"A_{key}_meanR"], bins=p / p.sum(),
                                           bins_se=np.zeros(3), R_cmp=ab[f"A_{key}_meanR"][iA], R_cmp_se=0.0,
                                           Pb6=ab[f"A_{key}_Pbound"][iA], n_samp=np.nan, n_traj=np.nan,
                                           rho=rho / (p.sum()), Rg=Rg, i=iA)
            RB = ab[f"B_{key}_R"].T.astype(float)
            out[(name, s, "B")] = ens_stats(ab[f"B_{key}_t"], RB, np.arange(RB.shape[0]), np.ones(RB.shape[0]), rng)
            RC = crb[f"{key}_R"].T.astype(float)
            out[(name, s, "B-CR")] = ens_stats(crb[f"{key}_t"], RC, crb["k"], crb["wt"], rng)
            for xc in ("pbe0", "hf"):
                g = f"{tag}_{xc}_{key}"
                if g + "_R" in cd.files:
                    R = cd[g + "_R"].astype(float)
                    out[(name, s, xc)] = ens_stats(cd[g + "_t"], R, cd[g + "_k"], np.ones(R.shape[0]), rng)
            if cr is not None:
                for v in ("pbe0mom", "pbe0frozen", "hfmom"):
                    g = f"{tag}_{v}_{key}"
                    if g + "_R" in cr.files:
                        out[(name, s, v)] = ens_stats(cr[g + "_t"], cr[g + "_R"].astype(float), cr[g + "_k"],
                                                      cr[g + "_wt"], rng)
        out[(name, "w_fci")] = crb["w_fci"]
    return out


def tables(data, d):
    rows = []
    for key, v in data.items():
        if len(key) != 3:
            continue
        name, s, meth = key
        rows.append(dict(system=name, recoil=s, method=LABEL[meth], key=meth, n_samples=v["n_samp"],
                         n_traj=v["n_traj"], R_2fs=v["meanR"][int(np.argmin(np.abs(v["t_fs"] - 2)))],
                         R_5fs=v["meanR"][int(np.argmin(np.abs(v["t_fs"] - 5)))], R_cmp=v["R_cmp"],
                         R_cmp_se=v["R_cmp_se"], P_lt4=v["bins"][0], P_4to8=v["bins"][1], P_gt8=v["bins"][2],
                         P_lt4_se=v["bins_se"][0], P_gt8_se=v["bins_se"][2], P_lt6=v["Pb6"]))
    T = pd.DataFrame(rows)
    ex = T[T.key == "exact"].set_index(["system", "recoil"])
    for c in ("R_cmp", "P_lt4", "P_gt8"):
        T[f"d{c}"] = [getattr(r, c) - ex.loc[(r.system, r.recoil), c] for r in T.itertuples()]
    order = list(LABEL)
    T["o"] = T.key.map(order.index)
    T = T.sort_values(["system", "recoil", "o"]).drop(columns="o")
    # channel weights: KS (Kohn-Sham/HF determinant expansion) vs exact FCI adiabatic
    W = []
    chp = os.path.join(d, "channels.csv")
    if os.path.exists(chp):
        ch = pd.read_csv(chp)
        ch = ch[ch["mode"] == "mom"]
        for (sysn, xc), g in ch.groupby(["system", "xc"]):
            g0 = g[g.label == "0|0"].groupby("k").weight.first()
            wf = data[(sysn, "w_fci")][g0.index.values]
            W.append(dict(system=sysn, method=xc, n_samples=len(g0), w0_KS=g0.mean(), w0_FCI=wf[:, 0].mean(),
                          n_channels_mean=g.groupby("k").size().mean(),
                          mom_fallbacks=int(g.mom_fail.sum())))
    return T, pd.DataFrame(W)


def figure(data, out):
    import matplotlib.pyplot as plt
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
        from figure_style import apply_figure_style      # optional
        apply_figure_style()
    except Exception:
        pass
    sty = {"exact": dict(c="k", lw=2.2), "B": dict(c="#2166ac", lw=1.4, ls=":"),
           "pbe0": dict(c="#b2182b", lw=1.4, ls=":"), "B-CR": dict(c="#2166ac", lw=1.6),
           "pbe0mom": dict(c="#b2182b", lw=1.6), "pbe0frozen": dict(c="#ef8a62", lw=1.4, ls="--"),
           "hfmom": dict(c="#4d9221", lw=1.4, ls="-.")}
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    for r, (tag, name) in enumerate(TAGS):
        ax = axs[r, 0]
        for m, st in sty.items():
            v = data.get((name, 0, m))
            if v is not None:
                ax.plot(v["t_fs"], v["meanR"], label=LABEL[m], **st)
        ax.set_xlim(0, 10); ax.set_xlabel("time after decay (fs)"); ax.set_ylabel(f"{name}: mean R (bohr)")
        ax = axs[r, 1]
        ex = data[(name, 0, "exact")]
        ax.fill_between(ex["Rg"], ex["rho"], color="0.8", label="A exact")
        edges = np.linspace(0, 16, 65)
        for m in ("B", "B-CR", "pbe0mom", "pbe0"):
            v = data.get((name, 0, m))
            if v is not None:
                h, _ = np.histogram(np.clip(v["Rf"], 0, 15.99), edges, weights=v["wf"] / v["wf"].sum(), density=True)
                ax.step(edges[:-1], h, where="post", color=sty[m]["c"], ls=sty[m].get("ls", "-"), lw=1.3,
                        label=LABEL[m])
        ax.set_xlim(0, 16); ax.set_xlabel("R at 9.9 fs (bohr)"); ax.set_ylabel("probability density (1/bohr)")
        ax = axs[r, 2]
        ms = [m for m in ("exact", "B", "B-CR", "pbe0", "pbe0mom", "pbe0frozen", "hfmom") if (name, 0, m) in data]
        x = np.arange(len(ms))
        bot = np.zeros(len(ms))
        for j, (lab, col) in enumerate((("R < 4", "#4393c3"), ("4-8", "#f4a582"), ("R > 8", "#d6604d"))):
            val = np.array([data[(name, 0, m)]["bins"][j] for m in ms])
            ax.bar(x, val, bottom=bot, color=col, label=lab, width=0.7)
            bot += val
        ax.set_xticks(x); ax.set_xticklabels([LABEL[m].replace(", ", "\n") for m in ms], rotation=60, ha="right",
                                             fontsize=7)
        ax.set_ylabel("fraction at 9.9 fs")
    axs[0, 0].legend(fontsize=7, loc="upper left"); axs[0, 1].legend(fontsize=7); axs[0, 2].legend(fontsize=7)
    for ax, l in zip(axs.flat, "abcdef"):
        ax.text(-0.12, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main(d, outdir):
    rng = np.random.default_rng(7)
    os.makedirs(outdir, exist_ok=True)
    data = load(d, rng)
    T, W = tables(data, d)
    T.to_csv(os.path.join(outdir, "cr_table.csv"), index=False, float_format="%.4f")
    W.to_csv(os.path.join(outdir, "cr_weights.csv"), index=False, float_format="%.4f")
    figure(data, os.path.join(outdir, "phase1_cr.png"))
    pd.set_option("display.width", 200)
    print(T[["system", "recoil", "key", "n_samples", "R_cmp", "P_lt4", "P_4to8", "P_gt8", "P_lt4_se", "dP_lt4"]]
          .to_string(index=False, float_format="%.3f"))
    print(W.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
