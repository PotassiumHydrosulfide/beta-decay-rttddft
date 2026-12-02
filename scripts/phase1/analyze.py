"""Phase 1 summary: approximation hierarchy on HT / H2T+ (1D, r fixed), table + figure.

    python scripts/phase1/analyze.py <out_dir>

Inputs (data/phase1/): AB_<sys>.npz (exact A, FCI-Ehrenfest B), FSSH_<sys>[_r<s>].npz,
CD_631g.npz (TDHF/TDDFT-Ehrenfest, 6-31G model basis = A/B basis), CD_aug.npz (aug-cc-pVTZ union
basis, RI). Observables: <R>(t) over the ensemble, bound fraction P_b = P(R < 6 bohr), and for
C/D the Löwdin charge on 3He. Times 1, 2, 5, 10 fs; 80 a.u. (= predecessor's final time).
"""
import os
import sys

import numpy as np
import pandas as pd

FS = 0.024188843265857
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
D = os.path.join(ROOT, "data", "phase1")
XC = {"hf": "TDHF", "pbe0": "PBE0", "lda": "LDA", "pbe": "PBE", "cam": "CAM-B3LYP"}
R_CUT = 6.0


def _at(t, tf):
    return int(np.argmin(np.abs(t - tf)))


def load():
    """dict[(sys, recoil, method, basis)] -> (t_fs, R (n, nt) or meanR (nt,), Pb (nt,), qHe or None)."""
    out = {}
    for tag, name in (("HT", "HT"), ("H2Tp", "H2T+")):
        ab = np.load(os.path.join(D, f"AB_{tag}.npz"))
        for s in ("r-1", "r+0", "r+1"):
            out[(name, s, "exact", "6-31G")] = (ab[f"A_{s}_t"] * FS, None, ab[f"A_{s}_meanR"], ab[f"A_{s}_Pbound"], None)
            RB = ab[f"B_{s}_R"].T
            out[(name, s, "FCI-Ehrenfest", "6-31G")] = (ab[f"B_{s}_t"] * FS, RB, RB.mean(0), (RB < R_CUT).mean(0), None)
            fp = os.path.join(D, f"FSSH_{tag}_{s}.npz")
            F = np.load(fp if os.path.exists(fp) else os.path.join(D, f"FSSH_{tag}.npz"))
            RF = F[f"F_{s}_R"].T
            out[(name, s, "FSSH", "6-31G")] = (F[f"F_{s}_t"] * FS, RF, RF.mean(0), (RF < R_CUT).mean(0), None)
        for basis, fn in (("6-31G", "CD_631g.npz"), ("aug-cc-pVTZ", "CD_aug.npz")):
            p = os.path.join(D, fn)
            if not os.path.exists(p):
                continue
            cd = np.load(p)
            for g in cd["groups"]:
                sysn, xc, s = g.split("_")
                if sysn != tag:
                    continue
                R = cd[g + "_R"]
                out[(name, s, XC[xc], basis)] = (cd[g + "_t"] * FS, R, R.mean(0), (R < R_CUT).mean(0), cd[g + "_qHe"])
    return out


def table(data):
    rows = []
    for (name, s, meth, basis), (t, R, mR, Pb, q) in data.items():
        r = dict(system=name, recoil=int(s[1:]), method=meth, basis=basis, n=np.nan if R is None else R.shape[0])
        for tf in (1, 2, 5, 10):
            r[f"R_{tf}fs"] = mR[_at(t, tf)]
        r["R_80au"] = mR[_at(t, 80 * FS)]
        if R is not None:
            se = R[:, _at(t, 80 * FS)].std(ddof=1) / np.sqrt(R.shape[0])
            r["R_80au_se"] = se
        r["Pb_5fs"], r["Pb_10fs"] = Pb[_at(t, 5)], Pb[-1]
        if q is not None:
            r["qHe_0"], r["qHe_10fs"] = q[:, 0].mean(), q[:, -1].mean()
        rows.append(r)
    order = {"exact": 0, "FSSH": 1, "FCI-Ehrenfest": 2, "TDHF": 3, "LDA": 4, "PBE": 5, "PBE0": 6, "CAM-B3LYP": 7}
    df = pd.DataFrame(rows)
    df["_o"] = df.method.map(order)
    return df.sort_values(["system", "recoil", "basis", "_o"]).drop(columns="_o").reset_index(drop=True)


def figure(data, path):
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        apply_figure_style  # noqa: F821  (provided by the figure-style kernel plugin when available)
    except NameError:
        pass
    series = [("exact", "6-31G", "exact coupled channels", "#111111", "-", 2.2),
              ("FSSH", "6-31G", "FSSH + decoherence", "#7a7a7a", "--", 1.6),
              ("FCI-Ehrenfest", "6-31G", "FCI-Ehrenfest", "#1f5fa8", "-", 1.6),
              ("TDHF", "6-31G", "TDHF-Ehrenfest", "#5aa0d8", ":", 1.6),
              ("PBE0", "6-31G", "PBE0-Ehrenfest (6-31G)", "#c4501b", "-", 1.6),
              ("PBE0", "aug-cc-pVTZ", "PBE0-Ehrenfest (aug-cc-pVTZ)", "#c4501b", "--", 1.6)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), layout="constrained")
    for i, name in enumerate(("HT", "H2T+")):
        axR, axP, axK = axes[i]
        for meth, basis, lab, col, ls, lw in series:
            key = (name, "r+0", meth, basis)
            if key not in data:
                continue
            t, R, mR, Pb, q = data[key]
            axR.plot(t, mR, color=col, ls=ls, lw=lw, label=lab)
            axP.plot(t, Pb, color=col, ls=ls, lw=lw)
        axR.set_xlim(0, 10); axP.set_xlim(0, 10); axP.set_ylim(-0.03, 1.03)
        axR.set_ylabel(f"{name}: mean R (bohr)"); axP.set_ylabel("bound fraction P(R < 6 bohr)")
        # recoil: <R>(80 a.u.) for s = -1, 0, +1
        for j, (meth, basis, lab, col, ls, lw) in enumerate(series):
            vals = [data.get((name, s, meth, basis)) for s in ("r-1", "r+0", "r+1")]
            if any(v is None for v in vals):
                continue
            y = [v[2][_at(v[0], 80 * FS)] for v in vals]
            axK.plot([-1, 0, 1], y, color=col, ls=ls, lw=lw, marker="o", ms=3)
        axK.set_xticks([-1, 0, 1], ["inward", "none", "outward"])
        axK.set_ylabel("mean R at 80 a.u. (bohr)")
        for ax in (axR, axP, axK):
            ax.margins(x=0.04)
    for ax in axes[1]:
        ax.set_xlabel("time (fs)")
    axes[1, 2].set_xlabel("3He recoil (±37.3 a.u.)")
    axes[0, 0].set_title("Mean H–He separation", loc="left")
    axes[0, 1].set_title("Bound fraction", loc="left")
    axes[0, 2].set_title("Recoil at 2 fs (80 a.u.)", loc="left")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=6)
    return fig


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    data = load()
    df = table(data)
    df.to_csv(os.path.join(out_dir, "phase1_hierarchy.csv"), index=False, float_format="%.4f")
    print(df[df.recoil == 0][["system", "method", "basis", "n", "R_2fs", "R_5fs", "R_10fs", "Pb_10fs"]].round(3).to_string(index=False))
    return data, df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "phase1"))
