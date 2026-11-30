"""Phase 0 validation figure -> docs/figures/phase0_validation.png

(a) fixed nuclei: max dipole error over 5 fs vs dt (Magnus-2, tol 1e-5), HT / HTO / CH3T
(b) Ehrenfest, 20 fs: E_tot(t) - E_tot(0)
(c) Ehrenfest HTO: O-H distance of the remaining hydrogen for several (dt, n_e)
Call apply_style(plt) before plotting if a house style is available.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
D = os.path.join(ROOT, "data", "phase0")
FS = 0.024188843265857
SYS = ["HT", "HTO", "CH3T"]
LABEL = {"HT": "HT", "HTO": "HTO", "CH3T": "CH$_3$T"}
COLORS = {"HT": "#4C72B0", "HTO": "#DD8452", "CH3T": "#55A868"}


def load_scan(s):
    rows = [l.strip().split(",") for l in open(os.path.join(D, f"dt_scan_{s}.csv"))][1:]
    rows = [r for r in rows if r[4] == "1e-05"]
    return np.array([float(r[3]) for r in rows]), np.array([float(r[8]) for r in rows])


def make(fig_path, plt):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    ax = axs[0]
    for s in SYS:
        dt, err = load_scan(s)
        ax.loglog(dt, err, "o-", color=COLORS[s], ms=3.5, lw=1.2)
        ax.text(dt[0] * 1.08, err[0], LABEL[s], color=COLORS[s], va="center", fontsize=6.5)
    g = np.array([0.05, 0.4]); ax.loglog(g, 0.004 * (g / 0.05) ** 2, ":", color="0.5", lw=1)
    ax.text(0.09, 0.004 * (0.09 / 0.05) ** 2 * 0.45, r"$\propto\Delta t^2$", color="0.4", fontsize=6.5)
    ax.set_xlabel(r"electronic time step $\Delta t$ (a.u.)"); ax.set_ylabel("max dipole error over 5 fs (a.u.)")
    ax.set_xlim(0.04, 0.6)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.4]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
    ax.set_title("Fixed nuclei: error falls as $\\Delta t^2$", loc="left")
    ax = axs[1]
    for s in SYS:
        d = np.load(os.path.join(D, f"ehr_{s}_dt0.1_ne5.npz"))
        ax.plot(d["t"] * FS, (d["E_tot"] - d["E_tot"][0]) * 1e3, color=COLORS[s], lw=1.1)
        ax.text(20.3, (d["E_tot"][-1] - d["E_tot"][0]) * 1e3, LABEL[s], color=COLORS[s], va="center", fontsize=6.5)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlabel("time after decay (fs)"); ax.set_ylabel(r"$E_{\rm tot}(t)-E_{\rm tot}(0)$ (m$E_h$)")
    ax.set_xlim(0, 23)
    ax.set_title("Ehrenfest: drift < 1 m$E_h$ in 20 fs", loc="left")
    ax = axs[2]
    runs = [("0.2", "2", "#C9C9C9"), ("0.1", "1", "#A0A0A0"), ("0.1", "5", "#6E6E6E"),
            ("0.05", "10", "#C44E52"), ("0.025", "20", "#000000")]
    for dt, ne, c in runs:
        f = os.path.join(D, f"ehr_HTO_dt{dt}_ne{ne}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f); m = d["t"] <= 414
        R = d["R"][m]; dOH = np.linalg.norm(R[:, 1] - R[:, 0], axis=1)
        ls = "--" if dt == "0.05" else "-"
        ax.plot(d["t"][m] * FS, dOH, color=c, lw=1.3, ls=ls, label=rf"$\Delta t$={dt}, $n_e$={ne}")
    ax.legend(loc="lower right", frameon=False, fontsize=6, handlelength=1.8)
    ax.set_xlabel("time after decay (fs)"); ax.set_ylabel("O–H distance in HTO (bohr)")
    ax.set_xlim(0, 10.3)
    ax.set_title("HTO O–H stretch: needs $\\Delta t\\leq$0.05 a.u.", loc="left")
    for a, l in zip(axs, "abc"):
        a.text(-0.18, 1.08, l, transform=a.transAxes, fontweight="bold", fontsize=9, va="bottom")
    fig.savefig(fig_path, dpi=300)
    return fig
