"""Channel-resolved FCI-Ehrenfest (B-CR) on the 6-31G 1D model: the ceiling of channel-resolved
initialisation when the channels are the exact daughter adiabatic states.

    python scripts/phase1/run_cr_fci.py HT|H2T+ [--recoil -1 0 1] [--nsamp N] [--wmin W] [--suffix S]
        -> data/phase1/CRB_<sys><S>.npz

Per shared Wigner sample k (data/phase1/samples_<sys>.npz) and daughter adiabatic state j with
sudden weight w_kj = |W_j(R0_k) . c_p(R0_k)|^2 >= WMIN, one FCI-Ehrenfest trajectory starts with
c = W_j(R0_k) (same H(R), dt, recoil kick and output stride as B in run_AB.py).  Ensemble averages
use the weights w_kj renormalised per sample.  Also stored: the full FCI weight matrix w (n_samp,
n_states) for comparison with the Kohn-Sham determinant weights of make_cr_campaign.py.
"""
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt import model1d as m                    # noqa: E402
from betadecay_rt.constants import AU_PER_FS             # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
WMIN = 1e-4


def main(name, recoils=(-1, 0, 1), t_fs=10.0, nsamp=None, wmin=WMIN, suffix=""):
    tag = name.replace("+", "p")
    t0 = time.time()
    g = m.build_grid(m.get_model(name), 0.4, 25.0, 0.01)
    smp = np.load(os.path.join(ROOT, "data", "phase1", f"samples_{tag}.npz"))
    R0 = smp["R0"][:nsamp]
    cp = CubicSpline(g.R, g.cp, axis=0)(R0)
    cp /= np.linalg.norm(cp, axis=1)[:, None]
    _, W = np.linalg.eigh(g.spline()(R0))                    # (ns, n, n) columns = adiabatic states
    w = np.einsum("kij,ki->kj", W, cp) ** 2                   # (ns, n)
    kk, jj = np.nonzero(w >= wmin)
    wt = w[kk, jj] / np.bincount(kk, weights=w[kk, jj], minlength=len(R0))[kk]
    c0 = W[kk, :, jj]
    out = dict(w_fci=w, k=kk, j=jj, wt=wt, R0=R0, wmin=wmin)
    print(f"{name}: {len(kk)} channel trajectories, <w0>={w[:, 0].mean():.4f} kept={w[kk, jj].sum() / len(R0):.6f}",
          flush=True)
    for s in recoils:
        P0 = smp["P0"][kk] + m.recoil_wavevector(g.model, s)
        b = m.propagate_B(g, R0[kk], P0, t_fs * AU_PER_FS, dt=0.05, every=20, c0=c0)
        key = f"r{s:+d}"
        out.update({f"{key}_t": b["t"], f"{key}_R": b["R"].astype(np.float32),
                    f"{key}_pop": b["pop"][:, :, :4].astype(np.float16), f"{key}_dE": np.abs(b["dE"]).max(0)})
        Rf = b["R"][-1]
        frac = [np.sum(wt * (Rf < 4)) / len(R0), np.sum(wt * ((Rf >= 4) & (Rf <= 8))) / len(R0),
                np.sum(wt * (Rf > 8)) / len(R0)]
        print(f"{name} recoil {s:+d}: <R>10fs={np.sum(wt * Rf) / len(R0):.3f} bins={np.round(frac, 3)} "
              f"max|dE|={np.abs(b['dE']).max():.1e} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(ROOT, "data", "phase1", f"CRB_{tag}{suffix}.npz"), **out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("system"); ap.add_argument("--recoil", type=int, nargs="+", default=[-1, 0, 1])
    ap.add_argument("--nsamp", type=int); ap.add_argument("--wmin", type=float, default=WMIN)
    ap.add_argument("--suffix", default="")
    o = ap.parse_args()
    main(o.system, tuple(o.recoil), nsamp=o.nsamp, wmin=o.wmin, suffix=o.suffix)
