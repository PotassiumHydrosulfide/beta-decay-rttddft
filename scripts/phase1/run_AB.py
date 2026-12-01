"""Phase 1 references on the 6-31G FCI model: exact coupled-channel A and FCI-Ehrenfest B.

    python scripts/phase1/run_AB.py HT|H2T+ [t_fs=10]   -> data/phase1/AB_<sys>.npz

A: split operator, dt 0.1 a.u., grid 0.4-25 Bohr (dR 0.01), mask absorber over the last 4 Bohr.
B: the 2000 shared Wigner samples (data/phase1/samples_<sys>.npz), dt 0.05 a.u.
Recoil s = -1, 0, +1 (axial, predecessor convention). Observables every 1 a.u. (A: every 10 steps;
B: every 20 steps); A densities every 10 a.u. on every 5th grid point.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt import model1d as m                    # noqa: E402
from betadecay_rt.constants import AU_PER_FS             # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
NSTATE = 6          # adiabatic populations kept


def main(name, t_fs=10.0):
    tag = name.replace("+", "p")
    t0 = time.time()
    g = m.build_grid(m.get_model(name), 0.4, 25.0, 0.01)
    smp = np.load(os.path.join(ROOT, "data", "phase1", f"samples_{tag}.npz"))
    t_end = t_fs * AU_PER_FS
    out = dict(R_grid=g.R[1:-1][::5], Ed=g.Ed[:, :NSTATE], Rfull=g.R)
    for s in (-1, 0, 1):
        a = m.propagate_A(g, t_end, dt=0.1, recoil=s, every=10)
        k = f"r{s:+d}"
        out.update({f"A_{k}_t": a["t"], f"A_{k}_meanR": a["mean_R"], f"A_{k}_Pbound": a["P_bound"],
                    f"A_{k}_absorbed": a["absorbed"], f"A_{k}_norm": a["norm"], f"A_{k}_pop": a["pop"][:, :NSTATE],
                    f"A_{k}_rho": a["rho"][::10, ::5]})
        P0 = smp["P0"] + m.recoil_wavevector(g.model, s)
        b = m.propagate_B(g, smp["R0"], P0, t_end, dt=0.05, every=20)
        out.update({f"B_{k}_t": b["t"], f"B_{k}_R": b["R"].astype(np.float32), f"B_{k}_P": b["P"].astype(np.float32),
                    f"B_{k}_pop": b["pop"][:, :, :NSTATE].astype(np.float32), f"B_{k}_dE": b["dE"].astype(np.float32)})
        print(f"{name} recoil {s:+d}: A <R>={a['mean_R'][-1]:.3f} Pbound={a['P_bound'][-1]:.3f} | "
              f"B Pbound={b['P_bound'][-1]:.3f} max|dE|={np.abs(b['dE']).max():.1e}  ({time.time() - t0:.0f} s)",
              flush=True)
    np.savez_compressed(os.path.join(ROOT, "data", "phase1", f"AB_{tag}.npz"), **out)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10.0)
