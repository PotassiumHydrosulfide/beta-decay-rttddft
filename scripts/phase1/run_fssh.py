"""Phase 1 branching test: FSSH with energy-based decoherence on the 6-31G FCI model.

    python scripts/phase1/run_fssh.py HT|H2T+ [recoil ...]   -> data/phase1/FSSH_<sys>[_r<s>].npz

With explicit recoil values each one is saved to its own file (keeps every run under 1 h).

Same H(R), samples and recoil kicks as B (run_AB.py); edc = 0.1 Eh, seed 1, dt 0.05 a.u.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from betadecay_rt import model1d as m                    # noqa: E402
from betadecay_rt.constants import AU_PER_FS             # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def main(name, recoils=(-1, 0, 1), t_fs=10.0, suffix=""):
    tag = name.replace("+", "p")
    t0 = time.time()
    g = m.build_grid(m.get_model(name), 0.4, 25.0, 0.01)
    smp = np.load(os.path.join(ROOT, "data", "phase1", f"samples_{tag}.npz"))
    out = {}
    for s in recoils:
        P0 = smp["P0"] + m.recoil_wavevector(g.model, s)
        f = m.propagate_FSSH(g, smp["R0"], P0, t_fs * AU_PER_FS, dt=0.05, every=20, edc=0.1, seed=1)
        k = f"r{s:+d}"
        out.update({f"F_{k}_t": f["t"], f"F_{k}_R": f["R"].astype(np.float32), f"F_{k}_act": f["act"].astype(np.int8),
                    f"F_{k}_nhop": f["nhop"][-1], f"F_{k}_dE": f["dE"].astype(np.float32)})
        print(f"{name} recoil {s:+d}: <R>={f['mean_R'][-1]:.3f} Pbound={f['P_bound'][-1]:.3f} "
              f"act0={np.mean(f['act'][0] == 0):.3f} hops={f['nhop'][-1].mean():.3f} "
              f"max|dE|={np.abs(f['dE']).max():.1e} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(ROOT, "data", "phase1", f"FSSH_{tag}{suffix}.npz"), **out)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        for r in map(int, sys.argv[2:]):
            main(sys.argv[1], (r,), suffix=f"_r{r:+d}")
    else:
        main(sys.argv[1])
