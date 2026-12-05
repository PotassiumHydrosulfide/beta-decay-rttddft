"""Phase 2.0 / F4: diagnostics of the HTO trial trajectories (channel-resolved starts, 5 fs).

    python scripts/phase2/analyze_trial.py <coord_home> <out.csv> [events_csv ...]

Per finished trajectory: channel, role (strat/top), mode (frozen/mom), RKS/UKS, nuclear steps,
Fock builds per step, max |E_tot - E_tot(0)|, wall minutes (from the site event logs), and at
t = 1, 2.5, 5 fs the He-O and He-H(nearest) distances (bohr) and the Lowdin charge on He.
"""
import csv
import datetime as dt
import os
import sys

import h5py
import numpy as np

FS = 41.341373335


def wall_minutes(event_files):
    st, out = {}, {}
    for f in event_files:
        for r in csv.reader(open(f)):
            if len(r) < 3:
                continue
            try:
                ts = dt.datetime.fromisoformat(r[0])
            except ValueError:
                continue
            tid = r[2].split()[0] if r[2] else ""
            if r[1] in ("traj_start", "traj_resume"):
                st.setdefault(tid, []).append(["run", ts])
            elif r[1] in ("traj_stop", "traj_done") and tid in st and st[tid][-1][0] == "run":
                st[tid][-1] = ["seg", (ts - st[tid][-1][1]).total_seconds() / 60]
    for tid, segs in st.items():
        out[tid] = sum(x[1] for x in segs if x[0] == "seg")
    return out


def main(home, out, events):
    wm = wall_minutes(events)
    rows = []
    for tid in sorted(os.listdir(os.path.join(home, "results"))):
        if not tid.startswith("HTO_trial"):
            continue
        rd = os.path.join(home, "results", tid)
        ini = np.load(os.path.join(home, "master", "init", f"{tid}.npz"))
        done = open(os.path.join(rd, "DONE")).read()
        nfock = int(done.split("nfock=")[1].split()[0]); steps = int(done.split("steps=")[1].split()[0])
        with h5py.File(os.path.join(rd, "obs.h5"), "r") as h:
            t, R, E, q = h["t"][()], h["R"][()], h["E_tot"][()], h["q_lowdin"][()]
        di = int(ini["decay_index"])
        heO = np.linalg.norm(R[:, di] - R[:, 0], axis=1)
        others = [i for i in range(R.shape[1]) if i not in (0, di)]
        heH = np.min([np.linalg.norm(R[:, di] - R[:, i], axis=1) for i in others], axis=0)
        row = dict(traj_id=tid, k=int(ini["sample_index"]), channel=str(ini["channel"]), role=str(ini["role"]),
                   mode=str(ini["mode"]), uks=int(np.ndim(ini["mo_occ"]) == 2), w_channel=float(ini["w_channel"]),
                   w_stratum=float(ini["weight"]), steps=steps, fock_per_step=nfock / steps,
                   max_dE=float(np.abs(E - E[0]).max()), wall_min=wm.get(tid, np.nan))
        for tf in (1.0, 2.5, 5.0):
            i = int(np.argmin(np.abs(t - tf * FS)))
            row[f"He_O_{tf}fs"] = float(heO[i]); row[f"He_H_{tf}fs"] = float(heH[i]); row[f"qHe_{tf}fs"] = float(q[i, di])
        row["He_O_0"], row["qHe_0"] = float(heO[0]), float(q[0, di])
        rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['traj_id']:20s} {r['channel']:12s} {r['role']:5s} {r['mode']:6s} UKS={r['uks']} "
              f"Fock/step={r['fock_per_step']:.1f} max|dE|={r['max_dE']:.1e} wall={r['wall_min']:.0f} min "
              f"He-O 0/2.5/5 fs={r['He_O_0']:.2f}/{r['He_O_2.5fs']:.2f}/{r['He_O_5.0fs']:.2f} qHe 5fs={r['qHe_5.0fs']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
