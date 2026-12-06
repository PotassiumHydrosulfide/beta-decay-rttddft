"""Merge per-system phase 2 builds into ONE production campaign (Design B + 50-fs validation).

    python scripts/phase2/merge_p2_production.py OUT BUILD_DIR [BUILD_DIR ...] [--nval 10] [--val-xc pbe0]

Design B (user decision 2026-12-05/06, "B+50fs"): per Wigner sample the ground channel (RKS) runs 50 fs and
the stratified excited channel (broken-symmetry UKS, frozen) runs 20 fs; the excited channels of the first
``--nval`` PBE0 samples of every system (k = 0 .. nval-1) run to 50 fs instead (validation that the fate
decided at 20 fs does not change; their first 20 fs are the production trajectory).
Adds cost_h (reference hours = GCP slot s/step x 0.55, orbital-K code, data/phase2/fockopt_phase2_cost_orbitalK.csv)
and mem_mb per row, and writes OUT/strata_<build>.csv copies.  Rows are ordered longest first.
"""
import argparse
import csv
import os
import shutil
import sys

AU_PER_FS = 41.341373335
GCP_SPEED = 0.55
CAM = {"RKS": 1.07, "UKS": 1.09}
MEM_MB = {"HTO": 700, "CH3T": 1300, "C2H5T": 1600}
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def gcp_s_step():
    out = {}
    with open(os.path.join(ROOT, "data", "phase2", "fockopt_phase2_cost_orbitalK.csv")) as f:
        for r in csv.DictReader(f):
            if r["design"].startswith("B") and r["xc"] == "PBE0":
                out[r["system"]] = (float(r["s_step_rks"]), float(r["s_step_uks"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("builds", nargs="+")
    ap.add_argument("--nval", type=int, default=10); ap.add_argument("--val-xc", default="pbe0")
    ap.add_argument("--t-ground", type=float, default=50.0); ap.add_argument("--t-exc", type=float, default=20.0)
    ap.add_argument("--t-val", type=float, default=50.0)
    o = ap.parse_args()
    sps = gcp_s_step()
    os.makedirs(os.path.join(o.out, "init"), exist_ok=True)
    os.makedirs(os.path.join(o.out, "traj"), exist_ok=True)
    rows, fields = [], None
    for b in o.builds:
        with open(os.path.join(b, "manifest.csv")) as f:
            rd = csv.DictReader(f); fields = fields or list(rd.fieldnames)
            for r in rd:
                k = int(r["traj_id"].split("_")[-2])
                exc = r["restricted"] == "0"
                if not exc:
                    t = o.t_ground
                elif r["xc"] == o.val_xc and k < o.nval:
                    t = o.t_val; r["group"] = r["group"] + "_val50"
                else:
                    t = o.t_exc
                r["t_fs"] = f"{t:g}"
                rks, uks = sps[r["system"]]
                s = uks if exc else rks
                if r["xc"].startswith("cam"):
                    s *= CAM["UKS" if exc else "RKS"]
                nsteps = round(t * AU_PER_FS / (float(r["dt"]) * int(r["n_e"])))
                r["cost_h"] = f"{nsteps * s * GCP_SPEED / 3600:.4f}"
                r["mem_mb"] = str(MEM_MB[r["system"]])
                rows.append(r)
                shutil.copyfile(os.path.join(b, "init", r["traj_id"] + ".npz"),
                                os.path.join(o.out, "init", r["traj_id"] + ".npz"))
        shutil.copyfile(os.path.join(b, "strata.csv"), os.path.join(o.out, f"strata_{os.path.basename(b.rstrip('/'))}.csv"))
    ids = [r["traj_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate traj_id")
    rows.sort(key=lambda r: -float(r["cost_h"]))
    fields = fields + [k for k in ("cost_h", "mem_mb") if k not in fields]
    with open(os.path.join(o.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tot = sum(float(r["cost_h"]) for r in rows) / GCP_SPEED
    print(f"{o.out}: {len(rows)} rows, {sum(r['group'].endswith('_val50') for r in rows)} validation; "
          f"total {tot:.0f} GCP-slot-h")


if __name__ == "__main__":
    main()
