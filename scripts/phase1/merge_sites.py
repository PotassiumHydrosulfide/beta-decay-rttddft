"""Merge trajectories of one logical campaign that ran on several sites into a campaign *view*.

    python scripts/phase1/merge_sites.py <full_campaign_dir> <view_dir> <source> [<source> ...]

<full_campaign_dir> holds the complete manifest.csv and init/ (e.g. made by make_campaigns.py).
Each <source> is a directory containing <tid>/ trajectory folders (a coordinator results/ dir) or
a campaign directory with traj/<tid>/.  The view gets manifest.csv restricted to rows found DONE
(first source wins; duplicates are reported), init -> symlink, traj/<tid> -> symlink, plus
sites.csv (tid, source).  scripts/phase1/collect.py then works on the view unchanged.
"""
import csv
import os
import sys


def main(full, view, sources):
    rows = list(csv.DictReader(open(os.path.join(full, "manifest.csv"), newline="")))
    os.makedirs(os.path.join(view, "traj"), exist_ok=True)
    if not os.path.exists(os.path.join(view, "init")):
        os.symlink(os.path.abspath(os.path.join(full, "init")), os.path.join(view, "init"))
    found, dup, where = {}, [], []
    for src in sources:
        base = os.path.join(src, "traj") if os.path.isdir(os.path.join(src, "traj")) else src
        for r in rows:
            tid = r["traj_id"]
            d = os.path.join(base, tid)
            if os.path.exists(os.path.join(d, "DONE")) and os.path.exists(os.path.join(d, "obs.h5")):
                if tid in found:
                    dup.append((tid, src))
                    continue
                found[tid] = os.path.abspath(d)
                where.append((tid, src))
    keep = [r for r in rows if r["traj_id"] in found]
    for r in keep:
        link = os.path.join(view, "traj", r["traj_id"])
        if not os.path.lexists(link):
            os.symlink(found[r["traj_id"]], link)
    with open(os.path.join(view, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep)
    with open(os.path.join(view, "sites.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["traj_id", "source"]); w.writerows(where)
    print(f"rows {len(rows)}  found {len(keep)}  duplicates {len(dup)}")
    for s in sources:
        print(f"  {s}: {sum(1 for _, x in where if x == s)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
