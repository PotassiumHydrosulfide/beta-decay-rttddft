"""Site throughput benchmark: N concurrent 1-thread Ehrenfest processes for a fixed wall budget.

    python scripts/site/throughput.py [--procs N] [--systems HTO,C2H5T] [--minutes 11] [--json out.json]

Production step settings (research_plan section 4, as in prof_step.py): PBE0, RI-JK, dt_e 0.05,
n_e 10, tol 1e-5, grid response.  Systems are assigned round-robin to the processes, which all run
at the same time (a fully loaded machine, the condition a site's ``slots`` run in).  Each process
does its SCF/initialisation, then steps until the budget is used, and reports seconds per nuclear
step.  ``speed`` for sites.toml = reference s/step / site s/step, per system (geometric mean),
where the reference is this script on the local machine under the same full-load condition.

Total wall time is about the budget plus setup (C2H5T cc-pVTZ SCF ~1 min); default 11 min of
stepping gives a ~13-15 min run.  Last stdout line: BDRT-JSON:{...}.
"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _systems():
    import numpy as np

    from betadecay_rt.systems import SYSTEMS as S0

    def ethane():
        cc, ch, ang = 1.531, 1.094, np.deg2rad(111.2)
        at = [("C", (0, 0, cc / 2)), ("C", (0, 0, -cc / 2))]
        for sgn, off in ((1, 0.0), (-1, np.pi / 3)):
            for k in range(3):
                ph = off + 2 * np.pi * k / 3
                z = sgn * (cc / 2 - ch * np.cos(ang))
                at.append(("H", (ch * np.sin(ang) * np.cos(ph), ch * np.sin(ang) * np.sin(ph), z)))
        return at
    return {"HTO": (S0["HTO"][0], 2, "aug-cc-pvtz"), "CH3T": (S0["CH3T"][0], 4, "aug-cc-pvtz"),
            "C2H5T": (ethane(), 7, "cc-pvtz"), "CuT": ([("Cu", (0, 0, 0)), ("H", (0, 0, 1.463))], 1, "def2-tzvp")}


def child(sysname, seconds):
    import numpy as np

    from betadecay_rt import EhrenfestRun, Hamiltonian, build_pair, state_from_mos
    atoms, didx, basis = _systems()[sysname]
    pair = build_pair(atoms, didx, basis)
    t0 = time.perf_counter()
    hp = Hamiltonian(pair.parent, xc="pbe0", df=True, max_memory=3000); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc="pbe0", df=True, max_memory=3000)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    v0 = 1e-4 * np.random.default_rng(1).standard_normal((pair.daughter.natm, 3))
    run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), v0, pair.masses_daughter, 0.05, n_e=10,
                       grid_response=True, tol=1e-5)
    t_setup = time.perf_counter() - t0
    times, nf0 = [], run.nfock
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end or len(times) < 2:
        t1 = time.perf_counter(); run.step(); times.append(time.perf_counter() - t1)
    body = times[1:] if len(times) > 2 else times          # first step includes warm-up
    print(json.dumps(dict(system=sysname, nao=pair.daughter.nao, steps=len(times), t_setup=round(t_setup, 2),
                          s_per_step=statistics.mean(body), s_per_step_median=statistics.median(body),
                          nfock_per_step=(run.nfock - nf0) / len(times),
                          maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--systems", default="HTO,C2H5T")
    ap.add_argument("--minutes", type=float, default=11.0)
    ap.add_argument("--json")
    ap.add_argument("--child"); ap.add_argument("--seconds", type=float)
    o = ap.parse_args()
    if o.child:
        child(o.child, o.seconds); return 0
    from betadecay_rt.sites import fingerprint
    systems = o.systems.split(",")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHON" "PATH"] = os.path.join(ROOT, "src")
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, __file__, "--child", systems[k % len(systems)],
                               "--seconds", str(o.minutes * 60)], env=env, stdout=subprocess.PIPE, text=True)
             for k in range(o.procs)]
    rows = []
    for p in procs:
        out, _ = p.communicate()
        line = [ln for ln in out.splitlines() if ln.startswith("{")]
        rows.append(json.loads(line[-1]) if line else {"error": f"rc={p.returncode}"})
    per = {}
    for s in systems:
        r = [x for x in rows if x.get("system") == s]
        if r:
            per[s] = dict(n_procs=len(r), s_per_step=statistics.mean(x["s_per_step"] for x in r),
                          spread=(max(x["s_per_step"] for x in r) / min(x["s_per_step"] for x in r)),
                          steps=sum(x["steps"] for x in r), nao=r[0]["nao"],
                          maxrss_mb=max(x["maxrss_mb"] for x in r), t_setup=max(x["t_setup"] for x in r))
    fp = fingerprint()
    res = dict(procs=o.procs, minutes=o.minutes, wall_s=round(time.time() - t0, 1), per_system=per, rows=rows,
               arch=fp["arch"], cpu=fp["cpu_model"], blas_core=fp["blas_core"], numerics_key=fp["numerics_key"])
    if o.json:
        json.dump(res, open(o.json, "w"), indent=1)
    for s, v in per.items():
        print(f"{s:6s} nao={v['nao']:4d} procs={v['n_procs']} {v['s_per_step']:.3f} s/step "
              f"(spread {v['spread']:.2f}x, rss {v['maxrss_mb']:.0f} MB, setup {v['t_setup']:.0f} s)")
    print("BDRT-JSON:" + json.dumps({"ok": True, "result": {k: v for k, v in res.items() if k != "rows"}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
