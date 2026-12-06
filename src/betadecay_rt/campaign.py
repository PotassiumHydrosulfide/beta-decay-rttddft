"""Checkpointed Ehrenfest trajectory campaigns for preemptible (Spot) machines.

Layout of a campaign directory::

    <campaign>/manifest.csv            one row per trajectory (see MANIFEST_FIELDS)
    <campaign>/init/<traj_id>.npz      coords (Bohr, (natm,3)) and vel (a.u.) at t = 0
    <campaign>/traj/<traj_id>/ckpt.h5  latest exact checkpoint (+ ckpt.h5.prev)
    <campaign>/traj/<traj_id>/obs.h5   observables, truncated on resume to the checkpoint
    <campaign>/traj/<traj_id>/DONE | FAILED | fail_count | errors.log | lock
    <campaign>/traj/<traj_id>/REVOKED  taken back by the coordinator before it started (never run)
    <campaign>/traj/<traj_id>/HARVESTED  results copied to the coordinator (site-agent ``ack``)
    <campaign>/traj/<traj_id>/fingerprint.json  environment of the first segment (sites.fingerprint)
    <campaign>/events.csv              time, event, detail
    <campaign>/COMPLETE                written once every trajectory is DONE or FAILED (not in --follow)
    <campaign>/worker.json             pid/host/start of the running ``run`` process; heartbeat file
    <campaign>/STOP                    ask a running ``run`` to checkpoint and exit (rc 10)

Command line (``python -m betadecay_rt.campaign ...``)::

    init   <dir> --system HT --n 4 ...   build a campaign (smoke-test sampling, see init_campaign)
    run    <dir> --slots 12 --threads 1  run all trajectories with N worker processes
           [--follow --idle-exit S]      keep polling the manifest for rows appended later
           [--max-wall S]                checkpoint and stop after S seconds (resumable)
    status <dir>                         per-trajectory progress

``run`` exit codes: 0 campaign completed in this invocation, 11 it was already complete,
10 stopped by SIGTERM/SIGINT/STOP file/--max-wall (resumable), 12 follow mode idle exit, 1 error.
Multi-server use: rows are appended and revoked by ``betadecay_rt.siteagent`` on behalf of the
local coordinator ``betadecay_rt.coord``; both take the same per-trajectory O_EXCL ``lock``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import signal
import subprocess
import sys
import time
import traceback

MANIFEST_FIELDS = ["traj_id", "system", "basis", "xc", "df", "dt", "n_e", "t_fs", "method",
                   "grid_response", "obs_every_au", "e_drift_max", "tol", "restricted", "group"]
RC_COMPLETE, RC_ALREADY, RC_STOPPED, RC_ERROR, RC_IDLE = 0, 11, 10, 1, 12
MAX_FAIL = 2


# ----------------------------------------------------------------------------- bookkeeping
def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def event(cdir, name, detail=""):
    with open(os.path.join(cdir, "events.csv"), "a") as f:
        f.write(f"{_now()},{name},{str(detail).replace(',', ';')}\n")


def load_manifest(cdir):
    with open(os.path.join(cdir, "manifest.csv"), newline="") as f:
        return list(csv.DictReader(f))


def tdir_of(cdir, tid):
    return os.path.join(cdir, "traj", tid)


def _fail_count(td):
    p = os.path.join(td, "fail_count")
    return int(open(p).read().strip() or 0) if os.path.exists(p) else 0


def is_final(td):
    return os.path.exists(os.path.join(td, "DONE")) or os.path.exists(os.path.join(td, "FAILED"))


def is_revoked(td):
    return os.path.exists(os.path.join(td, "REVOKED"))


def runnable(td):
    """Not DONE, FAILED or REVOKED (a lock may still be held by a running slot)."""
    return not (is_final(td) or is_revoked(td))


def record_failure(cdir, tid, msg):
    td = tdir_of(cdir, tid)
    os.makedirs(td, exist_ok=True)
    n = _fail_count(td) + 1
    with open(os.path.join(td, "fail_count"), "w") as f:
        f.write(str(n))
    with open(os.path.join(td, "errors.log"), "a") as f:
        f.write(f"--- {_now()} failure {n}\n{msg}\n")
    if n >= MAX_FAIL:
        open(os.path.join(td, "FAILED"), "w").write(f"{n} failures, see errors.log\n")
    event(cdir, "traj_failed" if n >= MAX_FAIL else "traj_error", f"{tid} n={n}")


# ----------------------------------------------------------------------------- campaign setup
def init_campaign(cdir, system, n, *, basis=None, xc="pbe0", df=True, dt=0.05, n_e=10, t_fs=20.0,
                  method="magnus2", grid_response=True, obs_every_au=1.0, e_drift_max=5e-3, tol=1e-7,
                  temperature=300.0, displacement=0.02, seed=0):
    """Write a campaign with ``n`` trajectories of ``system``.

    Defaults dt = 0.05 a.u., n_e = 10 follow the Phase 0 time-step study (docs/research_plan.md 10.3).
    SMOKE-TEST SAMPLING ONLY: each trajectory starts from the reference geometry with Gaussian
    displacements (sigma ``displacement`` Bohr) and Maxwell-Boltzmann velocities at
    ``temperature`` (centre-of-mass motion removed). This is not the Wigner/ZPE sampling planned
    for production; production campaigns should write their own init/*.npz files.
    """
    import numpy as np

    from .pair import build_pair
    from .systems import SYSTEMS

    atoms, didx, default_basis = SYSTEMS[system]
    basis = basis or default_basis
    pair = build_pair(atoms, didx, basis)
    R0, M = pair.daughter.atom_coords(), pair.masses_parent
    kT = temperature * 3.166811563e-6
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(cdir, "init"), exist_ok=True)
    os.makedirs(os.path.join(cdir, "traj"), exist_ok=True)
    rows = []
    for k in range(n):
        tid = f"t{k:04d}"
        R = R0 + displacement * rng.standard_normal(R0.shape)
        v = rng.standard_normal(R0.shape) * np.sqrt(kT / M)[:, None]
        v -= (M[:, None] * v).sum(0) / M.sum()
        np.savez(os.path.join(cdir, "init", f"{tid}.npz"), coords=R, vel=v,
                 symbols=np.array([s for s, _ in atoms]), decay_index=didx)
        rows.append(dict(traj_id=tid, system=system, basis=basis, xc=xc, df=int(df), dt=dt, n_e=n_e,
                         t_fs=t_fs, method=method, grid_response=int(grid_response),
                         obs_every_au=obs_every_au, e_drift_max=e_drift_max, tol=tol))
    with open(os.path.join(cdir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader(); w.writerows(rows)
    event(cdir, "campaign_init", f"{system} n={n} sampling=smoke(T={temperature}K;sigma={displacement})")
    return rows


def write_campaign(cdir, inits, rows, note=""):
    """Write a campaign from explicit initial conditions (production sampling).

    ``inits``: list of dicts with coords (natm,3, Bohr), vel (natm,3, a.u.), symbols, decay_index
    and optionally charge (parent charge), decay_basis ("union"/"parent"/"daughter"), U (natm,3
    linear constraint direction, see EhrenfestRun) and any extra arrays (stored, not used).
    ``rows``: matching manifest rows (MANIFEST_FIELDS; traj_id must be unique).
    """
    import numpy as np
    if os.path.exists(os.path.join(cdir, "manifest.csv")):
        raise FileExistsError(f"{cdir} already holds a campaign")
    os.makedirs(os.path.join(cdir, "init"), exist_ok=True)
    os.makedirs(os.path.join(cdir, "traj"), exist_ok=True)
    ids = [r["traj_id"] for r in rows]
    if len(set(ids)) != len(ids) or len(rows) != len(inits):
        raise ValueError("rows/inits mismatch or duplicate traj_id")
    for r, ini in zip(rows, inits):
        np.savez(os.path.join(cdir, "init", f"{r['traj_id']}.npz"), **ini)
    with open(os.path.join(cdir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="raise", restval="")
        w.writeheader(); w.writerows(rows)
    event(cdir, "campaign_init", f"n={len(rows)} {note}")
    return rows


# ----------------------------------------------------------------------------- one trajectory
def _record_fingerprint(cdir, td, tid):
    """Write fingerprint.json at the first segment; log any change of numerics key on resume."""
    import json

    from .sites import fingerprint
    fp = fingerprint()
    path = os.path.join(td, "fingerprint.json")
    if not os.path.exists(path):
        with open(path + ".tmp", "w") as f:
            json.dump(fp, f, indent=1)
        os.replace(path + ".tmp", path)
        return
    old = json.load(open(path)).get("numerics_key")
    if old != fp["numerics_key"]:
        with open(os.path.join(td, "fingerprint_changes.log"), "a") as f:
            f.write(json.dumps(dict(time=_now(), **fp)) + "\n")
        event(cdir, "env_changed", f"{tid} {old}->{fp['numerics_key']}")


_OBS_SCALARS = ("t", "E_el", "E_kin", "E_tot", "nfock", "step")


def _observe(run):
    from .analysis import dipole, free_atom_dms, hirshfeld, lowdin_charges, mulliken_charges
    from .propagate import density_ao
    h = run.ham
    P = density_ao(h, run.st)
    o = dict(t=run.t, E_el=run.st.E, E_kin=run.kinetic(), E_tot=run.total_energy(),
             nfock=run.nfock, R=run.R.copy(), v=run.v.copy(),
             q_mulliken=mulliken_charges(h.mol, P, h.S), q_lowdin=lowdin_charges(h.mol, P, h.S, h.Xinv),
             dipole=dipole(h.mol, P))
    if getattr(h, "is_dft", False):
        # Hirshfeld charges / spin populations on the Hamiltonian's current Becke grid (free-atom
        # promolecule fixed per trajectory; phase 2 default charge analysis, research_plan 8.4)
        if getattr(h, "_hirsh_dms", None) is None:
            h._hirsh_dms = free_atom_dms(h.mol)
        q, s, ne = hirshfeld(h.mol, h.mf.grids, P, h._hirsh_dms, max_memory=min(2000, h.mf.max_memory))
        o.update(q_hirshfeld=q, s_hirshfeld=s, n_grid=ne)
    return o


def _obs_append(path, rows):
    import h5py
    import numpy as np
    if not rows:
        return
    with h5py.File(path, "a") as f:
        for key in rows[0]:
            arr = np.array([r[key] for r in rows])
            if key not in f:
                f.create_dataset(key, data=arr, maxshape=(None,) + arr.shape[1:], chunks=True)
            else:
                d = f[key]; n0 = d.shape[0]
                d.resize(n0 + len(arr), axis=0); d[n0:] = arr


def _obs_truncate(path, n):
    import h5py
    if not os.path.exists(path):
        return
    with h5py.File(path, "a") as f:
        for key in f:
            if f[key].shape[0] > n:
                f[key].resize(n, axis=0)


def _obs_count(path):
    import h5py
    if not os.path.exists(path):
        return 0
    with h5py.File(path, "r") as f:
        return f["t"].shape[0] if "t" in f else 0


def run_trajectory(cdir, row, should_stop=lambda: False, ckpt_wall_s=300.0, max_steps=None,
                   max_memory=None):
    """Run (or resume) one trajectory. Returns 'done' or 'stopped'.

    ``max_steps`` stops after that many nuclear steps in this call (testing hook); the trajectory
    is checkpointed and can be resumed.
    """
    import numpy as np

    from . import checkpoint as ck
    from .constants import AU_PER_FS
    from .ehrenfest import EhrenfestRun
    from .hamiltonian import Hamiltonian
    from .pair import build_pair
    from .propagate import state_from_mos

    max_memory = int(max_memory or os.environ.get("BDRT_MAX_MEMORY", 3000))
    tid = row["traj_id"]
    td = tdir_of(cdir, tid)
    os.makedirs(td, exist_ok=True)
    ckpath, obspath = os.path.join(td, "ckpt.h5"), os.path.join(td, "obs.h5")
    init = np.load(os.path.join(cdir, "init", f"{tid}.npz"))
    atoms = [(str(s), tuple(x)) for s, x in zip(init["symbols"], init["coords"])]
    didx = int(init["decay_index"])
    xc, df = row["xc"], bool(int(row["df"]))
    restricted = bool(int(row.get("restricted") or 1))
    charge = int(init["charge"]) if "charge" in init.files else 0
    dbasis = str(init["decay_basis"]) if "decay_basis" in init.files else "union"
    U = init["U"] if "U" in init.files else None
    dt, n_e = float(row["dt"]), int(row["n_e"])
    nsteps = int(round(float(row["t_fs"]) * AU_PER_FS / (dt * n_e)))
    every = max(1, int(round(float(row["obs_every_au"]) / (dt * n_e))))
    e_drift_max = float(row["e_drift_max"])
    pair = build_pair(atoms, didx, row["basis"], charge=charge, decay_basis=dbasis, unit="Bohr",
                      max_memory=max_memory)
    hd = Hamiltonian(pair.daughter, xc=xc, df=df, restricted=restricted, max_memory=max_memory)

    _record_fingerprint(cdir, td, tid)
    cp = ck.latest(ckpath)
    if cp is not None:
        run, meta = ck.restore(cp, hd)
        step, E0 = int(meta["step"]), float(meta["E0"])
        _obs_truncate(obspath, int(meta["n_obs"]))
        event(cdir, "traj_resume", f"{tid} step={step}/{nsteps}")
    else:
        if "mo_coeff" in init.files:
            # channel-resolved start (betadecay_rt.channels): daughter-basis MOs + occupations
            mo, occ = init["mo_coeff"], init["mo_occ"]
            if restricted != (np.ndim(occ) == 1):
                raise ValueError("init mo_occ shape does not match the manifest 'restricted' flag")
            st = state_from_mos(hd, mo, occ)
        else:
            hp = Hamiltonian(pair.parent, xc=xc, df=df, restricted=restricted, max_memory=max_memory)
            hp.mf.kernel()
            if not hp.mf.converged:
                raise RuntimeError("parent SCF did not converge")
            st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
        run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), init["vel"], pair.masses_daughter, dt,
                           n_e=n_e, grid_response=bool(int(row["grid_response"])), method=row["method"],
                           tol=float(row.get("tol") or 1e-7), U=U)
        step, E0 = 0, run.total_energy()
        if os.path.exists(obspath):
            os.remove(obspath)
        _obs_append(obspath, [dict(_observe(run), step=0)])
        ck.save(ckpath, run, step=0, n_obs=1, E0=E0, traj_id=tid, nsteps=nsteps)
        event(cdir, "traj_start", f"{tid} nsteps={nsteps}")

    buf, n_obs = [], _obs_count(obspath)
    t_ck, done_here = time.monotonic(), 0
    while step < nsteps:
        run.step()
        step += 1; done_here += 1
        if step % every == 0 or step == nsteps:
            o = dict(_observe(run), step=step)
            if abs(o["E_tot"] - E0) > e_drift_max:
                raise RuntimeError(f"energy drift {o['E_tot'] - E0:.3e} Eh > {e_drift_max} at step {step}")
            buf.append(o)
        stop = should_stop() or (max_steps is not None and done_here >= max_steps)
        if stop or step == nsteps or time.monotonic() - t_ck >= ckpt_wall_s:
            _obs_append(obspath, buf); n_obs += len(buf); buf = []
            ck.save(ckpath, run, step=step, n_obs=n_obs, E0=E0, traj_id=tid, nsteps=nsteps)
            t_ck = time.monotonic()
            if stop and step < nsteps:
                event(cdir, "traj_stop", f"{tid} step={step}/{nsteps}")
                return "stopped"
    Et = run.total_energy()
    with open(os.path.join(td, "DONE"), "w") as f:
        f.write(f"steps={nsteps} t_au={run.t:.4f} E_tot_end-start={Et - E0:.3e} nfock={run.nfock}\n")
    event(cdir, "traj_done", f"{tid} dE={Et - E0:.2e}")
    return "done"


# ----------------------------------------------------------------------------- worker processes
def _try_lock(td, slot, recheck=True):
    """Take the trajectory's O_EXCL lock.  With ``recheck`` the row must still be runnable once the
    lock is held (a revoke may have completed between the caller's check and the lock)."""
    os.makedirs(td, exist_ok=True)
    try:
        fd = os.open(os.path.join(td, "lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} slot={slot} {_now()}\n".encode()); os.close(fd)
    if recheck and not runnable(td):
        _unlock(td)
        return False
    return True


def _pid_alive(pid):
    """True if ``pid`` is a live betadecay_rt process on this machine."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return b"betadecay_rt" in open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        return True


def lock_stale(td):
    p = os.path.join(td, "lock")
    try:
        pid = int(open(p).read().split()[0])
    except (OSError, ValueError, IndexError):
        return os.path.exists(p)
    return not _pid_alive(pid)


def _unlock(td):
    try:
        os.remove(os.path.join(td, "lock"))
    except FileNotFoundError:
        pass


def slot_main(cdir, slot, ckpt_wall_s):
    stop = {"flag": False}
    def _sig(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)
    while not stop["flag"]:
        claimed = None
        for row in load_manifest(cdir):
            td = tdir_of(cdir, row["traj_id"])
            if runnable(td) and _try_lock(td, slot):
                claimed = row; break
        if claimed is None:
            return 0
        td = tdir_of(cdir, claimed["traj_id"])
        try:
            run_trajectory(cdir, claimed, should_stop=lambda: stop["flag"], ckpt_wall_s=ckpt_wall_s)
        except Exception:
            record_failure(cdir, claimed["traj_id"], traceback.format_exc())
        finally:
            _unlock(td)
    return 0


def _pending(cdir):
    return [r["traj_id"] for r in load_manifest(cdir) if runnable(tdir_of(cdir, r["traj_id"]))]


def _locked(cdir, tids):
    return sum(os.path.exists(os.path.join(tdir_of(cdir, t), "lock")) for t in tids)


def worker_info(cdir):
    """{'alive', 'pid', 'host', 'started', 'heartbeat_age_s'} of the campaign's ``run`` process."""
    import json
    import socket
    p = os.path.join(cdir, "worker.json")
    if not os.path.exists(p):
        return {"alive": False}
    try:
        w = json.load(open(p))
    except (OSError, ValueError):
        return {"alive": False}
    hb = os.path.join(cdir, "heartbeat")
    w["heartbeat_age_s"] = round(time.time() - os.path.getmtime(hb), 1) if os.path.exists(hb) else None
    w["alive"] = w.get("host") == socket.gethostname() and _pid_alive(int(w["pid"]))
    return w


def run_main(cdir, slots, threads, ckpt_wall_s, follow=False, idle_exit_s=1800.0, max_wall_s=0.0,
             poll_s=2.0):
    """Run the campaign with ``slots`` worker processes of ``threads`` threads each.

    follow: never write COMPLETE; keep polling the manifest for appended rows and exit with
    RC_IDLE after ``idle_exit_s`` seconds without runnable work (0 = never).
    max_wall_s: after this many seconds ask the slots to checkpoint and return RC_STOPPED.
    A file ``<cdir>/STOP`` has the same effect as SIGTERM.
    """
    import json
    import socket
    cdir = os.path.abspath(cdir)
    if not follow and os.path.exists(os.path.join(cdir, "COMPLETE")):
        return RC_ALREADY
    if follow and not os.path.exists(os.path.join(cdir, "manifest.csv")):
        from .siteagent import _read_manifest, _write_manifest, manifest_lock
        with manifest_lock(cdir):                         # empty campaign: wait for appended rows
            if not _read_manifest(cdir)[0]:
                _write_manifest(cdir, list(MANIFEST_FIELDS), [])
    w = worker_info(cdir)
    if w.get("alive") and int(w["pid"]) != os.getpid():
        event(cdir, "run_refused", f"worker pid {w['pid']} already running")
        return RC_ERROR
    for row in load_manifest(cdir):                      # clear locks of dead processes only
        td = tdir_of(cdir, row["traj_id"])
        if lock_stale(td):
            _unlock(td)
    stop_file, hb = os.path.join(cdir, "STOP"), os.path.join(cdir, "heartbeat")
    with open(os.path.join(cdir, "worker.json.tmp"), "w") as f:
        json.dump(dict(pid=os.getpid(), host=socket.gethostname(), started=_now(), slots=slots,
                       threads=threads, follow=bool(follow)), f)
    os.replace(os.path.join(cdir, "worker.json.tmp"), os.path.join(cdir, "worker.json"))
    event(cdir, "run_start", f"slots={slots} threads={threads} follow={int(follow)} "
                             f"pending={len(_pending(cdir))}")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PYSCF_MAX_MEMORY=os.environ.get("BDRT_MAX_MEMORY", "3000"))
    stopping = {"flag": False, "why": ""}
    procs = {}
    t0 = time.monotonic()
    idle_since = None

    def spawn(k):
        procs[k] = subprocess.Popen([sys.executable, "-m", "betadecay_rt.campaign", "slot", cdir,
                                     "--slot", str(k), "--ckpt-wall", str(ckpt_wall_s)], env=env)

    def request_stop(why):
        if not stopping["flag"]:
            stopping.update(flag=True, why=why)
            for p in procs.values():
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, lambda *_: request_stop("signal"))
    signal.signal(signal.SIGINT, lambda *_: request_stop("signal"))
    try:
        while True:
            open(hb, "w").close()
            if os.path.exists(stop_file):
                request_stop("stop_file")
            if max_wall_s and time.monotonic() - t0 >= max_wall_s:
                request_stop("max_wall")
            for k, p in list(procs.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del procs[k]
                if rc != 0 and not stopping["flag"]:       # killed (e.g. OOM) or crashed: blame its lock
                    for row in load_manifest(cdir):
                        lk = os.path.join(tdir_of(cdir, row["traj_id"]), "lock")
                        if os.path.exists(lk) and f"slot={k} " in open(lk).read():
                            record_failure(cdir, row["traj_id"], f"worker slot {k} exited with {rc}")
                            _unlock(tdir_of(cdir, row["traj_id"]))
                    event(cdir, "slot_died", f"slot={k} rc={rc}")
            if stopping["flag"]:
                if not procs:
                    break
            else:
                pend = _pending(cdir)
                free = len(pend) - _locked(cdir, pend)
                while free > 0 and len(procs) < slots:
                    spawn(min(set(range(slots)) - set(procs))); free -= 1
                if not procs and not follow:
                    break                                # done, or rows locked by a foreign process
                if not procs and not pend:
                    idle_since = idle_since or time.monotonic()
                    if idle_exit_s and time.monotonic() - idle_since >= idle_exit_s:
                        event(cdir, "run_idle_exit", f"idle {idle_exit_s:.0f}s")
                        return RC_IDLE
                elif procs:
                    idle_since = None
            time.sleep(poll_s if follow else 1.0)
        pend = _pending(cdir)
        if stopping["flag"]:
            event(cdir, "run_stopped", f"why={stopping['why']} pending={len(pend)}")
            return RC_STOPPED
        if pend:
            event(cdir, "run_incomplete", f"pending={len(pend)}")
            return RC_ERROR
        open(os.path.join(cdir, "COMPLETE"), "w").write(_now() + "\n")
        event(cdir, "campaign_complete", "")
        return RC_COMPLETE
    finally:
        for name in ("worker.json", "STOP"):
            try:
                os.remove(os.path.join(cdir, name))
            except FileNotFoundError:
                pass


def status(cdir):
    from . import checkpoint as ck
    out = []
    for row in load_manifest(cdir):
        td = tdir_of(cdir, row["traj_id"])
        cp = ck.latest(os.path.join(td, "ckpt.h5"))
        m = ck.read_meta(cp) if cp else {}
        state = "DONE" if os.path.exists(os.path.join(td, "DONE")) else \
                "FAILED" if os.path.exists(os.path.join(td, "FAILED")) else \
                "REVOKED" if is_revoked(td) else \
                "running" if os.path.exists(os.path.join(td, "lock")) else "pending"
        out.append((row["traj_id"], state, m.get("step", 0), m.get("nsteps", "?"), _fail_count(td)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m betadecay_rt.campaign")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("dir"); a.add_argument("--system", required=True)
    a.add_argument("--n", type=int, required=True); a.add_argument("--basis"); a.add_argument("--xc", default="pbe0")
    a.add_argument("--no-df", action="store_true"); a.add_argument("--dt", type=float, default=0.05)
    a.add_argument("--n-e", type=int, default=10); a.add_argument("--tol", type=float, default=1e-7); a.add_argument("--t-fs", type=float, default=20.0)
    a.add_argument("--temperature", type=float, default=300.0); a.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run"); r.add_argument("dir"); r.add_argument("--slots", type=int, default=12)
    r.add_argument("--threads", type=int, default=1); r.add_argument("--ckpt-wall", type=float, default=300.0)
    r.add_argument("--follow", action="store_true"); r.add_argument("--idle-exit", type=float, default=1800.0)
    r.add_argument("--max-wall", type=float, default=0.0)
    s = sub.add_parser("slot"); s.add_argument("dir"); s.add_argument("--slot", type=int, required=True)
    s.add_argument("--ckpt-wall", type=float, default=300.0)
    t = sub.add_parser("status"); t.add_argument("dir")
    o = ap.parse_args(argv)
    if o.cmd == "init":
        init_campaign(o.dir, o.system, o.n, basis=o.basis, xc=o.xc, df=not o.no_df, dt=o.dt, n_e=o.n_e,
                      t_fs=o.t_fs, tol=o.tol, temperature=o.temperature, seed=o.seed)
        return 0
    if o.cmd == "run":
        return run_main(o.dir, o.slots, o.threads, o.ckpt_wall, follow=o.follow, idle_exit_s=o.idle_exit,
                        max_wall_s=o.max_wall)
    if o.cmd == "slot":
        return slot_main(os.path.abspath(o.dir), o.slot, o.ckpt_wall)
    for row in status(o.dir):
        print(*row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
