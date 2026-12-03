"""Server-side agent for multi-server campaigns, called by the local coordinator over a transport.

    python -m betadecay_rt.siteagent <site_root> <command> [args]

Site layout::

    <site_root>/site.json                 name + fingerprint written by ``init``
    <site_root>/campaigns/<campaign>/     an ordinary campaign directory (see betadecay_rt.campaign)
    <site_root>/xfer/                     batch tarballs in / result tarballs out

Commands (each prints exactly one line ``BDRT-JSON:{...}`` on stdout, last)::

    init [--name N]                       create the layout, record the fingerprint
    fingerprint                           environment fingerprint (sites.fingerprint)
    status [--campaign C] [--all]         worker state and per-row state (acked rows omitted w/o --all)
    append C TARBALL                      add rows + init files from a coordinator batch (idempotent)
    revoke C TID...                       take back rows that have not started (lock-protected)
    pack C OUT TID... [--with-ckpt]       tar.gz of finished trajectories + sha256 of every member
    ack C TID... [--purge-ckpt] [--rm F]  mark rows HARVESTED; delete checkpoints / tarball F made by pack
    start-worker C --slots N --threads T [--idle-exit S] [--max-wall S] [--ckpt-wall S]
    stop-worker C                         ask the worker to checkpoint and exit (STOP file)

Row states in ``status``: P pending (never started), S started (checkpoint, not running),
R running, D DONE, F FAILED, V REVOKED; a trailing ``h`` marks HARVESTED (acked).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

from . import campaign as cg

PREFIX = "BDRT-JSON:"
PACK_FILES = ("obs.h5", "DONE", "FAILED", "errors.log", "fingerprint.json", "fingerprint_changes.log",
              "fail_count")


ZPREFIX = "BDRT-JSONZ:"
OUT_MAX = 48000          # remote command stdout is capped (~64 KB on the claude transport)


def _out(obj):
    txt = json.dumps(obj, separators=(",", ":"))
    if len(txt) > OUT_MAX:   # long status tables: zlib + base64 (row ids compress ~10x)
        import base64
        import zlib
        txt = base64.b64encode(zlib.compress(txt.encode(), 9)).decode()
        sys.stdout.write(ZPREFIX + txt + "\n")
    else:
        sys.stdout.write(PREFIX + txt + "\n")
    sys.stdout.flush()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cdir_of(root, camp):
    if not camp or "/" in camp or camp.startswith("."):
        raise ValueError(f"bad campaign name {camp!r}")
    return os.path.join(root, "campaigns", camp)


@contextlib.contextmanager
def manifest_lock(cdir):
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "manifest.lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _read_manifest(cdir):
    p = os.path.join(cdir, "manifest.csv")
    if not os.path.exists(p):
        return [], []
    with open(p, newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write_manifest(cdir, fields, rows):
    p = os.path.join(cdir, "manifest.csv")
    with open(p + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    os.replace(p + ".tmp", p)


# ----------------------------------------------------------------------------- commands
def cmd_init(root, name=None):
    from .sites import fingerprint
    for d in ("campaigns", "xfer"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    fp = fingerprint()
    info = {"name": name, "created": cg._now(), "fingerprint": fp}
    p = os.path.join(root, "site.json")
    if os.path.exists(p):
        old = json.load(open(p))
        info["created"] = old.get("created", info["created"])
        info["name"] = name or old.get("name")
    with open(p + ".tmp", "w") as f:
        json.dump(info, f, indent=1)
    os.replace(p + ".tmp", p)
    return info


def row_state(td):
    if os.path.exists(os.path.join(td, "DONE")):
        st = "D"
    elif os.path.exists(os.path.join(td, "FAILED")):
        st = "F"
    elif cg.is_revoked(td):
        st = "V"
    elif os.path.exists(os.path.join(td, "lock")) and not cg.lock_stale(td):
        st = "R"
    elif os.path.exists(os.path.join(td, "ckpt.h5")) or os.path.exists(os.path.join(td, "ckpt.h5.prev")):
        st = "S"
    else:
        st = "P"
    return st + ("h" if os.path.exists(os.path.join(td, "HARVESTED")) else "")


def _progress(td):
    try:
        from . import checkpoint as ck
        cp = ck.latest(os.path.join(td, "ckpt.h5"))
        if cp is None:
            return 0, 0
        m = ck.read_meta(cp)
        return int(m.get("step", 0)), int(m.get("nsteps", 0))
    except Exception:
        return -1, -1


def cmd_status(root, campaign=None, all_rows=False):
    os.makedirs(os.path.join(root, "campaigns"), exist_ok=True)
    camps = [campaign] if campaign else sorted(os.listdir(os.path.join(root, "campaigns")))
    out = {"time": cg._now(), "unix": time.time(), "campaigns": {}}
    try:
        out["site"] = json.load(open(os.path.join(root, "site.json")))
        out["site"]["numerics_key"] = out["site"].get("fingerprint", {}).get("numerics_key")
        out["site"].pop("fingerprint", None)
    except OSError:
        out["site"] = None
    du = shutil.disk_usage(root)
    out["disk_free_gb"] = round(du.free / 2**30, 2)
    out["loadavg"] = os.getloadavg()[0]
    for camp in camps:
        cdir = cdir_of(root, camp)
        if not os.path.isdir(cdir):
            continue
        _, rows = _read_manifest(cdir)
        tab, counts = {}, {}
        for r in rows:
            tid = r["traj_id"]
            td = cg.tdir_of(cdir, tid)
            st = row_state(td)
            counts[st] = counts.get(st, 0) + 1
            if st.endswith("h") and not all_rows:
                continue
            step, n = _progress(td) if st[0] in "SR" else (0, 0)
            tab[tid] = [st, step, n]
        out["campaigns"][camp] = {"worker": cg.worker_info(cdir), "counts": counts, "rows": tab,
                                  "stop_requested": os.path.exists(os.path.join(cdir, "STOP"))}
    return out


def cmd_append(root, camp, tarball):
    """Add the rows and init files of a coordinator batch.  Idempotent; a row that was revoked here
    earlier and has not started is re-activated (REVOKED removed under its lock)."""
    cdir = cdir_of(root, camp)
    for d in ("init", "traj"):
        os.makedirs(os.path.join(cdir, d), exist_ok=True)
    res = {"added": [], "existing": [], "reactivated": [], "conflicts": []}
    with tarfile.open(tarball, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        new_fields, new_rows = [], []
        if "rows.csv" not in members:
            raise ValueError("batch has no rows.csv")
        txt = tf.extractfile(members["rows.csv"]).read().decode()
        r = csv.DictReader(io.StringIO(txt))
        new_fields, new_rows = list(r.fieldnames), list(r)
        with manifest_lock(cdir):
            fields, rows = _read_manifest(cdir)
            have = {x["traj_id"] for x in rows}
            for row in new_rows:
                tid = row["traj_id"]
                name = f"init/{tid}.npz"
                if name not in members:
                    raise ValueError(f"batch lacks {name}")
                data = tf.extractfile(members[name]).read()
                dst = os.path.join(cdir, name)
                if os.path.exists(dst):
                    if open(dst, "rb").read() != data:
                        res["conflicts"].append(tid)
                        continue
                else:
                    with open(dst + ".tmp", "wb") as f:
                        f.write(data)
                    os.replace(dst + ".tmp", dst)
                if tid in have:
                    td = cg.tdir_of(cdir, tid)
                    if cg.is_revoked(td) and cg._try_lock(td, "agent", recheck=False):
                        try:
                            if not cg.is_final(td):
                                os.remove(os.path.join(td, "REVOKED"))
                                res["reactivated"].append(tid)
                        finally:
                            cg._unlock(td)
                    else:
                        res["existing"].append(tid)
                    continue
                rows.append(row); have.add(tid); res["added"].append(tid)
            for k in new_fields:
                if k not in fields:
                    fields.append(k)
            _write_manifest(cdir, fields, rows)
    if res["added"]:
        cg.event(cdir, "rows_appended", f"n={len(res['added'])}")
    os.remove(tarball)
    return res


def cmd_revoke(root, camp, tids):
    cdir = cdir_of(root, camp)
    _, rows = _read_manifest(cdir)
    have = {r["traj_id"] for r in rows}
    res = {}
    for tid in tids:
        td = cg.tdir_of(cdir, tid)
        if tid not in have:
            res[tid] = "unknown"; continue
        if cg.is_revoked(td):
            res[tid] = "revoked"; continue
        if cg.is_final(td):
            res[tid] = "final"; continue
        if not cg._try_lock(td, "agent", recheck=False):
            res[tid] = "running"; continue
        try:
            if cg.is_final(td):
                res[tid] = "final"
            elif any(os.path.exists(os.path.join(td, f)) for f in ("ckpt.h5", "ckpt.h5.prev", "obs.h5")):
                res[tid] = "started"
            else:
                with open(os.path.join(td, "REVOKED"), "w") as f:
                    f.write(cg._now() + "\n")
                res[tid] = "revoked"
        finally:
            cg._unlock(td)
    n = sum(v == "revoked" for v in res.values())
    if n:
        cg.event(cdir, "rows_revoked", f"n={n}")
    return res


def cmd_pack(root, camp, out, tids, with_ckpt=False):
    cdir = cdir_of(root, camp)
    files = {}
    tmp = out + ".tmp"
    with tarfile.open(tmp, "w:gz") as tf:
        for tid in tids:
            td = cg.tdir_of(cdir, tid)
            if not cg.is_final(td):
                raise ValueError(f"{tid} is not DONE/FAILED")
            names = list(PACK_FILES) + (["ckpt.h5"] if with_ckpt else [])
            for fn in names:
                p = os.path.join(td, fn)
                if os.path.exists(p):
                    arc = f"{tid}/{fn}"
                    files[arc] = _sha256(p)
                    tf.add(p, arcname=arc)
        ev = os.path.join(cdir, "events.csv")
        if os.path.exists(ev):
            files["events.csv"] = _sha256(ev)
            tf.add(ev, arcname="events.csv")
    os.replace(tmp, out)
    with open(os.path.join(root, "packed.list"), "a") as f:   # ack --rm may delete only these
        f.write(os.path.realpath(out) + "\n")
    return {"out": out, "files": files, "tar_sha256": _sha256(out), "bytes": os.path.getsize(out)}


def cmd_ack(root, camp, tids, purge_ckpt=False, rm=()):
    cdir = cdir_of(root, camp)
    done = []
    for tid in tids:
        td = cg.tdir_of(cdir, tid)
        if not cg.is_final(td):
            continue
        with open(os.path.join(td, "HARVESTED"), "w") as f:
            f.write(cg._now() + "\n")
        if purge_ckpt:
            for fn in ("ckpt.h5", "ckpt.h5.prev"):
                with contextlib.suppress(FileNotFoundError):
                    os.remove(os.path.join(td, fn))
        done.append(tid)
    removed = []
    if rm:                                                # only tarballs written by ``pack``
        lst = os.path.join(root, "packed.list")
        packed = set(open(lst).read().split("\n")) - {""} if os.path.exists(lst) else set()
        for f in rm:
            rp = os.path.realpath(f)
            if rp in packed:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(rp)
                packed.discard(rp); removed.append(f)
        with open(lst + ".tmp", "w") as fh:
            fh.write("".join(x + "\n" for x in sorted(packed)))
        os.replace(lst + ".tmp", lst)
    return {"acked": done, "removed": removed}


def cmd_start_worker(root, camp, slots, threads, idle_exit=1800.0, max_wall=0.0, ckpt_wall=300.0):
    cdir = cdir_of(root, camp)
    w = cg.worker_info(cdir)
    if w.get("alive"):
        return {"started": False, "reason": "already running", "worker": w}
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(cdir, "STOP"))
    log = open(os.path.join(cdir, "worker.log"), "a")
    argv = [sys.executable, "-m", "betadecay_rt.campaign", "run", cdir, "--follow",
            "--slots", str(slots), "--threads", str(threads), "--idle-exit", str(idle_exit),
            "--max-wall", str(max_wall), "--ckpt-wall", str(ckpt_wall)]
    p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=cdir)
    for _ in range(50):                                   # wait until worker.json names it
        time.sleep(0.1)
        w = cg.worker_info(cdir)
        if w.get("alive") or p.poll() is not None:
            break
    return {"started": p.poll() is None, "pid": p.pid, "rc": p.poll(), "worker": w}


def cmd_stop_worker(root, camp):
    cdir = cdir_of(root, camp)
    open(os.path.join(cdir, "STOP"), "w").write(cg._now() + "\n")
    return {"stop_requested": True, "worker": cg.worker_info(cdir)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m betadecay_rt.siteagent")
    ap.add_argument("root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("--name")
    sub.add_parser("fingerprint")
    a = sub.add_parser("status"); a.add_argument("--campaign"); a.add_argument("--all", action="store_true")
    a = sub.add_parser("append"); a.add_argument("campaign"); a.add_argument("tarball")
    a = sub.add_parser("revoke"); a.add_argument("campaign"); a.add_argument("tids", nargs="+")
    a = sub.add_parser("pack"); a.add_argument("campaign"); a.add_argument("out")
    a.add_argument("tids", nargs="+"); a.add_argument("--with-ckpt", action="store_true")
    a = sub.add_parser("ack"); a.add_argument("campaign"); a.add_argument("tids", nargs="*")
    a.add_argument("--purge-ckpt", action="store_true"); a.add_argument("--rm", action="append", default=[])
    a = sub.add_parser("start-worker"); a.add_argument("campaign")
    a.add_argument("--slots", type=int, required=True); a.add_argument("--threads", type=int, default=1)
    a.add_argument("--idle-exit", type=float, default=1800.0); a.add_argument("--max-wall", type=float, default=0.0)
    a.add_argument("--ckpt-wall", type=float, default=300.0)
    a = sub.add_parser("stop-worker"); a.add_argument("campaign")
    o = ap.parse_args(argv)
    root = os.path.abspath(os.path.expanduser(o.root))
    try:
        if o.cmd == "init":
            r = cmd_init(root, o.name)
        elif o.cmd == "fingerprint":
            from .sites import fingerprint
            r = fingerprint()
        elif o.cmd == "status":
            r = cmd_status(root, o.campaign, o.all)
        elif o.cmd == "append":
            r = cmd_append(root, o.campaign, o.tarball)
        elif o.cmd == "revoke":
            r = cmd_revoke(root, o.campaign, o.tids)
        elif o.cmd == "pack":
            r = cmd_pack(root, o.campaign, o.out, o.tids, o.with_ckpt)
        elif o.cmd == "ack":
            r = cmd_ack(root, o.campaign, o.tids, o.purge_ckpt, o.rm)
        elif o.cmd == "start-worker":
            r = cmd_start_worker(root, o.campaign, o.slots, o.threads, o.idle_exit, o.max_wall, o.ckpt_wall)
        else:
            r = cmd_stop_worker(root, o.campaign)
    except Exception as e:                                # report, never a traceback-only exit
        _out({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    _out({"ok": True, "result": r})
    return 0


if __name__ == "__main__":
    sys.exit(main())
