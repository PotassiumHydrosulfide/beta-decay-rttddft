"""Local coordinator: one master campaign spread over heterogeneous servers ("sites").

The coordinator runs wherever you are (your PC, or a Claude Science session) and needs only the
Python standard library.  Sites need SSH and a project checkout; they never talk to each other or
to a shared store.  The coordinator keeps the master manifest and the assignment ledger, pushes
batches of rows to each site, and pulls finished trajectories back.

Home directory::

    <home>/sites.toml               site profiles (betadecay_rt.sites) + optional [coordinator] table
    <home>/master/manifest.csv      all trajectories (campaign MANIFEST_FIELDS + cost_h, mem_mb)
    <home>/master/init/<tid>.npz    initial conditions (generated once, centrally)
    <home>/ledger.csv               cache of who owns what; ``rebuild`` regenerates it from the sites
    <home>/sites_state.csv          last contact, numerics key, worker state per site
    <home>/results/<tid>/           harvested files + HARVEST.json (site, sha256, numerics key)
    <home>/results/_dup/<site>/<tid>/  a second finished copy of a trajectory (cross-site twin)
    <home>/events.csv               coordinator actions

Policy (docs/research_plan.md, multi-site rules):
* a trajectory runs to completion on ONE site (no cross-architecture continuation); only rows that
  have not started are ever moved, via the server-side lock in ``siteagent revoke``;
* each site gets work until its queue holds ``buffer_h`` wall hours, longest trajectories first,
  each to the site where it is projected to finish earliest; rows over ``mem_per_slot_mb`` are
  never sent to a site;
* queued rows beyond ``trim_factor * buffer_h`` are taken back; a site that has been unreachable
  for ``dead_after_h`` loses its unstarted rows; ``abandon=[site]`` also gives up started rows
  (they restart from t = 0 elsewhere);
* a site whose queue is nearly empty takes unstarted rows from the tail of another site's queue when
  that makes them finish at least ``move_gain_h`` hours earlier.

The coordinator is not a daemon: run ``sync`` periodically (cron on a PC, or by hand).  Between
syncs every site works through its buffer on its own.

CLI::

    python -m betadecay_rt.coord new     <home> --from <campaign_dir> [--costs costs.csv] [--campaign NAME]
    python -m betadecay_rt.coord sync    <home> [--dry-run] [--no-harvest] [--abandon SITE]
    python -m betadecay_rt.coord status  <home> [--refresh]
    python -m betadecay_rt.coord rebuild <home>
    python -m betadecay_rt.coord init-sites <home>      run ``siteagent init`` on every site
    python -m betadecay_rt.coord worker  <home> <site> start|stop

From a Claude Science control-plane kernel (``claude`` transport)::

    import sys; sys.path.insert(0, "<repo>/src")
    from betadecay_rt.coord import Coordinator
    Coordinator("<home>", compute_factory=host.compute.create).sync()
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time

from .sites import load_sites
from .transport import TransportError, make_transport

AU_PER_FS = 41.341373335
PREFIX = "BDRT-JSON:"
HARVEST_BATCH = 150        # trajectories per pack/transfer
ZPREFIX = "BDRT-JSONZ:"   # zlib + base64 reply (siteagent._out, long status tables)
LEDGER_FIELDS = ["traj_id", "site", "state", "step", "nsteps", "cost_h", "mem_mb", "updated", "note"]
SITE_FIELDS = ["site", "reachable", "last_ok", "last_try", "numerics_key", "worker_alive",
               "heartbeat_age_s", "disk_free_gb", "error"]
CODE_STATE = {"P": "queued", "S": "started", "R": "running", "D": "done", "F": "failed", "V": "revoked"}
ACTIVE = ("queued", "started", "running", "done", "failed")
RANK = {"done": 5, "running": 4, "started": 3, "failed": 2, "queued": 1}
COORD_DEFAULTS = dict(campaign=None, trim_factor=1.5, move_gain_h=2.0, hungry_frac=0.5, max_moves=50,
                      harvest_ckpt=False, purge_ckpt=True, batch_max=500)


class AgentError(RuntimeError):
    pass


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path):
    if not os.path.exists(path):
        return [], []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write_csv(path, fields, rows):
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)


# ----------------------------------------------------------------------------- master campaign
def _cost_table(path):
    if not path:
        return []
    _, rows = _read_csv(path)
    return rows


def _lookup_cost(table, row):
    """costs.csv columns: system, basis, xc, s_per_step [, mem_mb]; '*' matches anything."""
    def m(pat, val):
        return pat in ("*", "") or pat.lower() == str(val).lower()
    for c in table:
        if m(c.get("system", "*"), row["system"]) and m(c.get("basis", "*"), row["basis"]) \
                and m(c.get("xc", "*"), row["xc"]):
            return float(c["s_per_step"]), float(c.get("mem_mb") or 0)
    return None, 0.0


def nsteps_of(row):
    return int(round(float(row["t_fs"]) * AU_PER_FS / (float(row["dt"]) * int(row["n_e"]))))


def new_master(home, src_campaign, costs=None, campaign=None):
    """Create (or extend) ``<home>/master`` from an initialised campaign directory.

    Adds ``cost_h`` (reference wall hours) and ``mem_mb`` from ``costs`` unless the source already
    has them.  Existing traj_ids must have identical init files; new ones are appended.
    """
    mdir = os.path.join(home, "master")
    os.makedirs(os.path.join(mdir, "init"), exist_ok=True)
    sfields, srows = _read_csv(os.path.join(src_campaign, "manifest.csv"))
    if not srows:
        raise ValueError(f"{src_campaign} has no manifest rows")
    table = _cost_table(costs)
    fields, rows = _read_csv(os.path.join(mdir, "manifest.csv"))
    fields = fields or list(sfields)
    for k in ("cost_h", "mem_mb"):
        if k not in fields:
            fields.append(k)
    have = {r["traj_id"] for r in rows}
    added, missing_cost = 0, 0
    for r in srows:
        tid = r["traj_id"]
        src = os.path.join(src_campaign, "init", f"{tid}.npz")
        dst = os.path.join(mdir, "init", f"{tid}.npz")
        if tid in have:
            if _sha256(src) != _sha256(dst):
                raise ValueError(f"{tid}: init file differs from the master copy")
            continue
        if not r.get("cost_h"):
            sps, mem = _lookup_cost(table, r)
            if sps is None:
                missing_cost += 1
                r["cost_h"] = "1.0"
            else:
                r["cost_h"] = f"{nsteps_of(r) * sps / 3600:.4f}"
            r["mem_mb"] = r.get("mem_mb") or f"{mem:.0f}"
        shutil.copyfile(src, dst)
        rows.append(r); have.add(tid); added += 1
    for k in sfields:
        if k not in fields:
            fields.append(k)
    _write_csv(os.path.join(mdir, "manifest.csv"), fields, rows)
    if campaign:
        with open(os.path.join(home, "campaign_name"), "w") as f:
            f.write(campaign + "\n")
    return {"added": added, "total": len(rows), "cost_defaulted": missing_cost}


# ----------------------------------------------------------------------------- coordinator
class Coordinator:
    def __init__(self, home, sites=None, compute_factory=None, transports=None, log=print):
        self.home = os.path.abspath(home)
        self.log = log
        self.cfg = dict(COORD_DEFAULTS)
        if sites is None:
            sites = load_sites(os.path.join(self.home, "sites.toml"))
            import tomllib
            with open(os.path.join(self.home, "sites.toml"), "rb") as f:
                self.cfg.update(tomllib.load(f).get("coordinator", {}))
        self.sites = sites
        self.compute_factory = compute_factory
        self._transports = dict(transports or {})
        name_file = os.path.join(self.home, "campaign_name")
        self.campaign = self.cfg["campaign"] or (open(name_file).read().strip()
                                                 if os.path.exists(name_file)
                                                 else os.path.basename(self.home.rstrip("/")))
        self.mfields, mrows = _read_csv(os.path.join(self.home, "master", "manifest.csv"))
        self.master = {r["traj_id"]: r for r in mrows}
        self.order = [r["traj_id"] for r in mrows]
        for d in ("results", "xfer"):
            os.makedirs(os.path.join(self.home, d), exist_ok=True)

    # ---------------------------------------------------------------- plumbing
    def transport(self, name):
        if name not in self._transports:
            self._transports[name] = make_transport(self.sites[name], self.compute_factory)
        return self._transports[name]

    def agent(self, name, *args, timeout=120):
        site = self.sites[name]
        r = self.transport(name).run(site.agent_cmd(*args), timeout=timeout)
        line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith((PREFIX, ZPREFIX))), None)
        if line is None:
            raise AgentError(f"{name} {args[0]}: no agent reply (rc={r.rc}): {(r.stderr or r.stdout)[-500:]}")
        try:
            if line.startswith(ZPREFIX):
                import base64
                import zlib
                msg = json.loads(zlib.decompress(base64.b64decode(line[len(ZPREFIX):])).decode())
            else:
                msg = json.loads(line[len(PREFIX):])
        except (ValueError, __import__("zlib").error) as e:   # truncated reply (base64, JSON, zlib)
            raise AgentError(f"{name} {args[0]}: unreadable agent reply ({len(line)} chars): {e}") from e
        if not msg.get("ok"):
            raise AgentError(f"{name} {args[0]}: {msg.get('error')}")
        return msg["result"]

    def event(self, name, detail=""):
        with open(os.path.join(self.home, "events.csv"), "a") as f:
            f.write(f"{_now()},{name},{str(detail).replace(',', ';')}\n")

    @contextlib.contextmanager
    def locked(self):
        p = os.path.join(self.home, "coord.lock")
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                try:
                    pid = int(open(p).read().split()[0])
                    os.kill(pid, 0)
                    raise RuntimeError(f"another coordinator (pid {pid}) holds {p}")
                except (ProcessLookupError, ValueError, IndexError):
                    os.remove(p)                          # stale
        else:
            raise RuntimeError(f"could not take {p}")
        os.write(fd, f"{os.getpid()} {_now()}\n".encode()); os.close(fd)
        try:
            yield
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove(p)

    # ---------------------------------------------------------------- persistent state
    def load_ledger(self):
        _, rows = _read_csv(os.path.join(self.home, "ledger.csv"))
        led = {r["traj_id"]: r for r in rows if r["traj_id"] in self.master}
        for tid in self.order:
            if tid not in led:
                m = self.master[tid]
                led[tid] = dict(traj_id=tid, site="", state="unassigned", step=0, nsteps=nsteps_of(m),
                                cost_h=m.get("cost_h") or 1.0, mem_mb=m.get("mem_mb") or 0,
                                updated=_now(), note="")
            if os.path.exists(os.path.join(self.home, "results", tid, "HARVEST.json")):
                led[tid]["state"] = "harvested"
        return led

    def save_ledger(self, led):
        _write_csv(os.path.join(self.home, "ledger.csv"), LEDGER_FIELDS, [led[t] for t in self.order])

    def load_site_state(self):
        _, rows = _read_csv(os.path.join(self.home, "sites_state.csv"))
        st = {r["site"]: r for r in rows}
        for n in self.sites:
            st.setdefault(n, dict(site=n, reachable="", last_ok="", last_try="", numerics_key="",
                                  worker_alive="", heartbeat_age_s="", disk_free_gb="", error=""))
        return st

    def save_site_state(self, st):
        _write_csv(os.path.join(self.home, "sites_state.csv"), SITE_FIELDS, [st[n] for n in self.sites])

    # ---------------------------------------------------------------- steps
    def poll(self, sstate):
        """Query every site; returns {site: campaign status dict} for reachable sites."""
        out = {}
        for name in self.sites:
            ss = sstate[name]
            ss["last_try"] = str(time.time())
            try:
                st = self.agent(name, "status", "--campaign", self.campaign)
            except (TransportError, AgentError) as e:
                ss.update(reachable="0", error=str(e)[:300])
                self.log(f"[{name}] unreachable: {str(e)[:200]}")
                continue
            camp = st["campaigns"].get(self.campaign, {"worker": {"alive": False}, "counts": {}, "rows": {}})
            out[name] = camp
            w = camp["worker"]
            ss.update(reachable="1", last_ok=str(st["unix"]), error="",
                      numerics_key=(st.get("site") or {}).get("numerics_key") or "",
                      worker_alive=str(int(bool(w.get("alive")))),
                      heartbeat_age_s=str(w.get("heartbeat_age_s") or ""),
                      disk_free_gb=str(st.get("disk_free_gb")))
        return out

    def reconcile(self, led, status):
        """Make the ledger agree with what reachable sites report.  Returns (revokes, dups)."""
        seen = {}
        for name, camp in status.items():
            for tid, (code, step, n) in camp["rows"].items():
                if tid in led:
                    seen.setdefault(tid, []).append((name, code, step, n))
        revokes, dups = {}, []
        for tid in self.order:
            L = led[tid]
            copies = [(s, CODE_STATE[c[0]], c.endswith("h"), st, n) for s, c, st, n in seen.get(tid, [])]
            active = [c for c in copies if c[1] in ACTIVE]
            owner = L["site"]
            if L["state"] == "harvested":
                for s, state, acked, *_ in active:
                    if s != owner and state == "queued":
                        revokes.setdefault(s, []).append(tid)
                    elif s != owner and state in ("done", "failed") and not acked:
                        dups.append((s, tid))
                continue
            mine = [c for c in active if c[0] == owner]
            if owner and owner not in status:             # unreachable owner: keep, but no new copies
                mine = None
            elif not mine:
                if owner and L["state"] not in ("unassigned",):
                    self.log(f"[{owner}] {tid}: not active there any more -> unassigned")
                owner = ""
                banned = {L["note"].split(":", 1)[1]} if L["note"].startswith("abandoned:") else set()
                adopt = [c for c in active if c[0] not in banned]
                if adopt:                                 # adopt the most advanced copy
                    best = max(adopt, key=lambda c: RANK[c[1]])
                    owner, mine = best[0], [best]
            if mine:
                s, state, acked, step, n = mine[0]
                L.update(state=state, step=step or L["step"], nsteps=n or L["nsteps"])
            elif owner == "":
                L.update(state="unassigned", step=0)
            L["site"] = owner
            for s, state, acked, *_ in active:
                if s == owner:
                    continue
                if state == "queued":
                    revokes.setdefault(s, []).append(tid)
                elif state in ("done", "failed") and not acked:
                    dups.append((s, tid))
            L["updated"] = _now()
        return revokes, dups

    def harvest(self, name, tids, led, dup=False):
        if not tids:
            return []
        site = self.sites[name]
        stamp = f"{int(time.time() * 1000)}"
        remote = f"{site.xfer}/h_{self.campaign}_{stamp}.tar.gz"
        args = ["pack", self.campaign, remote, *tids] + (["--with-ckpt"] if self.cfg["harvest_ckpt"] else [])
        info = self.agent(name, *args, timeout=600)
        local = os.path.join(self.home, "xfer", os.path.basename(remote))
        tmp = local + ".d"
        try:
            self.transport(name).get(remote, local)
            if _sha256(local) != info["tar_sha256"]:
                raise AgentError(f"{name}: harvest tarball checksum mismatch ({local})")
            shutil.rmtree(tmp, ignore_errors=True)
            with tarfile.open(local, "r:gz") as tf:
                tf.extractall(tmp, filter="data")
            for arc, sha in info["files"].items():
                if _sha256(os.path.join(tmp, arc)) != sha:
                    raise AgentError(f"{name}: checksum mismatch for {arc}")
        except Exception:                                 # leave nothing behind; retried next sync
            shutil.rmtree(tmp, ignore_errors=True)
            with contextlib.suppress(FileNotFoundError):
                os.remove(local)
            with contextlib.suppress(TransportError, AgentError):
                self.agent(name, "ack", self.campaign, "--rm", remote)
            raise
        base = os.path.join(self.home, "results", "_dup", name) if dup else os.path.join(self.home, "results")
        got = []
        for tid in tids:
            src = os.path.join(tmp, tid)
            if not os.path.isdir(src):
                continue
            fp = {}
            with contextlib.suppress(OSError, ValueError):
                fp = json.load(open(os.path.join(src, "fingerprint.json")))
            meta = dict(site=name, campaign=self.campaign, time=_now(),
                        numerics_key=fp.get("numerics_key"), arch=fp.get("arch"),
                        final="DONE" if os.path.exists(os.path.join(src, "DONE")) else "FAILED",
                        files={k.split("/", 1)[1]: v for k, v in info["files"].items()
                               if k.startswith(tid + "/")})
            with open(os.path.join(src, "HARVEST.json"), "w") as f:
                json.dump(meta, f, indent=1)
            dst = os.path.join(base, tid)
            os.makedirs(base, exist_ok=True)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            os.replace(src, dst)
            got.append(tid)
        if os.path.exists(os.path.join(tmp, "events.csv")):     # latest copy of the site's event log
            shutil.copyfile(os.path.join(tmp, "events.csv"), os.path.join(self.home, "xfer", f"events_{name}.csv"))
        ack = ["ack", self.campaign, *got, "--rm", remote] + (["--purge-ckpt"] if self.cfg["purge_ckpt"] else [])
        self.agent(name, *ack)
        shutil.rmtree(tmp, ignore_errors=True)
        os.remove(local)
        if not dup:
            for tid in got:
                final = json.load(open(os.path.join(base, tid, "HARVEST.json")))["final"]
                led[tid].update(state="harvested", updated=_now(), note=final)
        self.event("harvest_dup" if dup else "harvest", f"{name} n={len(got)}")
        return got

    def _remaining(self, L):
        c = float(L["cost_h"] or 1.0)
        n, s = int(L["nsteps"] or 0), int(L["step"] or 0)
        return c * (1 - s / n) if n > 0 and L["state"] in ("started", "running") else c

    def plan(self, led, status, sstate, abandon=()):
        """Decide revokes and new assignments.  Returns (revokes{site:[tid]}, moves{tid:site}, assign{site:[tid]})."""
        now = time.time()
        revokes, moves = {}, {}
        usable = [n for n in self.sites if n in status and self.sites[n].enabled and not self.sites[n].drain]
        # dead / abandoned / drained sites
        for tid in self.order:
            L = led[tid]
            s = L["site"]
            if not s or L["state"] not in ACTIVE:
                continue
            site = self.sites.get(s)
            if site is None or s in abandon:
                if L["state"] in ("done", "failed") and site is not None:
                    continue
                self.log(f"[{s}] {tid}: abandoned ({L['state']}) -> unassigned")
                if site is not None and s in status:
                    revokes.setdefault(s, []).append(tid)
                L.update(site="", state="unassigned", step=0, note=f"abandoned:{s}")
                continue
            if s not in status:
                last = float(sstate[s]["last_ok"] or 0)
                if L["state"] == "queued" and now - last > site.dead_after_h * 3600:
                    L.update(site="", state="unassigned", note=f"dead:{s}")
                continue
            if site.drain and L["state"] == "queued":
                revokes.setdefault(s, []).append(tid)
        # per-site queues (in the site's claim order = its manifest order)
        load, queue = {}, {}
        for n in usable:
            site = self.sites[n]
            committed = sum(self._remaining(led[t]) for t in self.order
                            if led[t]["site"] == n and led[t]["state"] in ("started", "running"))
            q = [t for t in status[n]["rows"] if t in led and led[t]["site"] == n and led[t]["state"] == "queued"]
            q += [t for t in self.order if led[t]["site"] == n and led[t]["state"] == "queued" and t not in q]
            # trim the tail beyond trim_factor * buffer_h
            keep, acc = [], committed
            for t in q:
                if (acc / site.rate) > self.cfg["trim_factor"] * site.buffer_h:
                    revokes.setdefault(n, []).append(t)
                else:
                    keep.append(t)
                    acc += float(led[t]["cost_h"])
            queue[n], load[n] = keep, acc / site.rate
        # fill: longest first, earliest projected finish, buffer not full
        free = sorted((t for t in self.order if led[t]["state"] == "unassigned"
                       and not any(t in v for v in revokes.values())),
                      key=lambda t: -float(led[t]["cost_h"]))
        assign = {}

        def eligible(t, n):
            mem = float(led[t]["mem_mb"] or 0)
            return mem <= self.sites[n].mem_per_slot_mb

        for t in free:
            cost = float(led[t]["cost_h"])
            cands = [n for n in usable if eligible(t, n) and load[n] < self.sites[n].buffer_h]
            if not cands:
                continue
            n = min(cands, key=lambda n: load[n] + cost / self.sites[n].speed)
            assign.setdefault(n, []).append(t)
            load[n] += cost / self.sites[n].rate
        # steal: hungry sites take tail rows of loaded sites when they finish them clearly earlier
        n_moves = 0
        if not [t for t in free if not any(t in v for v in assign.values())]:
            for b in sorted(usable, key=lambda n: load[n]):
                sb = self.sites[b]
                while load[b] < self.cfg["hungry_frac"] * sb.buffer_h and n_moves < self.cfg["max_moves"]:
                    best = None
                    for a in usable:
                        if a == b or not queue[a]:
                            continue
                        t = queue[a][-1]
                        cost = float(led[t]["cost_h"])
                        fin_a = load[a]                     # ends when a's queue ends
                        fin_b = load[b] + cost / sb.speed
                        if eligible(t, b) and fin_a - fin_b >= self.cfg["move_gain_h"]:
                            if best is None or fin_a - fin_b > best[2]:
                                best = (a, t, fin_a - fin_b)
                    if best is None:
                        break
                    a, t, _ = best
                    queue[a].pop()
                    cost = float(led[t]["cost_h"])
                    load[a] -= cost / self.sites[a].rate
                    load[b] += cost / sb.rate
                    revokes.setdefault(a, []).append(t)
                    moves[t] = b
                    n_moves += 1
        return revokes, moves, assign

    def apply_revokes(self, led, revokes, moves):
        assign = {}
        for name, tids in revokes.items():
            tids = sorted(set(tids))
            try:
                res = self.agent(name, "revoke", self.campaign, *tids)
            except (TransportError, AgentError) as e:
                self.log(f"[{name}] revoke failed: {e}")
                continue
            n = 0
            for tid, r in res.items():
                L = led[tid]
                if r in ("revoked", "unknown") and L["site"] == name:
                    L.update(site="", state="unassigned", step=0, updated=_now())
                    n += 1
                    if tid in moves:
                        assign.setdefault(moves[tid], []).append(tid)
            self.event("revoke", f"{name} asked={len(tids)} revoked={n}")
        return assign

    def dispatch(self, led, assign):
        for name, tids in assign.items():
            for i in range(0, len(tids), int(self.cfg["batch_max"])):
                chunk = tids[i:i + int(self.cfg["batch_max"])]
                stamp = f"{int(time.time() * 1000)}"
                local = os.path.join(self.home, "xfer", f"b_{self.campaign}_{name}_{stamp}.tar.gz")
                rows_csv = local + ".rows.csv"
                fields = [f for f in self.mfields]
                _write_csv(rows_csv, fields, [self.master[t] for t in chunk])
                with tarfile.open(local, "w:gz") as tf:
                    tf.add(rows_csv, arcname="rows.csv")
                    for t in chunk:
                        tf.add(os.path.join(self.home, "master", "init", f"{t}.npz"), arcname=f"init/{t}.npz")
                os.remove(rows_csv)
                remote = f"{self.sites[name].xfer}/{os.path.basename(local)}"
                try:
                    self.transport(name).put(local, remote)
                    res = self.agent(name, "append", self.campaign, remote, timeout=300)
                except (TransportError, AgentError) as e:
                    self.log(f"[{name}] dispatch failed: {e}")
                    os.remove(local)
                    continue
                os.remove(local)
                ok = set(res["added"]) | set(res["reactivated"]) | set(res["existing"])
                for t in chunk:
                    if t in ok:
                        led[t].update(site=name, state="queued", step=0, updated=_now(), note="")
                if res["conflicts"]:
                    self.log(f"[{name}] init conflicts: {res['conflicts']}")
                self.event("dispatch", f"{name} n={len(ok)} conflicts={len(res['conflicts'])}")

    def autostart(self, led, status):
        for name, camp in status.items():
            site = self.sites[name]
            if not site.autostart or camp["worker"].get("alive"):
                continue
            if any(led[t]["site"] == name and led[t]["state"] in ("queued", "started") for t in self.order):
                try:
                    r = self.agent(name, "start-worker", self.campaign, "--slots", site.slots,
                                   "--threads", site.threads, "--idle-exit", site.idle_exit_s,
                                   "--max-wall", site.max_wall_s)
                    self.event("worker_start", f"{name} started={r['started']} pid={r.get('pid')}")
                except (TransportError, AgentError) as e:
                    self.log(f"[{name}] start-worker failed: {e}")

    # ---------------------------------------------------------------- entry points
    def sync(self, dry_run=False, harvest=True, abandon=()):
        with self.locked():
            led, sstate = self.load_ledger(), self.load_site_state()
            status = self.poll(sstate)
            revokes, dups = self.reconcile(led, status)
            if harvest and not dry_run:
                for name in status:
                    mine = [t for t in self.order if led[t]["site"] == name and led[t]["state"] in ("done", "failed")]
                    theirs = [t for s, t in dups if s == name]
                    for tids, dup in ((mine, False), (theirs, True)):
                        # batches keep the pack reply (per-file sha256) under the remote stdout cap
                        for b in range(0, len(tids), HARVEST_BATCH):
                            try:
                                self.harvest(name, tids[b:b + HARVEST_BATCH], led, dup=dup)
                            except (TransportError, AgentError) as e:
                                self.log(f"[{name}] harvest failed (will retry): {e}")
                                break
            r2, moves, assign = self.plan(led, status, sstate, abandon)
            for k, v in r2.items():
                revokes.setdefault(k, []).extend(v)
            summary = {"reachable": sorted(status), "revoke": {k: len(set(v)) for k, v in revokes.items()},
                       "moves": len(moves), "assign": {k: len(v) for k, v in assign.items()}}
            if dry_run:
                self.log(f"dry run: {summary}")
                return summary
            more = self.apply_revokes(led, revokes, moves)
            if any(revokes.values()):                     # place rows freed by confirmed revokes now
                _, _, assign = self.plan(led, status, sstate, abandon)
            placed = {t for v in assign.values() for t in v}
            for k, v in more.items():                     # stolen rows: to the thief unless re-placed
                assign.setdefault(k, []).extend(t for t in v if t not in placed)
            self.dispatch(led, assign)
            summary["assign"] = {k: len(v) for k, v in assign.items()}
            self.autostart(led, status)
            self.save_ledger(led); self.save_site_state(sstate)
            summary["states"] = self.counts(led)
            self.event("sync", json.dumps(summary["states"]))
            return summary

    def rebuild(self):
        """Regenerate the ledger from the sites and the local results (the ledger is only a cache)."""
        with contextlib.suppress(FileNotFoundError):
            os.replace(os.path.join(self.home, "ledger.csv"), os.path.join(self.home, "ledger.csv.bak"))
        with self.locked():
            led, sstate = self.load_ledger(), self.load_site_state()
            status = self.poll(sstate)
            self.reconcile(led, status)
            self.save_ledger(led); self.save_site_state(sstate)
            return self.counts(led)

    def worker(self, name, action):
        """Start (detached, follow mode) or stop the worker of this campaign on one site."""
        site = self.sites[name]
        if action == "stop":
            return self.agent(name, "stop-worker", self.campaign)
        return self.agent(name, "start-worker", self.campaign, "--slots", site.slots, "--threads",
                          site.threads, "--idle-exit", site.idle_exit_s, "--max-wall", site.max_wall_s)

    def init_sites(self):
        out = {}
        for name in self.sites:
            try:
                r = self.agent(name, "init", "--name", name)
                out[name] = r["fingerprint"]
            except (TransportError, AgentError) as e:
                out[name] = {"error": str(e)}
        return out

    @staticmethod
    def counts(led):
        c = {}
        for L in led.values():
            c[L["state"]] = c.get(L["state"], 0) + 1
        return c

    def report(self, refresh=False):
        led, sstate = self.load_ledger(), self.load_site_state()
        if refresh:
            with self.locked():
                status = self.poll(sstate)
                self.reconcile(led, status)
                self.save_ledger(led); self.save_site_state(sstate)
        lines = [f"campaign {self.campaign}: {len(self.order)} trajectories  {self.counts(led)}",
                 f"{'site':14s} {'reach':5s} {'key':12s} {'wkr':3s} {'queued':>6s} {'run':>4s} "
                 f"{'done':>5s} {'harv':>5s} {'load_h':>7s}"]
        for n, site in self.sites.items():
            mine = [led[t] for t in self.order if led[t]["site"] == n]
            q = sum(L["state"] == "queued" for L in mine)
            r = sum(L["state"] in ("started", "running") for L in mine)
            d = sum(L["state"] in ("done", "failed") for L in mine)
            h = sum(L["state"] == "harvested" for L in mine)
            load = sum(self._remaining(L) for L in mine if L["state"] in ("queued", "started", "running")) / site.rate
            ss = sstate[n]
            lines.append(f"{n:14s} {ss['reachable'] or '?':5s} {ss['numerics_key'][:12]:12s} "
                         f"{ss['worker_alive'] or '?':3s} {q:6d} {r:4d} {d:5d} {h:5d} {load:7.1f}")
        return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m betadecay_rt.coord")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("new"); a.add_argument("home"); a.add_argument("--from", dest="src", required=True)
    a.add_argument("--costs"); a.add_argument("--campaign")
    a = sub.add_parser("sync"); a.add_argument("home"); a.add_argument("--dry-run", action="store_true")
    a.add_argument("--no-harvest", action="store_true"); a.add_argument("--abandon", action="append", default=[])
    a = sub.add_parser("status"); a.add_argument("home"); a.add_argument("--refresh", action="store_true")
    a = sub.add_parser("rebuild"); a.add_argument("home")
    a = sub.add_parser("init-sites"); a.add_argument("home")
    a = sub.add_parser("worker"); a.add_argument("home"); a.add_argument("site")
    a.add_argument("action", choices=["start", "stop"])
    o = ap.parse_args(argv)
    if o.cmd == "new":
        print(json.dumps(new_master(o.home, o.src, o.costs, o.campaign)))
        return 0
    c = Coordinator(o.home)
    if o.cmd == "sync":
        print(json.dumps(c.sync(dry_run=o.dry_run, harvest=not o.no_harvest, abandon=o.abandon)))
    elif o.cmd == "status":
        print(c.report(refresh=o.refresh))
    elif o.cmd == "rebuild":
        print(json.dumps(c.rebuild()))
    elif o.cmd == "worker":
        print(json.dumps(c.worker(o.site, o.action)))
    else:
        print(json.dumps(c.init_sites(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
