"""Multi-server layer: site profiles, worker follow/revoke, coordinator placement and end-to-end
runs over local/stub-ssh/fake-Claude transports.  Run: uv run pytest -q tests/test_multisite.py"""
import csv
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest

from betadecay_rt import campaign as cg
from betadecay_rt import coord, siteagent
from betadecay_rt.sites import Site, sites_from_dict
from betadecay_rt.transport import ClaudeTransport, SSHTransport, TransportError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
ENV1 = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
ENV1["PYTHON" + "PATH"] = SRC


# ----------------------------------------------------------------------------- sites
def test_sites_parsing_and_agent_cmd():
    d = {"defaults": {"buffer_h": 12, "code": "/opt/c d"},
         "site": {"a": {"transport": "ssh", "host": "u@h", "root": "/r", "slots": 4, "speed": 0.5,
                        "env": {"OPENBLAS_CORETYPE": "NEOVERSEN2"}},
                  "b": {"root": "/s", "buffer_h": 3}}}
    s = sites_from_dict(d)
    assert s["a"].buffer_h == 12 and s["b"].buffer_h == 3 and s["a"].rate == 2.0
    assert s["a"].python == "/opt/c d/.venv/bin/python" and s["a"].xfer == "/r/xfer"
    cmd = s["a"].agent_cmd("revoke", "camp", "t 1")
    assert "OPENBLAS_CORETYPE=NEOVERSEN2" in cmd and "'/opt/c d/src'" in cmd and "'t 1'" in cmd
    with pytest.raises(ValueError):
        sites_from_dict({"site": {"x": {"root": "/r", "bogus": 1}}})
    with pytest.raises(ValueError):
        sites_from_dict({"site": {"x": {"root": "/r", "transport": "ssh"}}})      # host missing


def test_coordinator_modules_are_stdlib_only():
    code = ("import sys; sys.path.insert(0, %r); import betadecay_rt.coord, betadecay_rt.sites, "
            "betadecay_rt.transport; fp = betadecay_rt.sites.fingerprint(numeric=False); "
            "assert 'numpy' not in sys.modules and fp['numerics_key']; print('ok')" % SRC)
    r = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr


def test_fingerprint_is_recorded_per_trajectory(tmp_path):
    c = _campaign(tmp_path / "c", n=1)
    assert cg.run_trajectory(c, cg.load_manifest(c)[0]) == "done"
    fp = json.load(open(os.path.join(c, "traj", "t0000", "fingerprint.json")))
    assert fp["arch"] and fp["numpy"] and fp["blas_core"] and len(fp["numerics_key"]) == 12


# ----------------------------------------------------------------------------- worker / agent
def _campaign(cdir, n=4, t_fs=0.1, **kw):
    kw = dict(basis="6-31g", xc="HF", df=False, dt=0.1, n_e=4, t_fs=t_fs, grid_response=False,
              obs_every_au=0.4, seed=3) | kw
    cg.init_campaign(str(cdir), "HT", n, **kw)
    return str(cdir)


def _claimer(cdir, slot, q, go):
    go.wait(30)
    got = []
    while True:
        claimed = None
        for row in cg.load_manifest(cdir):
            td = cg.tdir_of(cdir, row["traj_id"])
            if cg.runnable(td) and cg._try_lock(td, slot):
                claimed = row["traj_id"]; break
        if claimed is None:
            break
        td = cg.tdir_of(cdir, claimed)
        assert not cg.is_revoked(td)
        open(os.path.join(td, "ckpt.h5"), "w").close()   # "started"
        time.sleep(0.002)                                # hold the lock while "running"
        open(os.path.join(td, "DONE"), "w").close()
        got.append(claimed)
        cg._unlock(td)
    q.put(got)


def _revoker(root, camp, tids, q, go):
    go.wait(30)
    order = list(tids)
    np.random.default_rng(1).shuffle(order)
    res = {}
    for t in order:
        res.update(siteagent.cmd_revoke(root, camp, [t]))
    q.put(res)


def test_revoke_and_claim_race(tmp_path):
    root = str(tmp_path / "site")
    cdir = siteagent.cdir_of(root, "race")
    os.makedirs(cdir)
    tids = [f"t{k:04d}" for k in range(60)]
    with open(os.path.join(cdir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["traj_id"]); w.writeheader()
        w.writerows({"traj_id": t} for t in tids)
    ctx = mp.get_context("spawn")
    q, go = ctx.Queue(), ctx.Event()
    procs = [ctx.Process(target=_claimer, args=(cdir, k, q, go)) for k in range(3)]
    procs.append(ctx.Process(target=_revoker, args=(root, "race", tids, q, go)))
    for p in procs:
        p.start()
    time.sleep(1.5)                                               # let every child reach the barrier
    go.set()
    outs = [q.get(timeout=60) for _ in procs]
    for p in procs:
        p.join(30)
    revoked = next(o for o in outs if isinstance(o, dict))
    claimed = [t for o in outs if isinstance(o, list) for t in o]
    assert len(claimed) == len(set(claimed))                      # no double claim
    for t in tids:
        td = cg.tdir_of(cdir, t)
        rv, st = cg.is_revoked(td), os.path.exists(os.path.join(td, "ckpt.h5"))
        assert rv != st, t                                        # exactly one of the two
        assert (revoked[t] == "revoked") == rv, (t, revoked[t])
        assert (t in claimed) == st


def test_follow_worker_picks_up_appended_rows_and_honours_stop(tmp_path):
    src = _campaign(tmp_path / "src", n=3)
    cdir = str(tmp_path / "site" / "campaigns" / "c")
    w = subprocess.Popen([sys.executable, "-m", "betadecay_rt.campaign", "run", cdir, "--follow",
                          "--idle-exit", "0", "--slots", "2"], env=ENV1)
    try:
        time.sleep(3)                                             # empty campaign: worker waits
        assert w.poll() is None and cg.worker_info(cdir)["alive"]
        tar = _batch(tmp_path, src, ["t0000", "t0001", "t0002"])
        siteagent.cmd_append(str(tmp_path / "site"), "c", tar)
        for _ in range(60):
            if all(os.path.exists(os.path.join(cdir, "traj", t, "DONE")) for t in ("t0000", "t0001", "t0002")):
                break
            time.sleep(1)
        open(os.path.join(cdir, "STOP"), "w").close()
        assert w.wait(30) == cg.RC_STOPPED
    finally:
        if w.poll() is None:
            w.kill()
    st = {t: s for t, s, *_ in cg.status(cdir)}
    assert set(st.values()) == {"DONE"} and not os.path.exists(os.path.join(cdir, "STOP"))
    assert not os.path.exists(os.path.join(cdir, "COMPLETE"))     # follow mode never completes


def _batch(tmp_path, src, tids):
    import tarfile
    rows = [r for r in cg.load_manifest(src) if r["traj_id"] in tids]
    rc = str(tmp_path / f"rows_{time.time_ns()}.csv")
    with open(rc, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out = rc + ".tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(rc, arcname="rows.csv")
        for t in tids:
            tf.add(os.path.join(src, "init", f"{t}.npz"), arcname=f"init/{t}.npz")
    return out


# ----------------------------------------------------------------------------- placement (no I/O)
def _plan_home(tmp_path, costs, mems=None):
    home = tmp_path / "home"
    (home / "master").mkdir(parents=True)
    rows = [dict(traj_id=f"t{k:04d}", system="HT", basis="b", xc="x", df=0, dt=0.1, n_e=4, t_fs=1,
                 method="magnus2", grid_response=0, obs_every_au=1, e_drift_max=1, tol=1e-7,
                 cost_h=c, mem_mb=(mems or {}).get(k, 0)) for k, c in enumerate(costs)]
    coord._write_csv(str(home / "master" / "manifest.csv"), list(rows[0]), rows)
    return str(home)


def _sites(**kw):
    return {n: Site(name=n, root=f"/x/{n}", **cfg) for n, cfg in kw.items()}


def _status(sites, rows=None):
    return {n: {"worker": {"alive": True}, "rows": (rows or {}).get(n, {})} for n in sites}


def test_plan_fill_longest_first_memory_and_buffer(tmp_path):
    home = _plan_home(tmp_path, [8, 4, 2, 1, 1, 6], mems={5: 5000})
    sites = _sites(fast=dict(slots=2, speed=2.0, buffer_h=10, mem_per_slot_mb=3000),
                   slow=dict(slots=1, speed=0.5, buffer_h=10, mem_per_slot_mb=8000))
    c = coord.Coordinator(home, sites=sites)
    led = c.load_ledger()
    rev, moves, assign = c.plan(led, _status(sites), c.load_site_state())
    assert not rev and not moves
    assert "t0000" in assign["fast"]                     # longest -> earliest finish (fast)
    assert "t0005" in assign["slow"]                     # the 5 GB row only fits slow
    assert sorted(sum(assign.values(), [])) == sorted(led)
    # small buffer: fast stops after its first long row
    sites["fast"].buffer_h = sites["slow"].buffer_h = 1.0
    c2 = coord.Coordinator(home, sites=sites)
    _, _, a2 = c2.plan(c2.load_ledger(), _status(sites), c2.load_site_state())
    assert a2["fast"] == ["t0000"] and len(sum(a2.values(), [])) < 6


def test_plan_dead_site_trim_and_steal(tmp_path):
    home = _plan_home(tmp_path, [1.0] * 12)
    sites = _sites(a=dict(slots=1, speed=1.0, buffer_h=100), b=dict(slots=1, speed=1.0, buffer_h=4),
                   gone=dict(slots=1, speed=1.0, buffer_h=4, dead_after_h=1))
    c = coord.Coordinator(home, sites=sites)
    led = c.load_ledger()
    tids = list(led)
    for t in tids[:10]:
        led[t].update(site="a", state="queued")
    for t in tids[10:]:
        led[t].update(site="gone", state="queued")
    ss = c.load_site_state()
    ss["gone"]["last_ok"] = str(time.time() - 7200)       # unreachable for 2 h > dead_after_h
    status = _status(["a", "b"], {"a": {t: ["P", 0, 0] for t in tids[:10]}})
    rev, moves, assign = c.plan(led, status, ss)
    assert all(led[t]["note"] == "dead:gone" for t in tids[10:])
    assert set(assign["b"]) == set(tids[10:])             # dead site's rows go to the idle site
    assert not moves                                      # b holds 2 h = hungry_frac * buffer: no steal
    # trim: site a with buffer 2 keeps rows that start before 1.5 * 2 = 3 h
    sites["a"].buffer_h = 2
    led2 = c.load_ledger()
    for t in tids[:10]:
        led2[t].update(site="a", state="queued")
    for t in tids[10:]:
        led2[t].update(site="b", state="queued")
    st2 = _status(["a", "b"], {"a": {t: ["P", 0, 0] for t in tids[:10]},
                               "b": {t: ["P", 0, 0] for t in tids[10:]}})
    rev, moves, _ = c.plan(led2, st2, c.load_site_state())
    assert rev["a"] == tids[4:10]
    # steal: b empty and hungry, a holds 12 h of queue -> b takes a's last two rows
    sites["a"].buffer_h = 100
    led3 = c.load_ledger()
    for t in tids:
        led3[t].update(site="a", state="queued")
    rev, moves, assign = c.plan(led3, _status(["a", "b"], {"a": {t: ["P", 0, 0] for t in tids}}),
                                c.load_site_state())
    assert moves == {tids[-1]: "b", tids[-2]: "b"} and set(rev["a"]) == {tids[-1], tids[-2]}


# ----------------------------------------------------------------------------- end to end
def _e2e_home(tmp_path, n=6, sites_extra=""):
    src = _campaign(tmp_path / "src", n=n, t_fs=0.2)
    home = tmp_path / "home"
    home.mkdir()
    (tmp_path / "costs.csv").write_text("system,basis,xc,s_per_step,mem_mb\nHT,*,*,36,300\n")
    coord.new_master(str(home), src, str(tmp_path / "costs.csv"), campaign="e2e")
    (home / "sites.toml").write_text(f'''
[coordinator]
purge_ckpt = true
[defaults]
transport = "local"
code = "{ROOT}"
python = "{sys.executable}"
buffer_h = 100
[site.A]
root = "{tmp_path}/A"
slots = 2
speed = 2.0
[site.B]
root = "{tmp_path}/B"
slots = 1
threads = 2
speed = 1.0
''' + sites_extra)
    return src, str(home)


def _run_worker(root, camp="e2e", slots=2, threads=1):
    env = dict(ENV1, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    cdir = os.path.join(root, "campaigns", camp)
    if not os.path.isdir(cdir):
        return 0
    return subprocess.run([sys.executable, "-m", "betadecay_rt.campaign", "run", cdir, "--follow",
                           "--idle-exit", "1", "--slots", str(slots), "--threads", str(threads)],
                          env=env, timeout=600).returncode


def _obs(path):
    with h5py.File(path) as f:
        return {k: f[k][()] for k in f}


def test_end_to_end_two_sites_drain_rebuild_and_checksums(tmp_path, monkeypatch):
    src, home = _e2e_home(tmp_path)
    log = []
    c = coord.Coordinator(home, log=log.append)
    assert set(c.init_sites()) == {"A", "B"}
    s1 = c.sync()
    assert sum(s1["assign"].values()) == 6 and s1["states"] == {"queued": 6}
    led = c.load_ledger()
    on = {n: [t for t in c.order if led[t]["site"] == n] for n in ("A", "B")}
    assert on["A"] and on["B"]

    # ledger is a cache: delete it and rebuild from the sites
    os.remove(os.path.join(home, "ledger.csv"))
    assert coord.Coordinator(home, log=log.append).rebuild() == {"queued": 6}
    assert {t: r["site"] for t, r in c.load_ledger().items()} == {t: led[t]["site"] for t in led}

    # one row on A starts (3 steps, checkpointed), then A is drained: unstarted rows move to B,
    # the started one stays pinned to A
    started = on["A"][0]
    cdir_a = siteagent.cdir_of(os.path.join(tmp_path, "A"), "e2e")
    row = next(r for r in cg.load_manifest(cdir_a) if r["traj_id"] == started)
    assert cg.run_trajectory(cdir_a, row, max_steps=3) == "stopped"
    c = coord.Coordinator(home, log=log.append)
    c.sites["A"].drain = True
    c.sync()
    led = c.load_ledger()
    assert led[started]["site"] == "A" and led[started]["state"] == "started"
    assert all(led[t]["site"] == "B" for t in c.order if t != started)
    a_rows = siteagent.cmd_status(os.path.join(tmp_path, "A"), "e2e")["campaigns"]["e2e"]["rows"]
    assert {t for t, v in a_rows.items() if v[0] == "V"} == set(on["A"]) - {started}

    # run both workers to idle exit
    assert _run_worker(os.path.join(tmp_path, "A"), slots=2) == cg.RC_IDLE
    assert _run_worker(os.path.join(tmp_path, "B"), slots=1, threads=2) == cg.RC_IDLE

    # first harvest from B arrives corrupted -> nothing marked, retried on the next sync
    c = coord.Coordinator(home, log=log.append)
    real_get = c.transport("B").get

    def bad_get(remote, local):
        real_get(remote, local)
        with open(local, "r+b") as f:
            f.seek(100); f.write(b"\0\0\0\0")
    monkeypatch.setattr(c.transport("B"), "get", bad_get)
    c.sync()
    led = c.load_ledger()
    assert led[started]["state"] == "harvested"
    assert all(led[t]["state"] == "done" for t in c.order if t != started)
    assert any("checksum mismatch" in m for m in log)
    monkeypatch.undo()
    s = coord.Coordinator(home, log=log.append).sync()
    assert s["states"] == {"harvested": 6}

    # results: verified files, provenance, and equal to a direct run of the same row
    res = os.path.join(home, "results")
    for t in c.order:
        meta = json.load(open(os.path.join(res, t, "HARVEST.json")))
        assert meta["final"] == "DONE" and meta["site"] == ("A" if t == started else "B")
        assert "obs.h5" in meta["files"] and meta["numerics_key"]
    direct = str(tmp_path / "direct")
    shutil.copytree(src, direct)
    one = next(t for t in c.order if t != started)
    for t in (one, started):                     # B ran at 2 threads; A's row was resumed
        assert cg.run_trajectory(direct, next(r for r in cg.load_manifest(direct) if r["traj_id"] == t)) == "done"
        a, b = _obs(os.path.join(direct, "traj", t, "obs.h5")), _obs(os.path.join(res, t, "obs.h5"))
        for k in a:
            np.testing.assert_allclose(b[k], a[k], rtol=0, atol=1e-10, err_msg=k)
    # sites were acked and checkpoints purged
    b_rows = siteagent.cmd_status(os.path.join(tmp_path, "B"), "e2e", all_rows=True)["campaigns"]["e2e"]["rows"]
    assert {v[0] for v in b_rows.values()} == {"Dh"}
    assert not any(os.path.exists(os.path.join(tmp_path, "B", "campaigns", "e2e", "traj", t, "ckpt.h5"))
                   for t in b_rows)


class _Down:
    def run(self, *a, **k):
        raise TransportError("host down")

    put = get = run


def test_dead_site_rows_reassigned_and_revoked_on_return(tmp_path):
    _, home = _e2e_home(tmp_path, n=4)
    c = coord.Coordinator(home, log=lambda m: None)
    c.sync()
    led = c.load_ledger()
    on_b = [t for t in c.order if led[t]["site"] == "B"]
    assert on_b
    # B goes dark; with dead_after_h = 0 its queued rows go to A
    c = coord.Coordinator(home, log=lambda m: None, transports={"B": _Down()})
    c.sites["B"].dead_after_h = 0.0
    c.sync()
    led = c.load_ledger()
    assert all(led[t]["site"] == "A" for t in on_b)
    # B comes back: its stale queued copies are revoked, nothing runs twice
    c = coord.Coordinator(home, log=lambda m: None)
    c.sync()
    st = siteagent.cmd_status(os.path.join(tmp_path, "B"), "e2e")["campaigns"]["e2e"]["rows"]
    assert all(st[t][0] == "V" for t in on_b)
    assert all(c.load_ledger()[t]["site"] == "A" for t in on_b)


# ----------------------------------------------------------------------------- other transports
def _stub_ssh_bin(tmp_path):
    """ssh/scp stand-ins that execute locally (host part ignored) - checks quoting and plumbing."""
    b = tmp_path / "bin"
    b.mkdir()
    (b / "ssh").write_text('#!/bin/bash\nwhile [ "${1:0:1}" = "-" ]; do shift 2; done\nshift\nexec bash -c "$*"\n')
    (b / "scp").write_text('#!/bin/bash\nargs=()\nwhile [ $# -gt 0 ]; do case $1 in -q) shift;; -o) shift 2;; '
                           '*) args+=("${1#*:}"); shift;; esac; done\nexec cp "${args[@]}"\n')
    for f in ("ssh", "scp"):
        os.chmod(b / f, 0o755)
    return str(b)


class _FakeCompute:
    """Mimics host.compute ssh handles: workspace-relative local paths, jailed remote dir."""

    def __init__(self, workspace, jail):
        self.ws, self.jail, self.calls = workspace, jail, []

    def call_command(self, cmd, intent=None, run_timeout_s=60):
        assert intent
        self.calls.append(intent)
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=run_timeout_s)
        return {"stdout": p.stdout, "stderr": p.stderr, "exit_code": p.returncode}

    def upload(self, local, remote, intent=None):
        assert not os.path.isabs(local) and remote.startswith(self.jail)
        os.makedirs(os.path.dirname(remote), exist_ok=True)
        shutil.copyfile(os.path.join(self.ws, local), remote)

    def download(self, remote, local=None, intent=None):
        """Like the real ssh handle: lands under hpc/scp-<id>/<local> and reports local_path."""
        assert not os.path.isabs(local) and remote.startswith(self.jail)
        lp = os.path.join("hpc", f"scp-{time.time_ns()}", local)
        os.makedirs(os.path.join(self.ws, os.path.dirname(lp)), exist_ok=True)
        shutil.copyfile(remote, os.path.join(self.ws, lp))
        return {"local_path": lp, "bytes": os.path.getsize(remote)}


def test_ssh_and_claude_transports_full_cycle(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", _stub_ssh_bin(tmp_path) + os.pathsep + os.environ["PATH"])
    jail = str(tmp_path / "scratch")
    _, home = _e2e_home(tmp_path, n=4, sites_extra=f'''
[site.S]
transport = "ssh"
host = "user@stub"
root = "{tmp_path}/S dir"
slots = 1
[site.CS]
transport = "claude"
host = "fake-target"
root = "{tmp_path}/CS"
xfer = "{jail}/bdrt-xfer"
slots = 1
''')
    monkeypatch.chdir(tmp_path)                          # the "workspace"
    fake = _FakeCompute(str(tmp_path), jail)
    c = coord.Coordinator(home, log=lambda m: None, compute_factory=lambda name: fake)
    for n in ("A", "B"):
        c.sites[n].enabled = False
    assert isinstance(c.transport("S"), SSHTransport) and isinstance(c.transport("CS"), ClaudeTransport)
    c.sync()
    led = c.load_ledger()
    assert {led[t]["site"] for t in c.order} == {"S", "CS"}
    _run_worker(os.path.join(tmp_path, "S dir"), slots=1)
    _run_worker(os.path.join(tmp_path, "CS"), slots=1)
    c = coord.Coordinator(home, log=lambda m: None, compute_factory=lambda name: fake)
    for n in ("A", "B"):
        c.sites[n].enabled = False
    s = c.sync()
    assert s["states"] == {"harvested": 4}
    assert all(i.startswith("bdrt coordinator") for i in fake.calls)
    assert not os.listdir(tmp_path / "hpc")                    # landing dirs cleaned up
    assert not os.listdir(os.path.join(jail, "bdrt-xfer"))     # server-side tarballs removed
    assert not [f for f in os.listdir(os.path.join(home, "xfer")) if f.endswith(".tar.gz")]
    # ack --rm refuses files that pack did not write
    victim = tmp_path / "keep.txt"; victim.write_text("x")
    assert siteagent.cmd_ack(str(tmp_path / "CS"), "e2e", [], rm=[str(victim)])["removed"] == []
    assert victim.exists()
