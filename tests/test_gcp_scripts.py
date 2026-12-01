"""Static and stub-gcloud checks for scripts/gcp (no cloud access needed)."""
import os
import re
import stat
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RS = os.path.join(ROOT, "scripts", "gcp", "restarter")
DEPLOY = os.path.join(RS, "deploy.sh")


def _heredoc(text, tag):
    m = re.search(rf"<<'{tag}'\n(.*?)^{tag}$", text, re.S | re.M)
    assert m, tag
    return m.group(1)


def test_embedded_sources_match_files():
    d = open(DEPLOY).read()
    for tag, fn in [("__MAIN_PY__", "main.py"), ("__REQUIREMENTS__", "requirements.txt"),
                    ("__BDRT_CTL__", "bdrt-ctl.sh")]:
        assert _heredoc(d, tag) == open(os.path.join(RS, fn)).read(), fn


def test_shell_scripts_parse():
    for sub in ("restarter", "vm"):
        dd = os.path.join(ROOT, "scripts", "gcp", sub)
        for f in sorted(os.listdir(dd)):
            if f.endswith(".sh"):
                r = subprocess.run(["bash", "-n", os.path.join(dd, f)], capture_output=True, text=True)
                assert r.returncode == 0, (f, r.stderr)
            if f.endswith(".py"):
                compile(open(os.path.join(dd, f)).read(), f, "exec")


STUB = r"""#!/bin/bash
echo "gcloud $*" >> "$STUB_LOG"
case "$*" in
  "config get-value project"*) echo stubproj ;;
  "config get-value account"*) echo me@example.com ;;
  "compute instances list"*) echo stub-vm ;;
  *"scheduling.provisioningModel"*) echo SPOT ;;
  "compute instances describe"*) echo stub-vm ;;
  "iam roles describe"*) exit 1 ;;
  "scheduler jobs describe"*) exit 1 ;;
  "functions describe"*) echo https://bdrt-restarter-xyz.a.run.app ;;
  "logging read"*) echo "2026-12-01T00:00:00Z disabled" ;;
esac
exit 0
"""


@pytest.mark.skipif(subprocess.run(["bash", "-c", "type mapfile"], capture_output=True).returncode != 0,
                    reason="needs bash with mapfile")
def test_deploy_flow_with_stub_gcloud(tmp_path):
    bindir = tmp_path / "bin"; bindir.mkdir()
    g = bindir / "gcloud"; g.write_text(STUB); g.chmod(g.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.log"
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", HOME=str(tmp_path),
               STUB_LOG=str(log), RETRY_SLEEP="0")
    env.pop("GOOGLE_CLOUD_PROJECT", None)
    r = subprocess.run(["bash", DEPLOY], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    calls = log.read_text()
    for needle in ["services enable", "iam roles create bdrtInstanceStarter",
                   "compute instances add-iam-policy-binding stub-vm --zone=us-central1-b",
                   "roles/storage.objectViewer", "functions deploy bdrt-restarter --gen2 --region=us-central1",
                   "--build-service-account=projects/stubproj/serviceAccounts/bdrt-build@stubproj",
                   "INSTANCE=stub-vm,BUCKET=computation-project-bdrt",
                   "scheduler jobs create http bdrt-restarter", "scheduler jobs run bdrt-restarter"]:
        assert needle in calls, needle
    ctl = (tmp_path / "bdrt-ctl.sh").read_text()
    assert "INSTANCE=${BDRT_INSTANCE:-stub-vm}" in ctl and "__INSTANCE__" not in ctl
    src = (tmp_path / "bdrt-restarter-src" / "main.py").read_text()
    assert src == open(os.path.join(RS, "main.py")).read()
    assert "last decision: 2026-12-01T00:00:00Z disabled" in r.stdout


def test_shutdown_uploader_selects_changed_files(tmp_path, monkeypatch):
    import importlib.util
    import time as _t
    runs = tmp_path / "runs"; (runs / "c" / "traj" / "t0").mkdir(parents=True)
    for rel in ["events.csv", "c/events.csv", "c/traj/t0/obs.h5", "c/traj/t0/ckpt.h5", "c/traj/t0/lock",
                "c/traj/t0/ckpt.h5.tmp", "old.txt"]:
        (runs / rel).write_text("x")
    old = _t.time() - 3600
    os.utime(runs / "old.txt", (old, old))
    (runs / ".last_sync").write_text(""); os.utime(runs / ".last_sync", (old + 60, old + 60))
    monkeypatch.setenv("RUNS_DIR", str(runs)); monkeypatch.setenv("BUCKET", "b")
    spec = importlib.util.spec_from_file_location("upl", os.path.join(ROOT, "scripts/gcp/vm/bdrt-upload.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    got = [os.path.relpath(p, runs) for p in m.changed_files(os.path.getmtime(runs / ".last_sync") - 1)]
    assert got[:2] == ["c/events.csv", "events.csv"] and got[-1] == "c/traj/t0/obs.h5"
    assert set(got) == {"events.csv", "c/events.csv", "c/traj/t0/obs.h5", "c/traj/t0/ckpt.h5"}
