"""Transports between the local coordinator and a site (stdlib only).

Every transport offers three operations on the *server* side of a site:

    run(cmd, timeout) -> Result(rc, stdout, stderr)   run a shell command
    put(local, remote)                                copy a local file to the server
    get(remote, local)                                copy a server file to a local path

``TransportError`` means the site could not be reached (it is then treated as unreachable for this
sync); a command that ran and failed is an ordinary ``Result`` with ``rc != 0``.

* LocalTransport   - the "server" is this machine (tests; a sandbox/desktop site).
* SSHTransport     - OpenSSH ``ssh``/``scp`` from the coordinator machine (BatchMode, key auth).
* ClaudeTransport  - a Claude Science SSH compute target (``host.compute.create(name)``); usable from
                     the control-plane kernel only. Uploads/downloads are confined to the target's
                     scratch_root, so the site's ``xfer`` directory must lie inside it, and local
                     paths must be inside the session workspace.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass


class TransportError(RuntimeError):
    """The site could not be reached or a file transfer failed."""


@dataclass
class Result:
    rc: int
    stdout: str
    stderr: str = ""

    @property
    def ok(self):
        return self.rc == 0


class LocalTransport:
    def __init__(self, site=None):
        self.site = site

    def run(self, cmd, timeout=120):
        try:
            p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise TransportError(f"local command timed out after {timeout}s") from e
        return Result(p.returncode, p.stdout, p.stderr)

    def put(self, local, remote):
        os.makedirs(os.path.dirname(remote) or ".", exist_ok=True)
        shutil.copyfile(local, remote)

    def get(self, remote, local):
        try:
            shutil.copyfile(remote, local)
        except OSError as e:
            raise TransportError(str(e)) from e


class SSHTransport:
    """OpenSSH; ``host`` is ``user@host`` or a ~/.ssh/config alias.  rc 255 = unreachable."""
    BASE_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15"]

    def __init__(self, host, opts=()):
        self.host, self.opts = host, list(self.BASE_OPTS) + list(opts)

    def run(self, cmd, timeout=120):
        try:
            p = subprocess.run(["ssh", *self.opts, self.host, cmd], capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise TransportError(f"ssh {self.host}: timed out after {timeout}s") from e
        except FileNotFoundError as e:
            raise TransportError("ssh client not found") from e
        if p.returncode == 255:
            raise TransportError(f"ssh {self.host}: {p.stderr.strip()[-300:]}")
        return Result(p.returncode, p.stdout, p.stderr)

    def _scp(self, src, dst, timeout=1800):
        try:
            p = subprocess.run(["scp", "-q", *self.opts, src, dst], capture_output=True, text=True,
                               timeout=timeout)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            raise TransportError(f"scp failed: {e}") from e
        if p.returncode != 0:
            raise TransportError(f"scp {src} -> {dst}: {p.stderr.strip()[-300:]}")

    def put(self, local, remote):
        self.run(f"mkdir -p {shlex.quote(os.path.dirname(remote))}")
        self._scp(local, f"{self.host}:{remote}")

    def get(self, remote, local):
        self._scp(f"{self.host}:{remote}", local)


class ClaudeTransport:
    """Claude Science SSH target.  ``compute`` is the object from ``host.compute.create(target)``."""

    def __init__(self, compute, label="bdrt coordinator", workspace=None):
        self.c, self.label = compute, label
        self.workspace = os.path.abspath(workspace or os.getcwd())

    def _rel(self, path):
        ap = os.path.abspath(path)
        if os.path.commonpath([ap, self.workspace]) != self.workspace:
            raise TransportError(f"{path} is outside the workspace; put the coordinator home there")
        return os.path.relpath(ap, self.workspace)

    def run(self, cmd, timeout=120):
        what = cmd.split(" -m ", 1)[-1][:80]
        try:
            r = self.c.call_command(cmd, intent=f"{self.label}: {what}", run_timeout_s=int(timeout))
        except Exception as e:                            # host.compute errors (unreachable, denied)
            raise TransportError(f"{type(e).__name__}: {e}") from e
        out, err, rc = r["stdout"] or "", r["stderr"] or "", r["exit_code"]
        if rc != 0 and not out.strip() and not err.strip():
            raise TransportError(f"empty reply (rc={rc}); host probably down")
        return Result(int(rc if rc is not None else 1), out, err)

    def put(self, local, remote):
        try:
            self.c.upload(self._rel(local), remote, intent=f"{self.label}: upload batch")
        except TransportError:
            raise
        except Exception as e:
            raise TransportError(f"upload failed: {type(e).__name__}: {e}") from e

    def get(self, remote, local):
        """Downloads land under ``hpc/scp-<id>/<requested path>`` in the workspace; the reply's
        ``local_path`` names it, and the file is moved from there to ``local``."""
        try:
            d = self.c.download(remote, self._rel(local), intent=f"{self.label}: download results")
        except TransportError:
            raise
        except Exception as e:
            raise TransportError(f"download failed: {type(e).__name__}: {e}") from e
        lp = d.get("local_path") if isinstance(d, dict) else None
        if lp:
            src = lp if os.path.isabs(lp) else os.path.join(self.workspace, lp)
            if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(local):
                os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
                shutil.move(src, local)
                top = os.path.relpath(src, self.workspace).split(os.sep)
                if len(top) > 2 and top[0] == "hpc" and top[1].startswith("scp-"):
                    shutil.rmtree(os.path.join(self.workspace, top[0], top[1]), ignore_errors=True)
        if not os.path.exists(local):
            raise TransportError(f"download of {remote} did not land at {local} (reply {d})")


def make_transport(site, compute_factory=None):
    if site.transport == "local":
        return LocalTransport(site)
    if site.transport == "ssh":
        return SSHTransport(site.host, site.ssh_opts)
    if compute_factory is None:
        raise TransportError(f"site {site.name}: transport 'claude' needs compute_factory "
                             "(run the coordinator from the Claude Science control-plane kernel)")
    return ClaudeTransport(compute_factory(site.host))
