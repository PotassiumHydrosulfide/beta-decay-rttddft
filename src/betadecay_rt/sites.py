"""Site profiles and environment fingerprints for multi-server campaigns (stdlib only).

A *site* is one server (or one local directory) that runs a ``campaign run --follow`` worker on its
own copy of a campaign directory.  Sites are described in a TOML file read by the coordinator::

    [defaults]                      # optional, applied to every site
    buffer_h = 24

    [site.lab-x86]
    transport = "ssh"               # local | ssh | claude
    host = "kwon@lab-server"        # ssh destination / ssh-config alias / Claude Science target name
    root = "/home/kwon/bdrt-site"   # site directory on the server
    code = "/home/kwon/beta-decay-rttddft"
    slots = 16
    threads = 1
    mem_per_slot_mb = 3500
    speed = 0.9                     # per-process throughput relative to the reference machine

Units.  Trajectory cost in the coordinator is ``cost_h`` = wall hours of one 1-thread process on the
*reference machine* (the local x86 sandbox, fully loaded).  A site with ``speed`` s runs it in
``cost_h / s`` hours per slot, so its throughput is ``slots * s`` reference-hours per hour.

Fingerprints.  ``fingerprint()`` records what determines the floating-point result of a trajectory
(CPU architecture/model, BLAS kernel, numpy/scipy/pyscf versions, a hash of the package source).
``numerics_key`` condenses the result-relevant part: trajectories that share it are expected to be
bitwise reproducible at 1 thread; across keys only agreement to propagation tolerance is expected.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import shlex
import socket
import sys
from dataclasses import dataclass, field

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    tomllib = None

TRANSPORTS = ("local", "ssh", "claude")


@dataclass
class Site:
    name: str
    transport: str = "local"
    host: str = ""
    root: str = ""
    code: str = ""
    python: str = ""                 # default: <code>/.venv/bin/python
    xfer: str = ""                   # transfer directory on the server; default <root>/xfer
    slots: int = 1
    threads: int = 1
    mem_per_slot_mb: int = 3000
    speed: float = 1.0
    buffer_h: float = 24.0           # keep this many wall hours of queued work on the site
    max_wall_s: float = 0.0          # worker segment limit passed to `run --max-wall` (0 = none)
    idle_exit_s: float = 1800.0      # follow-mode worker exits after this long without work
    autostart: bool = False          # coordinator may start a detached worker over the transport
    enabled: bool = True             # False: receives no new work
    drain: bool = False              # True: unstarted work is taken back
    dead_after_h: float = 6.0        # unreachable this long -> unstarted work is reassigned
    ssh_opts: list = field(default_factory=list)
    env: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.transport not in TRANSPORTS:
            raise ValueError(f"site {self.name}: transport must be one of {TRANSPORTS}")
        if not self.root:
            raise ValueError(f"site {self.name}: 'root' is required")
        if self.transport != "local" and not self.host:
            raise ValueError(f"site {self.name}: 'host' is required for transport {self.transport}")
        if self.slots < 1 or self.threads < 1 or self.speed <= 0:
            raise ValueError(f"site {self.name}: slots/threads must be >= 1 and speed > 0")
        self.code = self.code or ""
        self.python = self.python or (f"{self.code}/.venv/bin/python" if self.code else sys.executable)
        self.xfer = self.xfer or f"{self.root}/xfer"

    @property
    def rate(self):
        """Reference-hours of work completed per wall hour."""
        return self.slots * self.speed

    def worker_env(self):
        t = str(self.threads)
        env = {"OMP_NUM_THREADS": t, "OPENBLAS_NUM_THREADS": t, "MKL_NUM_THREADS": t}
        env.update({k: str(v) for k, v in self.env.items()})
        return env

    def agent_cmd(self, *args):
        """Shell command that runs ``python -m betadecay_rt.siteagent <root> <args>`` on the site."""
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.worker_env().items())
        pp = f"PYTHONPATH={shlex.quote(self.code + '/src')} " if self.code else ""
        argv = " ".join(shlex.quote(str(a)) for a in args)
        return f"{env} {pp}{shlex.quote(self.python)} -m betadecay_rt.siteagent {shlex.quote(self.root)} {argv}"


_FIELDS = {f.name for f in dataclasses.fields(Site)}


def sites_from_dict(d):
    defaults = dict(d.get("defaults", {}))
    out = {}
    for name, cfg in d.get("site", {}).items():
        merged = defaults | dict(cfg)
        bad = set(merged) - _FIELDS
        if bad:
            raise ValueError(f"site {name}: unknown keys {sorted(bad)}")
        out[name] = Site(name=name, **merged)
    if not out:
        raise ValueError("no [site.<name>] tables found")
    return out


def load_sites(path):
    if tomllib is None:
        raise RuntimeError("reading sites.toml needs Python >= 3.11 (tomllib)")
    with open(path, "rb") as f:
        return sites_from_dict(tomllib.load(f))


# ----------------------------------------------------------------------------- fingerprints
_ARM_PARTS = {"0xd0c": "Neoverse-N1", "0xd40": "Neoverse-V1", "0xd49": "Neoverse-N2",
              "0xd4f": "Neoverse-V2", "0xd8e": "Neoverse-N3", "0xd84": "Neoverse-V3",
              "0xd0b": "Cortex-A76", "0xd41": "Cortex-A78"}


def cpu_model():
    try:
        txt = open("/proc/cpuinfo").read()
    except OSError:
        return platform.processor() or "unknown"
    info = {}
    for line in txt.splitlines():
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            info.setdefault(k, v)
    if "model name" in info:
        return info["model name"]
    if "CPU part" in info:
        part = info["CPU part"].lower()
        return f"{_ARM_PARTS.get(part, 'ARM part ' + part)} (implementer {info.get('CPU implementer', '?')})"
    return platform.processor() or "unknown"


def _pkg_versions(names=("numpy", "scipy", "pyscf", "h5py")):
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def _blas_info():
    """BLAS name/version from numpy's build config and the OpenBLAS kernel actually selected."""
    info = {"name": None, "version": None, "core": None}
    try:
        import numpy as np
        cfg = np.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        info["name"], info["version"] = blas.get("name"), blas.get("version")
    except Exception:
        return info
    import ctypes
    try:
        libs = {ln.split()[-1] for ln in open("/proc/self/maps") if "openblas" in ln.lower() and "/" in ln}
    except OSError:
        libs = set()
    for lib in sorted(libs):
        try:
            dll = ctypes.CDLL(lib)
        except OSError:
            continue
        for sym in ("scipy_openblas_get_corename64_", "scipy_openblas_get_corename",
                    "openblas_get_corename64_", "openblas_get_corename"):
            fn = getattr(dll, sym, None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                info["core"] = fn().decode()
                return info
    return info


# orchestration modules do not change the numbers of a trajectory and are left out of the hash
NON_NUMERIC_MODULES = {"__init__.py", "campaign.py", "coord.py", "siteagent.py", "sites.py", "transport.py"}


def source_hash(pkg_dir=None):
    """sha256 over the package's numerical *.py files (name + content), independent of git metadata."""
    pkg_dir = pkg_dir or os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for fn in sorted(os.listdir(pkg_dir)):
        if fn.endswith(".py") and fn not in NON_NUMERIC_MODULES:
            h.update(fn.encode() + b"\0")
            with open(os.path.join(pkg_dir, fn), "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def code_commit(pkg_dir=None):
    root = os.path.dirname(os.path.dirname(pkg_dir or os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(root, ".deployed_commit")
    if os.path.exists(p):
        return open(p).read().strip()
    head = os.path.join(root, ".git", "HEAD")
    try:
        ref = open(head).read().strip()
        if ref.startswith("ref: "):
            return open(os.path.join(root, ".git", ref[5:])).read().strip()[:12]
        return ref[:12]
    except OSError:
        return None


NUMERIC_FIELDS = ("arch", "cpu_model", "blas_core", "numpy", "scipy", "pyscf", "source_hash")


def numerics_key(fp):
    s = json.dumps([fp.get(k) for k in NUMERIC_FIELDS])
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def fingerprint(numeric=True):
    """Environment fingerprint as a flat JSON-serialisable dict.

    ``numeric=False`` skips importing numpy (BLAS fields are then None) for stdlib-only callers.
    """
    try:
        osname = platform.freedesktop_os_release().get("PRETTY_NAME")
    except (OSError, AttributeError):
        osname = platform.platform()
    try:
        naff = len(os.sched_getaffinity(0))
    except AttributeError:
        naff = os.cpu_count()
    fp = {
        "hostname": socket.gethostname(),
        "arch": platform.machine(),
        "cpu_model": cpu_model(),
        "n_cpu": os.cpu_count(),
        "n_affinity": naff,
        "os": osname,
        "kernel": platform.release(),
        "python": platform.python_version(),
        **_pkg_versions(),
        "source_hash": source_hash(),
        "commit": code_commit(),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "openblas_coretype_env": os.environ.get("OPENBLAS_CORETYPE"),
    }
    b = _blas_info() if numeric else {"name": None, "version": None, "core": None}
    fp.update(blas_name=b["name"], blas_version=b["version"], blas_core=b["core"])
    fp["numerics_key"] = numerics_key(fp)
    return fp


if __name__ == "__main__":
    print(json.dumps(fingerprint(), indent=1))
