"""Exact checkpoint / restart of an :class:`~betadecay_rt.ehrenfest.EhrenfestRun` (HDF5).

A checkpoint is written at the end of a nuclear step and holds everything the next step reads:
R, v, the force term ``grad``, the Löwdin-basis orbitals C' with occupations, the electronic time and
energy, and the Fock history (F'(t), F'(t-dt) [, F'(t-2dt)]) used by the Magnus predictor. Restoring
into a Hamiltonian built for the same molecule/basis/functional therefore continues the trajectory
exactly as if it had not been interrupted (identical up to BLAS thread-reduction order).

Writes are atomic: the file is written to ``<path>.tmp``, fsync'ed and renamed; the previous
checkpoint is kept as ``<path>.prev`` and used if ``<path>`` is missing.
"""
from __future__ import annotations

import os

import h5py
import numpy as np

from .ehrenfest import EhrenfestRun
from .propagate import STEPPERS, ElectronState

FORMAT_VERSION = 1
_METHOD_OF = {f: name for name, f in STEPPERS.items()}


def _fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path: str, run: EhrenfestRun, **meta) -> None:
    """Write the dynamical state of ``run`` plus scalar metadata ``meta`` (str/int/float/bool)."""
    st = run.st
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.attrs["format_version"] = FORMAT_VERSION
        for k, v in meta.items():
            f.attrs[k] = v
        f.attrs.update(t=run.t, nfock=run.nfock, dt=run.dt, n_e=run.n_e, tol=run.tol,
                       grid_response=bool(run.grid_response), method=_METHOD_OF[run.stepper],
                       restricted=bool(st.restricted), st_t=st.t, E=st.E, nspin=len(st.C))
        f["R"], f["v"], f["grad"], f["M"] = run.R, run.v, run.grad, run.M[:, 0]
        if getattr(run, "U", None) is not None:
            f["U"] = run.U
        for s, (c, o) in enumerate(zip(st.C, st.occ)):
            f[f"C{s}"], f[f"occ{s}"] = c, o
        for name in ("F_now", "F_prev", "F_prev2"):
            val = getattr(st, name, None)
            if val is not None:
                f[name] = val
    _fsync(tmp)
    if os.path.exists(path):
        os.replace(path, path + ".prev")
    os.replace(tmp, path)


def latest(path: str):
    """Path of the newest complete checkpoint (``path`` or ``path.prev``), or None."""
    for p in (path, path + ".prev"):
        if os.path.exists(p):
            return p
    return None


def read_meta(path: str) -> dict:
    with h5py.File(path, "r") as f:
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}


def restore(path: str, ham) -> tuple[EhrenfestRun, dict]:
    """Rebuild an EhrenfestRun from ``path`` on ``ham`` (a Hamiltonian for the same molecule)."""
    with h5py.File(path, "r") as f:
        a = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}
        if a.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported checkpoint format {a.get('format_version')}")
        nspin = int(a["nspin"])
        C = [f[f"C{s}"][()] for s in range(nspin)]
        occ = [f[f"occ{s}"][()] for s in range(nspin)]
        hist = {n: (f[n][()] if n in f else None) for n in ("F_now", "F_prev", "F_prev2")}
        R, v, grad, M = f["R"][()], f["v"][()], f["grad"][()], f["M"][()]
        U = f["U"][()] if "U" in f else None
    if ham.restricted != bool(a["restricted"]):
        raise ValueError("checkpoint and Hamiltonian disagree on restricted/unrestricted")
    st = ElectronState(C, occ, bool(a["restricted"]), float(a["st_t"]), hist["F_prev"], hist["F_now"],
                       float(a["E"]))
    if hist["F_prev2"] is not None:
        st.F_prev2 = hist["F_prev2"]
    run = EhrenfestRun.__new__(EhrenfestRun)
    run.ham, run.st = ham, st
    run.R, run.v, run.grad, run.M = R, v, grad, M[:, None]
    run.U = U
    run.dt, run.n_e, run.tol = float(a["dt"]), int(a["n_e"]), float(a["tol"])
    run.grid_response = bool(a["grid_response"])
    run.stepper = STEPPERS[a["method"]]
    run.nfock, run.t = int(a["nfock"]), float(a["t"])
    run._set_R(run.R)
    return run, a
