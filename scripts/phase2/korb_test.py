#!/usr/bin/env python
"""Validate and time the orbital exchange path (Hamiltonian k_mode="orbital") against the
density path (k_mode="density").

  equiv : F and E from both paths for a complex (rotated) state; per-build timing split into
          J / XC / K; time of one nuclear gradient
  dyn   : short Ehrenfest run from a campaign init (same settings as production) with each path;
          compares nuclear coordinates and total energy, reports s/step and Fock builds/step

Writes one JSON per invocation to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _parent_setup(system, xc, restricted, max_memory, data_dir):
    from betadecay_rt import Hamiltonian, build_pair, state_from_mos
    from betadecay_rt.systems import PHASE2_BASIS
    d = np.load(os.path.join(data_dir, f"parent_{system}.npz"))
    atoms = [(str(s), tuple(x)) for s, x in zip(d["symbols"], d["coords"])]
    pair = build_pair(atoms, int(d["decay_index"]), PHASE2_BASIS[system], unit="Bohr",
                      decay_basis="union", max_memory=max_memory)
    hd = Hamiltonian(pair.daughter, xc=xc, df=True, restricted=restricted, max_memory=max_memory)
    hp = Hamiltonian(pair.parent, xc=xc, df=True, restricted=restricted, max_memory=max_memory)
    hp.mf.kernel()
    assert hp.mf.converged
    return hd, state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)


def _rotate(hd, st, seed, theta=0.6):
    """Random unitary exp(-i theta H) applied to the orthonormal orbitals of each spin block."""
    rng = np.random.default_rng(seed)
    n = st.C[0].shape[0]
    for s in range(len(st.C)):
        H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        H = (H + H.conj().T) / (2 * np.sqrt(n))
        e, V = np.linalg.eigh(H)
        st.C[s] = (V * np.exp(-1j * theta * e)) @ V.conj().T @ st.C[s]
    return st


def _tmin(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return min(ts), float(np.median(ts)), out


def equiv(a):
    from betadecay_rt.forces import energy_gradient
    from betadecay_rt.propagate import density_ao, orbitals_ao
    restricted = not a.uks
    hd, st = _parent_setup(a.system, a.xc, restricted, a.max_memory, a.data_dir)
    st = _rotate(hd, st, a.seed)
    P, orbs = density_ao(hd, st), orbitals_ao(hd, st)
    hd.k_mode = "density"
    t_old, t_old_med, (F0, E0) = _tmin(lambda: hd.fock_energy(P), a.nrep)
    hd.k_mode = "orbital"
    t_new, t_new_med, (F1, E1) = _tmin(lambda: hd.fock_energy(P, orbs=orbs), a.nrep)
    # component timings of the orbital path
    mf, mol = hd.mf, hd.mol
    Rtot = P.real if restricted else P.real[0] + P.real[1]
    t_j, _, _ = _tmin(lambda: mf.get_j(mol, Rtot), a.nrep)
    if hd.is_dft:
        f = (lambda: mf._numint.nr_rks(mol, mf.grids, mf.xc, P.real)) if restricted else \
            (lambda: mf._numint.nr_uks(mol, mf.grids, mf.xc, P.real))
        t_xc, _, _ = _tmin(f, a.nrep)
    else:
        t_xc = 0.0
    t_k, _, _ = _tmin(lambda: hd._k_orb(orbs), a.nrep)
    t_g, _, _ = _tmin(lambda: energy_gradient(hd, P, F1, grid_response=True), max(1, a.nrep // 2))
    # AO evaluation on the grid alone (what an AO-value cache would save per XC call)
    if hd.is_dft:
        ao_deriv = 1 if mf._numint._xc_type(mf.xc) == "GGA" else 0
        def _ao_only():
            n = 0
            for ao, mask, weight, coords in mf._numint.block_loop(mol, mf.grids, mol.nao_nr(), ao_deriv,
                                                                   max_memory=mf.max_memory):
                n += weight.size
            return n
        t_ao, _, ngrid = _tmin(_ao_only, a.nrep)
    else:
        t_ao, ngrid = 0.0, 0
    Fo = F1
    t_orth, _, _ = _tmin(lambda: hd.to_orth(Fo), a.nrep)
    from pyscf import lib as _lib
    t_orth_old, _, _ = (_tmin(lambda: np.einsum("pi,spq,qj->sij", hd.X, Fo, hd.X), 1) if Fo.ndim == 3
                        else (0.0, 0.0, None))
    return dict(part="equiv", system=a.system, xc=a.xc, uks=int(a.uks), nao=int(mol.nao_nr()),
                naux=int(mf.with_df.get_naoaux()), nocc=[int(c.shape[1]) for c in st.C],
                max_imP=float(np.abs(P.imag).max()), max_dF=float(np.abs(F1 - F0).max()),
                dE=float(E1 - E0), E=float(E0), t_density=t_old, t_density_med=t_old_med,
                t_orbital=t_new, t_orbital_med=t_new_med, speedup=t_old / t_new,
                t_j=t_j, t_xc=t_xc, t_k=t_k, t_grad=t_g, t_aoeval=t_ao, ngrid=int(ngrid),
                t_to_orth=t_orth, t_to_orth_einsum=t_orth_old)


def dyn(a):
    from betadecay_rt import Hamiltonian, build_pair, state_from_mos
    from betadecay_rt.ehrenfest import EhrenfestRun
    import csv
    rows = {r["traj_id"]: r for r in csv.DictReader(open(os.path.join(a.campaign, "manifest.csv")))}
    row = rows[a.traj]
    init = np.load(os.path.join(a.campaign, "init", f"{a.traj}.npz"))
    atoms = [(str(s), tuple(x)) for s, x in zip(init["symbols"], init["coords"])]
    restricted = bool(int(row["restricted"]))
    pair = build_pair(atoms, int(init["decay_index"]), row["basis"], charge=int(init["charge"]),
                      decay_basis=str(init["decay_basis"]), unit="Bohr", max_memory=a.max_memory)
    out = dict(part="dyn", traj=a.traj, uks=int(not restricted), nsteps=a.nsteps)
    traces = {}
    for mode in a.modes.split(","):
        hd = Hamiltonian(pair.daughter, xc=row["xc"], df=True, restricted=restricted,
                         max_memory=a.max_memory, k_mode=mode)
        st = state_from_mos(hd, init["mo_coeff"], init["mo_occ"])
        U = init["U"] if "U" in init.files else None
        t0 = time.perf_counter()
        run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), init["vel"], pair.masses_daughter,
                           float(row["dt"]), n_e=int(row["n_e"]), grid_response=bool(int(row["grid_response"])),
                           method=row["method"], tol=float(row["tol"]), U=U)
        t_init = time.perf_counter() - t0
        E0 = run.total_energy(); nf0 = run.nfock
        R, E = [run.R.copy()], [E0]
        t0 = time.perf_counter()
        for _ in range(a.nsteps):
            run.step(); R.append(run.R.copy()); E.append(run.total_energy())
        wall = time.perf_counter() - t0
        traces[mode] = (np.array(R), np.array(E))
        np.savez(a.out.replace(".json", f"_{mode}.npz"), R=traces[mode][0], E=traces[mode][1])
        out[mode] = dict(s_per_step=wall / a.nsteps, t_init=t_init, fock_per_step=(run.nfock - nf0) / a.nsteps,
                         max_dE=float(np.abs(np.array(E) - E0).max()))
        print(mode, out[mode], flush=True)
    if "density" in traces and "orbital" in traces:
        out["max_dR"] = float(np.abs(traces["density"][0] - traces["orbital"][0]).max())
        out["max_dEtot"] = float(np.abs(traces["density"][1] - traces["orbital"][1]).max())
        out["speedup"] = out["density"]["s_per_step"] / out["orbital"]["s_per_step"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["equiv", "dyn"])
    ap.add_argument("--system", default="HTO")
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--uks", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--nrep", type=int, default=3)
    ap.add_argument("--campaign")
    ap.add_argument("--traj")
    ap.add_argument("--nsteps", type=int, default=20)
    ap.add_argument("--modes", default="density,orbital")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "phase2"))
    ap.add_argument("--max-memory", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = equiv(a) if a.part == "equiv" else dyn(a)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
