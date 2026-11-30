"""Phase 0 regression tests (fast, < 1 min). Run: uv run pytest -q"""
import os

import numpy as np
import pytest

from betadecay_rt import (EhrenfestRun, Hamiltonian, at_geometry, build_pair, density_ao,
                          energy_gradient, run_fixed, state_from_mos)
from betadecay_rt.analysis import dipole, survival_probability
from betadecay_rt.constants import M_HE3, M_T
from betadecay_rt.propagate import refresh

DATA = os.path.join(os.path.dirname(__file__), "data")
HT = [("H", (0, 0, 0)), ("H", (0, 0, 0.741))]
HTO = [("O", (0, 0, 0.117)), ("H", (0, 0.757, -0.469)), ("H", (0, -0.757, -0.469))]


def _quench(atoms, didx, basis, xc, **kw):
    pair = build_pair(atoms, didx, basis, decay_basis=kw.pop("decay_basis", "union"))
    hp = Hamiltonian(pair.parent, xc=xc, **kw); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc=xc, **kw)
    return pair, hp, hd, state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)


def test_pair_basis_and_charges():
    pair = build_pair(HTO, 2, "6-31g")
    zp, zd = pair.parent.atom_charges(), pair.daughter.atom_charges()
    assert list(zp) == [8, 1, 1] and list(zd) == [8, 1, 2]
    assert pair.daughter.charge == pair.parent.charge + 1
    assert pair.parent.nao == pair.daughter.nao                     # common basis
    np.testing.assert_allclose(pair.parent.intor("int1e_ovlp"), pair.daughter.intor("int1e_ovlp"))
    assert pair.masses_parent[2] == M_T and pair.masses_daughter[2] == M_HE3
    # predecessor convention: H 6-31G only on the decay centre
    assert build_pair(HT, 1, "6-31g", decay_basis="parent").daughter.nao == 4


@pytest.mark.parametrize("xc", ["HF", "pbe0"])
def test_ground_state_is_stationary(xc):
    pair = build_pair(HT, 1, "6-31g")
    hp = Hamiltonian(pair.parent, xc=xc); hp.mf.kernel()
    st = state_from_mos(hp, hp.mf.mo_coeff, hp.mf.mo_occ)
    P0 = density_ao(hp, st)
    rows, _ = run_fixed(hp, st, 0.1, 50)
    assert abs(rows[0]["E"] - hp.mf.e_tot) < 1e-10
    assert np.abs(density_ao(hp, st) - P0).max() < 1e-6
    assert abs(rows[-1]["E"] - rows[0]["E"]) < 1e-10


def test_quench_energy_conservation_second_order():
    drifts = []
    for dt in (0.1, 0.05):
        _, _, hd, st = _quench(HT, 1, "6-31g", "pbe0")
        rows, _ = run_fixed(hd, st, dt, int(round(20 / dt)), tol=1e-9)
        E = np.array([r["E"] for r in rows])
        drifts.append(E.max() - E.min())
    assert drifts[0] < 5e-4
    assert 3.0 < drifts[0] / drifts[1] < 5.0          # O(dt^2)


def test_survival_probability_HT_631G():
    pair = build_pair(HT, 1, "6-31g", decay_basis="parent")
    hp = Hamiltonian(pair.parent, xc="HF"); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc="HF"); hd.mf.kernel()
    occ = lambda mf: mf.mo_coeff[:, mf.mo_occ > 0]
    p0 = survival_probability(occ(hd.mf), occ(hp.mf), hd.S)
    assert 0.55 < p0 < 0.68                              # FCI (nuclear-averaged): 0.576


@pytest.mark.parametrize("xc,df,restricted", [("HF", False, True), ("pbe0", False, True),
                                              ("camb3lyp", True, True), ("pbe0", True, False)])
def test_forces_match_finite_difference(xc, df, restricted):
    _, _, hd, st = _quench(HTO, 2, "6-31g", xc, df=df, restricted=restricted)
    run_fixed(hd, st, 0.1, 20)
    P = density_ao(hd, st); F = refresh(hd, st)
    assert np.abs(P.imag).max() > 0.1
    g = energy_gradient(hd, P, F, grid_response=True)
    X0, h = hd.mol.atom_coords(), 1e-4
    for a, x in [(0, 2), (2, 1)]:
        E = []
        for s in (+1, -1):
            Xs = X0.copy(); Xs[a, x] += s * h
            hs = Hamiltonian(at_geometry(hd.mol, Xs), xc=xc, df=df, restricted=restricted)
            E.append(hs.fock_energy(density_ao(hs, st))[1])
        assert abs(g[a, x] - (E[0] - E[1]) / (2 * h)) < 1e-7


def test_ehrenfest_energy_conservation():
    pair, _, hd, st = _quench(HT, 1, "6-31g", "HF")
    run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), np.zeros((2, 3)), pair.masses_daughter,
                       0.05, n_e=4)
    rows = run.run(200)                                  # 40 a.u.
    Et = np.array([r["E_tot"] for r in rows])
    assert Et.max() - Et.min() < 1e-5
    r = [np.linalg.norm(rw["R"][1] - rw["R"][0]) for rw in rows]
    assert r[-1] > r[0] + 0.1                            # the bond stretches after the quench


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "tides_reference.npz")),
                    reason="run scripts/phase0/tides_regression.py first")
def test_matches_tides_reference():
    ref = np.load(os.path.join(DATA, "tides_reference.npz"))
    for xc in ["HF", "pbe0"]:
        _, _, hd, st = _quench(HTO, 2, "6-31g", xc)
        rows, _ = run_fixed(hd, st, 0.1, 200, tol=1e-10,
                            observe=lambda h, s, P: {"mu": dipole(h.mol, P)})
        np.testing.assert_allclose([r["E"] for r in rows], ref[f"fixed_{xc}_E"], atol=1e-9)
        np.testing.assert_allclose([r["mu"] for r in rows], ref[f"fixed_{xc}_mu"], atol=1e-8)


def test_cfm4_is_fourth_order_and_beats_magnus2():
    pair = build_pair(HT, 1, "6-31g", decay_basis="parent")
    hp = Hamiltonian(pair.parent, xc="HF"); hp.mf.kernel()

    def mu_end(method, dt, T=8.0):
        hd = Hamiltonian(pair.daughter, xc="HF")
        st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
        rows, _ = run_fixed(hd, st, dt, int(round(T / dt)), tol=1e-12, method=method,
                            observe=lambda h, s, P: {"mu": dipole(h.mol, P)})
        return rows[-1]["mu"]
    ref = mu_end("cfm4", 0.0125)
    e4 = [np.abs(mu_end("cfm4", dt) - ref).max() for dt in (0.4, 0.2)]
    e2 = np.abs(mu_end("magnus2", 0.05) - ref).max()
    assert 10.0 < e4[0] / e4[1] < 20.0                    # ~2^4
    assert e4[1] < e2                                      # cfm4 at dt=0.2 beats magnus2 at dt=0.05


def test_magnus2_is_time_symmetric_cfm4_drifts():
    """Magnus-2 (implicit midpoint) conserves the HF energy to round-off; the extrapolation-based
    CFM4 is not time symmetric and shows a secular drift (documented limitation, Phase 0)."""
    pair, _, hd, st = _quench(HT, 1, "6-31g", "HF")
    run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), np.zeros((2, 3)), pair.masses_daughter,
                       0.2, n_e=2, tol=1e-12)
    Et = np.array([r["E_tot"] for r in run.run(100)])           # 40 a.u.
    assert Et.max() - Et.min() < 1e-5
    _, _, hd, st = _quench(HT, 1, "6-31g", "HF")
    rows, _ = run_fixed(hd, st, 0.2, 200, tol=1e-12, method="cfm4")
    assert rows[-1]["E"] - rows[0]["E"] < -1e-3
