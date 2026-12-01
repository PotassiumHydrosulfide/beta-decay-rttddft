"""Phase 1 regression tests: 1D FCI models (A0/A/B), sampling, constrained Ehrenfest."""
import os

import numpy as np
import pytest

from betadecay_rt import model1d as m
from betadecay_rt import sampling as s

ROOT = os.path.join(os.path.dirname(__file__), "..")
LEG = os.path.join(ROOT, "data", "legacy")


@pytest.fixture(scope="module")
def ht_box():
    return m.build_grid(m.ht_model(), 0.8, 4.0, 0.01)


def test_ci_matches_predecessor():
    for name, f in (("HT", "ht_631g.npz"), ("H2T+", "h2t_631g.npz")):
        d = np.load(os.path.join(LEG, f))
        mod = m.get_model(name)
        for i in (0, len(d["R_bohr"]) // 2, len(d["R_bohr"]) - 1):
            Hp, Hd = m.ci_matrices(mod, d["R_bohr"][i])
            ep, vp = np.linalg.eigh(Hp)
            ed, vd = np.linalg.eigh(Hd)
            assert abs(ep[0] - d["U_parent"][i]) < 1e-10
            assert np.allclose(np.sort(ed), np.sort(d["U_daughter"][i]), atol=1e-10)
            assert np.allclose(np.sort(np.abs(vd.T @ vp[:, 0])), np.sort(np.abs(d["a"][i])), atol=1e-10)


def test_h2t_r_eq():
    from scipy.optimize import minimize_scalar
    def E(r):
        Hp, _ = m.ci_matrices(m.h2t_model(r), np.sqrt(3) * r / 2)
        return np.linalg.eigvalsh(Hp)[0]
    r = minimize_scalar(E, bounds=(1.55, 1.7), method="bounded", options=dict(xatol=1e-7)).x
    assert abs(r - m.H2T_R_EQ) < 1e-5


def test_a0_reproduces_term_paper():
    # term paper Table 2: <R>(80 a.u.) for recoil -, 0, +
    for name, f, ref in (("HT", "ht_631g.npz", (1.69, 1.97, 2.36)), ("H2T+", "h2t_631g.npz", (1.55, 1.91, 2.34))):
        vals = [m.a0_predecessor(os.path.join(LEG, f), name, k)[1][-1] for k in (-1, 0, 1)]
        assert np.allclose(vals, ref, atol=0.006)


def test_A_coupled_vs_A0(ht_box):
    a = m.propagate_A(ht_box, 80.0, absorb_width=1e-9, R_cut=99)
    assert abs(a["mean_R"][-1] - 1.971) < 0.005
    assert abs(a["pop"][0][0] - 0.576) < 0.001          # FCI channel 0 weight 57.6 %
    assert abs(a["norm"][-1] - 1) < 1e-6


def test_wigner_1d_exact_marginal():
    ht_box = m.build_grid(m.ht_model(), 0.4, 25.0, 0.01)   # production grid (chi negligible at the ends)
    E0, chi = m.ground_state(ht_box.R, ht_box.Up, ht_box.model.mu_p)
    R0, P0, info = s.wigner_1d(ht_box.R, chi, 50000, np.random.default_rng(0))
    dR = ht_box.R[1] - ht_box.R[0]
    Rm = (chi ** 2 * ht_box.R).sum() * dR
    p2 = (np.gradient(chi, dR) ** 2).sum() * dR
    assert info["marginal_err"] < 1e-6 and abs(info["norm"] - 1) < 1e-6 and info["tail"] < 1e-6
    assert abs(R0.mean() - Rm) < 0.003 and abs(np.mean(P0 ** 2) / p2 - 1) < 0.03
    R1, P1, _ = s.wigner_1d(ht_box.R, chi, 100, np.random.default_rng(5))   # one stratified block
    assert abs(R1.mean() - Rm) < 0.006


def test_B_energy_and_short_time(ht_box):
    E0, chi = m.ground_state(ht_box.R, ht_box.Up, ht_box.model.mu_p)
    R0, P0, _ = s.wigner_1d(ht_box.R, chi, 300, np.random.default_rng(1))
    b = m.propagate_B(ht_box, R0, P0, 80.0, dt=0.05)
    assert np.abs(b["dE"]).max() < 1e-5
    assert abs(b["mean_R"][-1] - 1.97) < 0.08             # close to A at 2 fs
    assert abs(b["pop"][0][:, 0].mean() - 0.576) < 0.02


def test_recoil_distribution():
    p, T = s.sample_recoil(50000, np.random.default_rng(2))
    pm = np.linalg.norm(p, axis=1)
    assert pm.max() < m.P_RECOIL_MAX + 0.05
    assert abs(T.mean() - 5.7) < 0.1                        # mean beta energy of tritium, keV


def test_harmonic_wigner_diatomic():
    mu_a, mu_b, k = 1836.15, 5496.92, 0.37
    M = np.array([mu_a, mu_b])
    X0 = np.array([[0, 0, 0.0], [0, 0, 1.4]])
    H = np.zeros((6, 6))
    H[2, 2] = H[5, 5] = k; H[2, 5] = H[5, 2] = -k
    X, P = s.harmonic_wigner(X0, M, H, 40000, np.random.default_rng(3), n_skip=5)
    mu = mu_a * mu_b / (mu_a + mu_b)
    w = np.sqrt(k / mu)
    R = X[:, 1, 2] - X[:, 0, 2]
    assert abs(R.var() / (1 / (2 * mu * w)) - 1) < 0.03


def test_constrained_ehrenfest_and_restart(tmp_path):
    from betadecay_rt import checkpoint as ck
    from betadecay_rt.ehrenfest import EhrenfestRun
    from betadecay_rt.hamiltonian import Hamiltonian
    from betadecay_rt.pair import build_pair
    from betadecay_rt.propagate import state_from_mos
    mod = m.h2t_model()
    atoms = [("H", tuple(x)) for x in mod.coords(1.40)]
    pair = build_pair(atoms, mod.decay_index, "6-31g", charge=1, unit="Bohr", decay_basis="parent")

    def fresh():
        hp = Hamiltonian(pair.parent, xc="hf"); hp.mf.kernel()
        hd = Hamiltonian(pair.daughter, xc="hf")
        st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
        v = (3.0 / mod.mu_d) * mod.U + 1e-3          # off-line part must be projected away
        return hd, EhrenfestRun(hd, st, pair.daughter.atom_coords(), v, mod.masses_d, 0.05, n_e=10, U=mod.U)

    hd, run = fresh()
    E0 = run.total_energy()
    for _ in range(20):
        run.step()
    d = run.R - mod.base
    q = np.sum(mod.masses_d[:, None] * d * mod.U) / mod.mu_d
    assert np.allclose(d, q * mod.U, atol=1e-9)            # stays on the line (input rounded to 1e-10)
    assert abs(run.total_energy() - E0) < 2e-4
    ck.save(str(tmp_path / "c.h5"), run, step=20)
    hd2 = Hamiltonian(pair.daughter, xc="hf")
    run2, _ = ck.restore(str(tmp_path / "c.h5"), hd2)
    for _ in range(5):
        run.step(); run2.step()
    assert np.allclose(run.R, run2.R, atol=1e-12) and run2.U is not None


def test_fssh_edc_short():
    ht_box = m.build_grid(m.ht_model(), 0.4, 25.0, 0.01)
    E0, chi = m.ground_state(ht_box.R, ht_box.Up, ht_box.model.mu_p)
    R0, P0, _ = s.wigner_1d(ht_box.R, chi, 200, np.random.default_rng(4))
    f = m.propagate_FSSH(ht_box, R0, P0, 80.0, dt=0.05, edc=0.1, seed=0)
    nohop = f["nhop"][-1] == 0
    assert np.abs(f["dE"][:, nohop]).max() < 1e-5
    assert np.abs(f["dE"]).max() < 2e-3       # a hop between half kicks costs O(dt * dF)
    assert abs((f["act"][0] == 0).mean() - 0.576) < 0.06    # initial channel ~ projection weight
    assert abs(f["mean_R"][-1] - 1.97) < 0.08
