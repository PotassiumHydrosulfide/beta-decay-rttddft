"""Orbital-based complex exchange (Hamiltonian k_mode="orbital") equals the density path."""
import numpy as np
import pytest

from betadecay_rt import EhrenfestRun, Hamiltonian, build_pair, density_ao, state_from_mos
from betadecay_rt.propagate import orbitals_ao

HTO = [("O", (0, 0, 0.117)), ("H", (0, 0.757, -0.469)), ("H", (0, -0.757, -0.469))]


def _state(xc, restricted, seed=3, theta=0.5):
    pair = build_pair(HTO, 2, "6-31g")
    hp = Hamiltonian(pair.parent, xc=xc, df=True, restricted=restricted); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc=xc, df=True, restricted=restricted)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    rng = np.random.default_rng(seed)
    n = st.C[0].shape[0]
    for s in range(len(st.C)):
        H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        e, V = np.linalg.eigh((H + H.conj().T) / (2 * np.sqrt(n)))
        st.C[s] = (V * np.exp(-1j * theta * e)) @ V.conj().T @ st.C[s]
    return pair, hd, st


@pytest.mark.parametrize("xc", ["HF", "pbe0", "cam-b3lyp"])
@pytest.mark.parametrize("restricted", [True, False])
def test_orbital_k_matches_density_path(xc, restricted):
    _, hd, st = _state(xc, restricted)
    P, orbs = density_ao(hd, st), orbitals_ao(hd, st)
    assert np.abs(P.imag).max() > 0.1
    hd.k_mode = "density"; F0, E0 = hd.fock_energy(P)
    hd.k_mode = "orbital"; F1, E1 = hd.fock_energy(P, orbs=orbs)
    assert np.abs(F1 - F0).max() < 1e-10
    assert abs(E1 - E0) < 1e-10


def test_to_orth_unrestricted_matches_einsum():
    _, hd, st = _state("pbe0", False)
    F, _ = hd.fock_energy(density_ao(hd, st))
    ref = np.einsum("pi,spq,qj->sij", hd.X, F, hd.X)
    assert np.abs(hd.to_orth(F) - ref).max() < 1e-12


def test_orbital_k_ehrenfest_trajectory_identical():
    out = {}
    for mode in ("density", "orbital"):
        pair, _, _ = _state("pbe0", False)
        hp = Hamiltonian(pair.parent, xc="pbe0", df=True, restricted=False); hp.mf.kernel()
        hd = Hamiltonian(pair.daughter, xc="pbe0", df=True, restricted=False, k_mode=mode)
        st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
        run = EhrenfestRun(hd, st, pair.daughter.atom_coords(), np.zeros((3, 3)), pair.masses_daughter,
                           0.1, n_e=5, tol=1e-7)
        for _ in range(4):
            run.step()
        out[mode] = (run.R.copy(), run.total_energy())
    assert np.abs(out["density"][0] - out["orbital"][0]).max() < 1e-10
    assert abs(out["density"][1] - out["orbital"][1]) < 1e-9
