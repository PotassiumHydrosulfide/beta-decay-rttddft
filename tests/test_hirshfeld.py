"""Hirshfeld charges / spin populations (phase 2 default charge analysis)."""
import numpy as np
from pyscf import gto

from betadecay_rt.analysis import hirshfeld
from betadecay_rt.hamiltonian import Hamiltonian


def _ham(restricted, charge=1, spin=0):
    mol = gto.M(atom="O 0 0 0; H 0 0 1.8; He 1.7 0 -0.5", unit="Bohr", basis="6-31g", charge=charge,
                spin=spin, verbose=0)
    h = Hamiltonian(mol, xc="pbe0", df=True, restricted=restricted, max_memory=1000)
    h.mf.verbose = 0
    h.mf.kernel()
    return h


def test_hirshfeld_closed_shell_sums():
    h = _ham(True)
    q, s, ne = hirshfeld(h.mol, h.mf.grids, h.mf.make_rdm1())
    assert abs(ne - h.mol.nelectron) < 2e-3
    assert abs(q.sum() - 1.0) < 2e-3
    assert np.allclose(s, 0.0)
    # complex density with an antisymmetric imaginary part gives the same populations
    P = h.mf.make_rdm1().astype(complex)
    A = np.random.default_rng(0).normal(size=P.shape) * 1e-2
    q2, _, _ = hirshfeld(h.mol, h.mf.grids, P + 1j * (A - A.T))
    assert np.allclose(q, q2, atol=1e-12)


def test_hirshfeld_open_shell_spin():
    h = _ham(False, charge=0, spin=1)
    q, s, ne = hirshfeld(h.mol, h.mf.grids, h.mf.make_rdm1())
    assert abs(q.sum()) < 2e-3
    assert abs(s.sum() - 1.0) < 2e-3
