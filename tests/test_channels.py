"""Channel-resolved initialisation (betadecay_rt.channels) and the campaign start hook."""
import numpy as np
import pytest

from betadecay_rt import model1d as m
from betadecay_rt.channels import channel_state, decay_channels
from betadecay_rt.hamiltonian import make_mf
from betadecay_rt.pair import build_pair


def _ht_pair(R=1.45):
    mod = m.get_model("HT")
    atoms = [("H", tuple(x)) for x in mod.coords(R)]
    return build_pair(atoms, mod.decay_index, "6-31g", charge=0, decay_basis="parent", unit="Bohr")


@pytest.mark.parametrize("xc", ["hf", "pbe0"])
def test_channel_weights_complete(xc):
    pair = _ht_pair()
    chs, tot, Cd, mfd = decay_channels(pair, xc, max_exc=2, wmin=0.0)
    assert abs(tot - 1.0) < 1e-10                      # Cauchy-Binet: complete expansion
    assert abs(sum(c.weight for c in chs) - 1.0) < 1e-10
    assert chs[0].label == "0|0" and 0.5 < chs[0].weight < 0.75


def test_channel_states():
    pair = _ht_pair()
    chs, _, Cd, mfd = decay_channels(pair, "pbe0")
    mo, occ, info = channel_state(pair.daughter, Cd, chs[0], "pbe0", mode="mom")
    assert abs(info["E"] - mfd.e_tot) < 1e-8           # ground channel = daughter ground state
    mo, occ, info = channel_state(pair.daughter, Cd, chs[1], "pbe0", mode="mom")
    assert info["converged"] and info["overlap"] > 0.9
    mf = make_mf(pair.daughter, "pbe0", restricted=False)
    g = mf.get_grad(mo, occ)                           # Delta-SCF state is stationary
    assert np.abs(g).max() < 1e-4
