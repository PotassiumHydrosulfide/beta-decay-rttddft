"""Checkpoint/restart and campaign-worker tests (fast). Run: uv run pytest -q tests/test_campaign.py"""
import csv
import os

import h5py
import numpy as np
import pytest

from betadecay_rt import EhrenfestRun, Hamiltonian, build_pair, state_from_mos
from betadecay_rt import campaign as cg
from betadecay_rt import checkpoint as ck

HT = [("H", (0, 0, 0)), ("H", (0, 0, 0.741))]


def _start(xc, df):
    pair = build_pair(HT, 1, "6-31g")
    hp = Hamiltonian(pair.parent, xc=xc, df=df); hp.mf.kernel()
    hd = Hamiltonian(pair.daughter, xc=xc, df=df)
    st = state_from_mos(hd, hp.mf.mo_coeff, hp.mf.mo_occ)
    v = np.array([[0.0, 0.0, -2e-4], [0.0, 0.0, 3e-4]])
    return pair, EhrenfestRun(hd, st, pair.daughter.atom_coords(), v, pair.masses_daughter, 0.1, n_e=3,
                              grid_response=(xc != "HF"))


@pytest.mark.parametrize("xc,df", [("HF", False), ("pbe0", True)])
def test_checkpoint_restart_is_exact(tmp_path, xc, df):
    _, ref = _start(xc, df)
    for _ in range(8):
        ref.step()
    pair, a = _start(xc, df)
    for _ in range(4):
        a.step()
    p = str(tmp_path / "c.h5")
    ck.save(p, a, step=4)
    b, meta = ck.restore(p, Hamiltonian(pair.daughter, xc=xc, df=df))
    assert meta["step"] == 4 and b.nfock == a.nfock
    for _ in range(4):
        b.step()
    np.testing.assert_allclose(b.R, ref.R, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b.v, ref.v, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b.st.C[0], ref.st.C[0], rtol=0, atol=1e-10)
    assert abs(b.total_energy() - ref.total_energy()) < 1e-11
    assert b.nfock == ref.nfock


def test_checkpoint_keeps_previous(tmp_path):
    _, a = _start("HF", False)
    p = str(tmp_path / "c.h5")
    ck.save(p, a, step=0); a.step(); ck.save(p, a, step=1)
    assert ck.read_meta(p)["step"] == 1 and ck.read_meta(p + ".prev")["step"] == 0
    os.remove(p)
    assert ck.latest(p) == p + ".prev"


def _mk(cdir, **kw):
    kw = dict(basis="6-31g", xc="HF", df=False, dt=0.1, n_e=4, t_fs=0.1, grid_response=False,
              obs_every_au=0.4, seed=3) | kw
    cg.init_campaign(str(cdir), "HT", kw.pop("n", 1), **kw)
    return str(cdir)


def _obs(cdir, tid="t0000"):
    with h5py.File(os.path.join(cdir, "traj", tid, "obs.h5")) as f:
        return {k: f[k][()] for k in f}


def test_resume_matches_uninterrupted(tmp_path):
    a, b = _mk(tmp_path / "a"), _mk(tmp_path / "b")
    assert cg.run_trajectory(a, cg.load_manifest(a)[0], ckpt_wall_s=1e9) == "done"
    rb = cg.load_manifest(b)[0]
    assert cg.run_trajectory(b, rb, max_steps=3) == "stopped"
    # simulate a crash between the observable flush and the next checkpoint: stray rows
    o = _obs(b)
    cg._obs_append(os.path.join(b, "traj", "t0000", "obs.h5"), [{k: v[-1] for k, v in o.items()}] * 2)
    assert cg.run_trajectory(b, rb, max_steps=4) == "stopped"
    assert cg.run_trajectory(b, rb) == "done"
    oa, ob = _obs(a), _obs(b)
    assert set(oa) == set(ob) and len(oa["t"]) == len(ob["t"]) == 11
    for k in oa:
        np.testing.assert_allclose(ob[k], oa[k], rtol=0, atol=1e-10, err_msg=k)


def test_run_main_completes_and_isolates_failures(tmp_path):
    c = _mk(tmp_path / "c", n=3)
    rows = cg.load_manifest(c)
    rows[1]["basis"] = "no-such-basis"
    with open(os.path.join(c, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cg.MANIFEST_FIELDS); w.writeheader(); w.writerows(rows)
    assert cg.run_main(c, slots=2, threads=1, ckpt_wall_s=1e9) == cg.RC_COMPLETE
    st = {t: s for t, s, *_ in cg.status(c)}
    assert st == {"t0000": "DONE", "t0001": "FAILED", "t0002": "DONE"}
    assert cg.run_main(c, slots=2, threads=1, ckpt_wall_s=1e9) == cg.RC_ALREADY
    ev = open(os.path.join(c, "events.csv")).read()
    assert "campaign_complete" in ev and "traj_failed" in ev
