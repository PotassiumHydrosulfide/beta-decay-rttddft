"""Channel-resolved initialisation after the sudden beta decay (Phase 1 follow-up, Phase 2 design).

Phase 1 showed that the branching of the fragments is fixed at the decay instant (sudden
projection) and that Ehrenfest dynamics from the sudden (mixed) state loses it.  Here the decayed
parent Kohn-Sham determinant is expanded in daughter determinants and every trajectory starts in
ONE daughter configuration.

Expansion
---------
Closed-shell parent determinant |Phi_p> with occupied orbitals C_p (AO, parent basis); daughter
orbitals C_d (AO, daughter basis, all MOs).  With the cross overlap S_dp and
O = C_d^T S_dp C_p,occ  (nmo_d x nocc), the amplitude of the daughter spin-orbital determinant with
alpha string I and beta string J is  det(O[I]) det(O[J])  (each string = nocc daughter MOs).
By Cauchy-Binet sum_I det(O[I])^2 = det(O^T O) = 1 when the daughter MOs span the parent space
(shared/union basis), so the channel weights below sum to one over all strings.

A *channel* is an unordered pair {I, J}; its weight is d_I^2 d_J^2 (I == J, closed shell) or
2 d_I^2 d_J^2 (I != J, the singlet and the M_S = 0 triplet component share it; the initial state
is the single broken-symmetry determinant |I_alpha J_beta>).  Strings are enumerated up to
``max_exc`` excitations from the daughter ground string.

Initial state per channel: ``frozen`` = the daughter ground-state orbitals with the channel
occupation (no relaxation), or ``mom`` = UKS/UHF Delta-SCF with maximum-overlap occupation,
started from the frozen determinant (same functional, grid and DF settings as the propagation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from pyscf import gto, scf

from .hamiltonian import make_mf


@dataclass
class Channel:
    I: tuple                 # alpha string (daughter MO indices)
    J: tuple                 # beta string
    weight: float
    label: str = ""
    extra: dict = field(default_factory=dict)


def _strings(nocc, nmo, max_exc):
    """All alpha strings up to ``max_exc`` (<= 2) excitations from the ground string, as an
    (nstr, nocc) index array (sorted rows) plus the excitation level of each row."""
    occ = np.arange(nocc)
    rows, lev = [occ[None, :]], [0]
    vir = np.arange(nocc, nmo)
    if max_exc >= 1 and len(vir):
        i, a = np.meshgrid(occ, vir, indexing="ij")
        S = np.repeat(occ[None, :], i.size, 0)
        S[np.arange(i.size), i.ravel()] = a.ravel()
        rows.append(np.sort(S, 1)); lev += [1] * i.size
    if max_exc >= 2 and len(vir) > 1:
        ij = np.array(list(combinations(occ, 2)))
        ab = np.array(list(combinations(vir, 2)))
        if len(ij):
            n = len(ij) * len(ab)
            S = np.repeat(occ[None, :], n, 0)
            I = np.repeat(ij, len(ab), 0); A = np.tile(ab, (len(ij), 1))
            S[np.arange(n), I[:, 0]] = A[:, 0]
            S[np.arange(n), I[:, 1]] = A[:, 1]
            rows.append(np.sort(S, 1)); lev += [2] * n
    if max_exc > 2:
        raise ValueError("max_exc > 2 not implemented")
    return np.concatenate(rows), np.array(lev)


def _label(s, nocc):
    """'0' for the ground string, else 'h>p' lists (0-based, HOMO = nocc-1)."""
    occ = set(range(nocc))
    h, p = sorted(occ - set(int(x) for x in s)), sorted(set(int(x) for x in s) - occ)
    return "0" if not h else ",".join(map(str, h)) + ">" + ",".join(map(str, p))


def string_amplitudes(C_d, C_p_occ, S_dp, max_exc=2, chunk=50000):
    """(strings (nstr, nocc), levels (nstr,), det O[string] (nstr,), O) for daughter alpha strings."""
    O = C_d.T @ S_dp @ C_p_occ
    nmo, nocc = O.shape
    S, lev = _strings(nocc, nmo, max_exc)
    d = np.empty(len(S))
    for b in range(0, len(S), chunk):
        d[b:b + chunk] = np.linalg.det(O[S[b:b + chunk]])
    return S, lev, d, O


def channels(C_d, C_p_occ, S_dp, max_exc=2, wmin=5e-3, info=None):
    """Channels with weight >= ``wmin`` (descending) and the total weight of all enumerated ones.

    Strings with d^2 < wmin/2 cannot enter a kept channel (the partner weight is <= 1) and are
    pruned before pairing.  If ``info`` is a dict it receives cov_exc0/1/2 (= (sum of string weights
    up to that excitation level)^2, the exact channel weight covered by the truncation), n_strings
    and the kept string weights.
    """
    S, lev, d, O = string_amplitudes(C_d, C_p_occ, S_dp, max_exc)
    nocc = O.shape[1]
    w = d * d
    tot = float(w.sum()) ** 2
    if info is not None:
        for L in range(max_exc + 1):
            info[f"cov_exc{L}"] = float(w[lev <= L].sum()) ** 2
        info["n_strings"] = int(len(S))
        info["strings"], info["string_w"], info["nocc"] = S, w, nocc
    keep = np.nonzero(w >= wmin / 2)[0]
    keep = keep[np.argsort(-w[keep])]
    out = []
    for x, a in enumerate(keep):
        for b in keep[x:]:
            wt = w[a] * w[b] * (1.0 if a == b else 2.0)
            if wt >= wmin:
                Ia, Ib = tuple(int(v) for v in S[a]), tuple(int(v) for v in S[b])
                out.append(Channel(Ia, Ib, float(wt), f"{_label(Ia, nocc)}|{_label(Ib, nocc)}"))
    out.sort(key=lambda c: -c.weight)
    return out, tot


def is_ground(ch: Channel):
    return ch.label == "0|0"


def channel_virtuals(ch: Channel, nocc):
    return sorted((set(ch.I) | set(ch.J)) - set(range(nocc)))


def stratified_pick(chs, rng, exclude=lambda ch: False):
    """Stratified channel selection (Phase 2 design, docs/phase1_cr_report.md section 5).

    Returns [(ground, W0), (excited, Wx)] with W0 = w_ground / T and Wx = sum(w_excited) / T over the
    channels not excluded (T their total); the excited channel is drawn with probability
    proportional to its weight.  Also returns the excluded weight (e.g. continuum-like channels).
    """
    kept = [c for c in chs if not exclude(c)]
    excl = sum(c.weight for c in chs if exclude(c))
    g = [c for c in kept if is_ground(c)]
    x = [c for c in kept if not is_ground(c)]
    T = sum(c.weight for c in kept)
    out = []
    if g:
        out.append((g[0], g[0].weight / T))
    if x:
        wx = np.array([c.weight for c in x])
        out.append((x[int(rng.choice(len(x), p=wx / wx.sum()))], wx.sum() / T))
    return out, excl


def channel_state(mol_d, C_d, ch: Channel, xc, df=False, mode="mom", grid_level=3, max_memory=4000):
    """UKS/UHF (mo_coeff (2,nao,nmo), mo_occ (2,nmo)) for one channel, plus diagnostics."""
    nmo = C_d.shape[1]
    occ = np.zeros((2, nmo))
    occ[0, list(ch.I)] = 1.0
    occ[1, list(ch.J)] = 1.0
    mo = np.array([C_d, C_d])
    info = dict(mode=mode, converged=True, overlap=1.0)
    mf = make_mf(mol_d, xc, restricted=False, df=df, grid_level=grid_level, max_memory=max_memory)
    if mode == "frozen":
        info["E"] = float(mf.energy_tot(mf.make_rdm1(mo, occ)))
        return mo, occ, info
    if mode != "mom":
        raise ValueError(mode)
    is_ground = ch.I == ch.J == tuple(range(len(ch.I)))
    if not is_ground:
        mf = scf.addons.mom_occ(mf, mo, occ)
    mf.max_cycle = 200
    mf.kernel(dm0=mf.make_rdm1(mo, occ))
    mo2, occ2 = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    S = mol_d.intor("int1e_ovlp")
    ov = 1.0
    for s in range(2):
        A = mo[s][:, occ[s] > 0].T @ S @ mo2[s][:, occ2[s] > 0]
        ov *= abs(np.linalg.det(A))
    info.update(converged=bool(mf.converged), overlap=float(ov), E=float(mf.e_tot))
    return mo2, occ2, info


def decay_channels(pair, xc, df=False, max_exc=2, wmin=5e-3, grid_level=3, max_memory=4000, info=None):
    """Parent SCF (restricted) and daughter ground SCF (restricted) for a DecayPair; channels.

    Returns (channels, total_enumerated_weight, C_d, mf_d).
    """
    mfp = make_mf(pair.parent, xc, True, df, grid_level=grid_level, max_memory=max_memory)
    mfp.kernel()
    mfd = make_mf(pair.daughter, xc, True, df, grid_level=grid_level, max_memory=max_memory)
    mfd.kernel()
    if not (mfp.converged and mfd.converged):
        raise RuntimeError("parent or daughter SCF did not converge")
    S_dp = gto.intor_cross("int1e_ovlp", pair.daughter, pair.parent)
    Cp = mfp.mo_coeff[:, mfp.mo_occ > 0]
    chs, tot = channels(mfd.mo_coeff, Cp, S_dp, max_exc, wmin, info=info)
    if info is not None:
        info["E_parent"], info["E_daughter"] = float(mfp.e_tot), float(mfd.e_tot)
    return chs, tot, mfd.mo_coeff, mfd


def sample_excited(S, w, nocc, rng, cont_orbs=(), max_tries=100000):
    """Draw one excited channel exactly from the full (truncated-expansion) distribution.

    The ordered pair (I, J) of alpha/beta strings has probability w_I w_J / (sum w)^2, which equals
    the channel weight (2 w_I w_J for I != J counts both orders), so I and J are drawn independently
    from the string weights ``w`` (rows of ``S``) with rejection of the ground pair and of strings
    occupying a continuum-like orbital (``cont_orbs``).  No weight cutoff is involved.

    Returns (Channel(I, J, weight=channel weight, label), strata) with strata = dict(W0, Wx, Wcont)
    as fractions of the enumerated weight: W0 ground, Wcont any continuum-like orbital, Wx the rest.
    """
    w = np.asarray(w, float)
    T = w.sum()
    occ = set(range(nocc))
    contset = set(int(a) for a in cont_orbs)
    is_c = np.array([bool(contset & (set(int(x) for x in row) - occ)) for row in S])
    g = np.nonzero([set(int(x) for x in row) == occ for row in S])[0]
    wg = float(w[g[0]]) if len(g) else 0.0
    c = float(w[is_c].sum())
    W0 = (wg / T) ** 2
    Wcont = 1.0 - ((T - c) / T) ** 2
    Wx = 1.0 - W0 - Wcont
    p = np.where(is_c, 0.0, w)
    p = p / p.sum()
    for _ in range(max_tries):
        a, b = rng.choice(len(w), 2, p=p)
        if len(g) and a == g[0] and b == g[0]:
            continue
        if (w[b], -b) > (w[a], -a):          # canonical order (higher-weight string first), as in channels()
            a, b = b, a
        I, J = tuple(int(v) for v in S[a]), tuple(int(v) for v in S[b])
        wt = float(w[a] * w[b] * (1.0 if a == b else 2.0)) / T ** 2
        return Channel(I, J, wt, f"{_label(I, nocc)}|{_label(J, nocc)}"), dict(W0=W0, Wx=Wx, Wcont=Wcont)
    raise RuntimeError("no excited channel drawn")
