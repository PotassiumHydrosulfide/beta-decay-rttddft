"""Initial conditions for Ehrenfest ensembles: nuclear Wigner sampling and 3He recoil.

* :func:`wigner_1d`        exact Wigner distribution of a real 1D grid wavefunction (Phase 1).
* :func:`harmonic_wigner`  zero-point (T = 0) or thermal harmonic Wigner sampling from a
                           Cartesian Hessian (Phase 2-4 molecules).
* :func:`sample_recoil`    3He recoil momenta from the allowed tritium beta spectrum
                           (Fermi function, Z = 2) with the beta-antineutrino correlation.
* :func:`apply_decay`      momenta -> daughter velocities, recoil kick, centre-of-mass removal.

All quantities in atomic units (hbar = m_e = 1). Momenta are canonical momenta; at the sudden
T -> 3He change the nuclear wavefunction, hence the momentum distribution, is unchanged, so
daughter velocities are p / m_daughter.
"""
from __future__ import annotations

import numpy as np

ALPHA = 1.0 / 137.035999084
C_AU = 1.0 / ALPHA
ME_KEV = 510.99895
Q_TRITIUM_KEV = 18.5898              # Q value (Nagy et al. 2006)
A_BETA_NU_TRITIUM = -0.087           # beta-antineutrino correlation, mixed F/GT 1/2+ -> 1/2+
KEV_TO_AU_MOMENTUM = 1000.0 / (27.211386245988 * C_AU)   # 1 keV/c in a.u. of momentum


# ----------------------------------------------------------------------------- 1D exact Wigner
def wigner_1d(R, chi, n, rng, L=4096, p_cut=8.0, block=100, return_grid=False):
    """Sample (R, P) from the Wigner function of a real wavefunction ``chi`` on a uniform grid.

    W(R_i, P_k) = (dR/pi) sum_j chi(R_i + j dR) chi(R_i - j dR) exp(-2i P_k j dR), evaluated by
    FFT over one full period P in [-pi/(2 dR), pi/(2 dR)) with L points, so that sum_k W dP is
    exactly chi(R_i)^2 (exact discrete marginal). Negative values (if any) are set to zero; the
    removed weight is returned as ``neg``. Cells with |P| > ``p_cut`` sigma_P are dropped (FFT
    round-off there would otherwise inflate <P^2>); the dropped weight is ``tail``.
    Sampling: R from the (clipped) marginal and P from the conditional W(P|R), each uniform
    stratified within consecutive blocks of ``block`` samples and paired at random (Latin
    hypercube), so any prefix of whole blocks is a low-variance sample.
    Returns (R_samples, P_samples, info).
    """
    R = np.asarray(R, float); chi = np.asarray(chi, float)
    dR = R[1] - R[0]
    keep = np.abs(chi) > 1e-8 * np.abs(chi).max()
    i0, i1 = np.argmax(keep), len(chi) - np.argmax(keep[::-1])
    Rs, cs = R[i0:i1], chi[i0:i1]
    m = len(cs)
    if 2 * m > L:
        raise ValueError("increase L")
    F = np.zeros((m, L))
    for i in range(m):
        jmax = min(i, m - 1 - i)
        j = np.arange(-jmax, jmax + 1)
        F[i, j % L] = cs[i + j] * cs[i - j]
    W = np.fft.fftshift(np.fft.fft(F, axis=1).real, axes=1) * dR / np.pi
    P = np.fft.fftshift(np.fft.fftfreq(L, d=dR)) * np.pi       # P_k = pi k / (L dR)
    dP = P[1] - P[0]
    tot = W.sum() * dR * dP
    sigP = np.sqrt(np.sum(np.gradient(cs, dR) ** 2) * dR)
    far = np.abs(P) > p_cut * sigP
    tail = np.abs(W[:, far]).sum() * dR * dP
    W[:, far] = 0.0
    neg = -W[W < 0].sum() * dR * dP
    Wp = np.clip(W, 0, None)
    # R from the marginal, P from the conditional W(P|R); both uniforms stratified per block and
    # paired by random permutation (Latin hypercube)
    def strat(k):
        return (rng.permutation(k) + rng.random(k)) / k
    u1 = np.concatenate([strat(min(block, n - b)) for b in range(0, n, block)])
    u2 = np.concatenate([strat(min(block, n - b)) for b in range(0, n, block)])
    margR = Wp.sum(1); cR = np.cumsum(margR) / margR.sum()
    iR = np.minimum(np.searchsorted(cR, u1), m - 1)
    cP = np.cumsum(Wp[iR], axis=1); cP /= cP[:, -1:]
    iP = np.minimum((cP < u2[:, None]).sum(1), len(P) - 1)
    Rsmp = Rs[iR] + (rng.random(n) - 0.5) * dR
    Psmp = P[iP] + (rng.random(n) - 0.5) * dP
    info = dict(norm=tot, neg=neg, tail=tail, sigma_P=sigP,
                marginal_err=np.abs(W.sum(1) * dP - cs ** 2).max())
    if return_grid:
        info.update(R=Rs, P=P, W=W)
    return Rsmp, Psmp, info


# ----------------------------------------------------------------------------- harmonic Wigner
def normal_modes(hessian, masses, coords=None, n_skip=None):
    """Vibrational normal modes from a Cartesian Hessian (natm*3, natm*3) or (natm,natm,3,3).

    Translations and rotations are projected out (Eckart, using ``coords``). Returns
    (omega (nvib,), L (3N, nvib) mass-weighted eigenvectors).
    """
    m = np.repeat(np.asarray(masses, float), 3)
    H = np.asarray(hessian, float)
    if H.ndim == 4:
        H = H.transpose(0, 2, 1, 3).reshape(len(m), len(m))
    Hm = H / np.sqrt(np.outer(m, m))
    if coords is not None:
        X = np.asarray(coords, float)
        M = np.asarray(masses, float)
        com = (M[:, None] * X).sum(0) / M.sum()
        X = X - com
        sq = np.sqrt(M)
        B = []
        for k in range(3):
            v = np.zeros_like(X); v[:, k] = 1.0; B.append((v * sq[:, None]).ravel())
        for k in range(3):
            e = np.zeros(3); e[k] = 1.0
            B.append((np.cross(e, X) * sq[:, None]).ravel())
        B = np.array(B).T
        Q, s, _ = np.linalg.svd(B, full_matrices=False)
        Q = Q[:, s > 1e-6 * s.max()]
        Pp = np.eye(len(m)) - Q @ Q.T
        Hm = Pp @ Hm @ Pp
        n_skip = Q.shape[1] if n_skip is None else n_skip
    w2, L = np.linalg.eigh(Hm)
    order = np.argsort(np.abs(w2))
    w2, L = w2[order], L[:, order]
    n_skip = 6 if n_skip is None else n_skip
    w2, L = w2[n_skip:], L[:, n_skip:]
    if np.any(w2 <= 0):
        raise ValueError(f"imaginary/zero vibrational frequency: {w2[w2 <= 0]}")
    return np.sqrt(w2), L


def harmonic_wigner(coords, masses, hessian, n, rng, temperature=0.0, n_skip=None):
    """Harmonic Wigner samples around ``coords`` (Bohr). Returns (X (n,natm,3), P (n,natm,3))
    with canonical momenta. ``temperature`` in K (0 = zero point)."""
    X0 = np.asarray(coords, float)
    M = np.asarray(masses, float)
    w, L = normal_modes(hessian, M, X0, n_skip)
    kT = temperature * 3.166811563e-6
    f = 1.0 / np.tanh(w / (2 * kT)) if kT > 0 else np.ones_like(w)
    sq = np.sqrt(0.5 * f / w)          # sigma_Q (mass-weighted)
    sp = np.sqrt(0.5 * f * w)          # sigma_P
    Q = rng.standard_normal((n, len(w))) * sq
    Pq = rng.standard_normal((n, len(w))) * sp
    m3 = np.repeat(M, 3)
    dX = (Q @ L.T) / np.sqrt(m3)
    P = (Pq @ L.T) * np.sqrt(m3)
    return X0 + dX.reshape(n, -1, 3), P.reshape(n, -1, 3)


# ----------------------------------------------------------------------------- recoil
def _beta_spectrum_weight(T, Q=Q_TRITIUM_KEV, Z=2):
    """Allowed beta spectrum dN/dT (massless neutrino), non-relativistic Fermi function."""
    E = T + ME_KEV
    p = np.sqrt(np.clip(T * (T + 2 * ME_KEV), 0, None))
    beta = np.where(E > 0, p / E, 0.0)
    eta = ALPHA * Z / np.where(beta > 0, beta, 1.0)
    F = 2 * np.pi * eta / (1 - np.exp(-2 * np.pi * eta))
    return np.where((T > 0) & (T < Q), F * p * E * (Q - T) ** 2, 0.0)


def sample_recoil(n, rng, Q=Q_TRITIUM_KEV, a=A_BETA_NU_TRITIUM, isotropic=True):
    """Sample 3He recoil momentum vectors (a.u.) for n decays.

    Electron kinetic energy from the allowed spectrum; antineutrino energy Q - T (recoil energy
    neglected); e-nu opening angle from 1 + a beta cos(theta). The recoil is -(p_e + p_nu).
    With ``isotropic`` the e direction is random; otherwise it is +z.
    Returns (p (n,3), T_e (n,) keV).
    """
    Tg = np.linspace(0, Q, 20001)[1:-1]
    wg = _beta_spectrum_weight(Tg, Q)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (wg[1:] + wg[:-1]) * np.diff(Tg))])
    cdf /= cdf[-1]
    T = np.interp(rng.random(n), cdf, Tg)
    pe = np.sqrt(T * (T + 2 * ME_KEV))
    beta = pe / (T + ME_KEV)
    pnu = Q - T
    # cos(theta) from 1 + a beta x by rejection
    x = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        xs = rng.uniform(-1, 1, todo.size)
        ok = rng.random(todo.size) * (1 + abs(a) * beta[todo]) < 1 + a * beta[todo] * xs
        x[todo[ok]] = xs[ok]
        todo = todo[~ok]
    phi = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - x ** 2)
    ez = np.array([0, 0, 1.0])
    pvec_e = pe[:, None] * ez
    pvec_nu = pnu[:, None] * np.stack([s * np.cos(phi), s * np.sin(phi), x], 1)
    prec = -(pvec_e + pvec_nu) * KEV_TO_AU_MOMENTUM
    if isotropic:
        prec = np.einsum("nij,nj->ni", random_rotations(n, rng), prec)
    return prec, T


def random_rotations(n, rng):
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def apply_decay(P, masses_daughter, decay_index, p_recoil=None, remove_com=True):
    """Daughter velocities from canonical momenta P (natm,3) plus an optional recoil kick on the
    decaying atom; the centre-of-mass velocity is removed."""
    P = np.array(P, float)
    if p_recoil is not None:
        P[decay_index] += p_recoil
    M = np.asarray(masses_daughter, float)[:, None]
    v = P / M
    if remove_com:
        v -= (M * v).sum(0) / M.sum()
    return v
