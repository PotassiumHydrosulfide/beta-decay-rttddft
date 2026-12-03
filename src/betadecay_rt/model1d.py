"""One-dimensional two-electron benchmark models for Phase 1 (HT and H2T+ at fixed r).

Electronic model
----------------
Same as the predecessor project: 6-31G hydrogen functions on every centre (also on the 3He
centre), two-electron singlet FCI in the Löwdin-orthonormalised AO basis. The CI matrix
H(R) = H_CI[h'(R), (pq|rs)'(R)] + E_nn(R) is expressed in the singlet *Löwdin-pair* basis
|pq>, which is the same function family for parent and daughter, so the sudden quench is exact
in this basis: c(0+) = c_parent(R).

Hierarchy (docs/research_plan.md, Phase 1)
-------------------------------------------
* A0 : predecessor's uncoupled adiabatic channels (``a0_predecessor``; regression only).
* A  : exact coupled-channel quantum dynamics, i dPsi_I/dt = [T_R + H(R)]_IJ Psi_J, split
       operator on a DST-I grid with a masking absorber (``propagate_A``).
* B  : FCI-Ehrenfest: classical R, P (Wigner samples), i dc/dt = H(R) c,
       dP/dt = -Re c^+ H'(R) c (``propagate_B``, batched over trajectories).

A and B use the same H(R) and both neglect the derivative coupling of the moving Löwdin AO
basis (the Löwdin-carried approximation that the RT-TDDFT driver also uses), so A vs B
isolates the error of classical mean-field nuclei. A vs A0 measures the nonadiabatic
coupling that the predecessor neglected.

Coordinates: R = |He - X| with X = T/He partner (HT) or the H-H midpoint (H2T+); centre of
mass fixed; daughter masses for the dynamics (parent masses only for the initial state).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import gto
from scipy.fft import dst, idst
from scipy.interpolate import CubicSpline

from .constants import M_H, M_HE3, M_T
from .legacy.electronic import singlet_hamiltonian

P_RECOIL_MAX = 37.308914  # |p(3He)| at the 18.6 keV endpoint (a.u.), predecessor value


# ----------------------------------------------------------------------------- models
@dataclass
class Model1D:
    name: str
    r: float | None          # fixed H-H distance (H2T+), Bohr
    charge_parent: int
    mu_p: float              # reduced mass along R, parent (T)
    mu_d: float              # reduced mass along R, daughter (3He)
    masses_d: np.ndarray     # (natm,) daughter nuclear masses
    U: np.ndarray            # (natm, 3) Cartesian displacement per unit R, daughter CM fixed
    decay_index: int

    def coords(self, R):
        """Daughter-frame Cartesian coordinates (Bohr), centre of mass at the origin."""
        return np.asarray(self.base) + R * self.U

    @property
    def base(self):
        b = np.zeros_like(self.U)
        if self.r is not None:
            b[0, 0], b[1, 0] = -self.r / 2, self.r / 2
        return b

    def symbols(self, daughter=True):
        s = ["H"] * len(self.masses_d)
        if daughter:
            s[self.decay_index] = "He"
        return s


def ht_model() -> Model1D:
    M = M_H + M_HE3
    U = np.array([[0, 0, -M_HE3 / M], [0, 0, M_H / M]])
    return Model1D("HT", None, 0, M_H * M_T / (M_H + M_T), M_H * M_HE3 / M,
                   np.array([M_H, M_HE3]), U, 1)


def h2t_model(r: float = None) -> Model1D:
    """H2T+ with r fixed (default: the predecessor's equilateral parent minimum)."""
    if r is None:
        r = H2T_R_EQ
    M = 2 * M_H + M_HE3
    U = np.array([[0, 0, -M_HE3 / M], [0, 0, -M_HE3 / M], [0, 0, 2 * M_H / M]])
    return Model1D("H2T+", r, 1, 2 * M_H * M_T / (2 * M_H + M_T), 2 * M_H * M_HE3 / M,
                   np.array([M_H, M_H, M_HE3]), U, 2)


# predecessor build_H2T_surface.py: s_e from a bounded minimisation; value reproduced by
# tests/test_phase1.py::test_h2t_r_eq (6-31G FCI, equilateral minimum)
H2T_R_EQ = 1.6163553575238518


def get_model(name: str, r: float | None = None) -> Model1D:
    return {"HT": ht_model, "H2T+": lambda: h2t_model(r)}[name]()


# ----------------------------------------------------------------------------- CI matrices
def _mol(model: Model1D, R: float, daughter: bool, basis="6-31g"):
    bas = gto.basis.load(basis, "H")
    syms = model.symbols(daughter)
    xyz = model.coords(R)
    atom = "; ".join(f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(syms, xyz))
    return gto.M(atom=atom, unit="Bohr", basis={s: bas for s in set(syms)},
                 charge=model.charge_parent + int(daughter), spin=0, verbose=0)


def ci_matrices(model: Model1D, R: float, basis="6-31g"):
    """(H_parent, H_daughter) in the Löwdin-pair singlet basis, nuclear repulsion included."""
    out = []
    for daughter in (False, True):
        mol = _mol(model, R, daughter, basis)
        S = mol.intor("int1e_ovlp")
        e, V = np.linalg.eigh(S)
        X = (V / np.sqrt(e)) @ V.T
        h = X @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ X
        eri = np.einsum("ap,bq,cr,ds,abcd->pqrs", X, X, X, X, mol.intor("int2e", aosym="s1"),
                        optimize=True)
        _, H = singlet_hamiltonian(h, eri)
        out.append(H + mol.energy_nuc() * np.eye(len(H)))
    return out


@dataclass
class CIGrid:
    model: Model1D
    R: np.ndarray            # (ng,)
    Hp: np.ndarray           # (ng, n, n)
    Hd: np.ndarray           # (ng, n, n)
    Up: np.ndarray           # parent ground PES (ng,)
    cp: np.ndarray           # parent ground CI vector (ng, n), sign-continuous in R
    Ed: np.ndarray           # daughter adiabatic energies (ng, n)
    Wd: np.ndarray           # daughter adiabatic vectors (ng, n, n), columns, energy ordered

    def spline(self):
        """Cubic splines of the daughter CI matrix and its R-derivative (for B)."""
        return CubicSpline(self.R, self.Hd, axis=0)


def build_grid(model: Model1D, R_min=0.4, R_max=25.0, dR=0.01, basis="6-31g") -> CIGrid:
    n = int(round((R_max - R_min) / dR))
    R = R_min + dR * np.arange(n + 1)
    Hp, Hd = map(np.array, zip(*(ci_matrices(model, x, basis) for x in R)))
    Up, cp = np.empty(len(R)), np.empty(Hp.shape[:2])
    for i in range(len(R)):
        e, v = np.linalg.eigh(Hp[i])
        c = v[:, 0]
        ref = cp[i - 1] if i else np.eye(len(c))[np.argmax(np.abs(c))]
        Up[i], cp[i] = e[0], c * (1.0 if c @ ref >= 0 else -1.0)
    Ed, Wd = np.linalg.eigh(Hd)
    return CIGrid(model, R, Hp, Hd, Up, cp, Ed, Wd)


# ----------------------------------------------------------------------------- nuclear ground state
def ground_state(R, V, mu):
    """Lowest eigenpair of -1/(2 mu) d2/dR2 + V on the interior of a uniform grid (Dirichlet).

    Returns (E0, chi) with chi on the full grid (zeros at the two end points), int chi^2 dR = 1,
    chi > 0.
    """
    from scipy.linalg import eigh_tridiagonal
    dR = R[1] - R[0]
    t = 1.0 / (2 * mu * dR ** 2)
    E, v = eigh_tridiagonal(V[1:-1] + 2 * t, np.full(len(R) - 3, -t), select="i",
                            select_range=(0, 0))
    chi = np.zeros(len(R))
    chi[1:-1] = v[:, 0] / np.sqrt(dR)
    return E[0], chi * np.sign(chi[np.argmax(np.abs(chi))])


def recoil_wavevector(model: Model1D, s: float):
    """Axial momentum kick on R for a 3He recoil s * P_RECOIL_MAX along +R (predecessor convention)."""
    return s * P_RECOIL_MAX * model.mu_d / M_HE3


# ----------------------------------------------------------------------------- A: exact coupled channels
def propagate_A(grid: CIGrid, t_end: float, dt: float = 0.1, recoil: float = 0.0, every: int = 10,
                absorb_width: float = 4.0, R_cut: float = 6.0):
    """Exact coupled-channel wavepacket dynamics on ``grid`` (daughter H(R), mass mu_d).

    Initial state Psi_I(R) = chi_p(R) c_p,I(R) e^{i q R} (sudden quench; q from ``recoil``).
    Masking absorber cos^{1/8} over the last ``absorb_width`` Bohr; absorbed norm is recorded.

    Returns dict with t, mean_R (normalised to the remaining norm), norm, absorbed, P_bound
    (norm at R < R_cut), pop (adiabatic daughter populations, energy ordered), rho (density
    snapshots) and R.
    """
    m = grid.model
    R = grid.R[1:-1]
    dR = grid.R[1] - grid.R[0]
    _, chi_full = ground_state(grid.R, grid.Up, m.mu_p)
    chi = chi_full[1:-1]
    q = recoil_wavevector(m, recoil)
    psi = (chi * np.exp(1j * q * R))[:, None] * grid.cp[1:-1]
    E, W = grid.Ed[1:-1], grid.Wd[1:-1]
    expV = np.einsum("gij,gj,gkj->gik", W, np.exp(-0.5j * dt * E), W)
    N = len(R)
    k = np.arange(1, N + 1)
    Tk = 2.0 / (m.mu_d * dR ** 2) * np.sin(np.pi * k / (2 * (N + 1))) ** 2
    expT = np.exp(-1j * dt * Tk)[:, None]
    x = np.clip((R - (R[-1] - absorb_width)) / absorb_width, 0.0, 1.0)
    mask = np.cos(0.5 * np.pi * x) ** 0.125
    inside = R < R_cut
    nsteps = int(round(t_end / dt))
    out = {k_: [] for k_ in ("t", "mean_R", "norm", "absorbed", "P_bound", "pop", "rho")}
    absorbed = 0.0

    def record(t):
        rho = np.sum(np.abs(psi) ** 2, axis=1)
        nrm = rho.sum() * dR
        proj = np.einsum("gji,gj->gi", W, psi)       # adiabatic amplitudes W^T psi
        out["t"].append(t); out["norm"].append(nrm); out["absorbed"].append(absorbed)
        out["mean_R"].append((rho @ R) * dR / nrm)
        out["P_bound"].append(rho[inside].sum() * dR)
        out["pop"].append(np.sum(np.abs(proj) ** 2, axis=0) * dR)
        out["rho"].append(rho)

    record(0.0)
    for i in range(1, nsteps + 1):
        psi = np.einsum("gij,gj->gi", expV, psi)
        psi = idst(expT * dst(psi, type=1, axis=0, norm="ortho"), type=1, axis=0, norm="ortho")
        psi = np.einsum("gij,gj->gi", expV, psi)
        before = np.sum(np.abs(psi) ** 2) * dR
        psi *= mask[:, None]
        absorbed += before - np.sum(np.abs(psi) ** 2) * dR
        if i % every == 0:
            record(i * dt)
    res = {k_: np.array(v) for k_, v in out.items()}
    res["R"] = R
    return res


# ----------------------------------------------------------------------------- B: FCI-Ehrenfest
def propagate_B(grid: CIGrid, R0, P0, t_end: float, dt: float = 0.05, every: int = 20,
                R_cut: float = 6.0, c0=None):
    """Batched FCI-Ehrenfest trajectories on the splined daughter H(R).

    ``R0``, ``P0``: (ntraj,) initial R and conjugate momentum (P = mu q', the quantum momentum
    -i d/dR, unchanged by the T -> 3He mass change). Electrons start in c_p(R0), or in ``c0``
    ((ntraj, n), Löwdin-pair basis) if given (channel-resolved starts).
    Strang splitting kick/drift/exact-electrons/drift/kick, energy E = c^+Hc + P^2/(2 mu_d).
    Beyond the grid the CI matrix is frozen at its end value (zero force).
    """
    m = grid.model
    sp = grid.spline()
    dsp = sp.derivative()
    Rlo, Rhi = grid.R[0], grid.R[-1]
    cp_sp = CubicSpline(grid.R, grid.cp, axis=0)
    R = np.array(R0, dtype=float)
    P = np.array(P0, dtype=float)
    c = (cp_sp(R) if c0 is None else np.asarray(c0)).astype(np.complex128)
    c /= np.linalg.norm(c, axis=1)[:, None]
    mu = m.mu_d

    def H(Rx):
        return sp(np.clip(Rx, Rlo, Rhi))

    def force(Rx, cx):
        D = dsp(np.clip(Rx, Rlo, Rhi))
        D[(Rx < Rlo) | (Rx > Rhi)] = 0.0
        return -np.einsum("ni,nij,nj->n", cx.conj(), D, cx).real

    def energy(Rx, Px, cx):
        return np.einsum("ni,nij,nj->n", cx.conj(), H(Rx), cx).real + Px ** 2 / (2 * mu)

    def adiabatic_pop(Rx, cx):
        _, Wx = np.linalg.eigh(H(Rx))
        return np.abs(np.einsum("nji,nj->ni", Wx.conj(), cx)) ** 2

    F = force(R, c)
    E0 = energy(R, P, c)
    nsteps = int(round(t_end / dt))
    out = {k_: [] for k_ in ("t", "R", "P", "pop", "dE")}

    def record(t):
        out["t"].append(t); out["R"].append(R.copy()); out["P"].append(P.copy())
        out["pop"].append(adiabatic_pop(R, c)); out["dE"].append(energy(R, P, c) - E0)

    record(0.0)
    for i in range(1, nsteps + 1):
        P += 0.5 * dt * F
        R += 0.5 * dt * P / mu
        e, V = np.linalg.eigh(H(R))
        c = np.einsum("nij,nj,nkj,nk->ni", V, np.exp(-1j * dt * e), V.conj(), c)
        R += 0.5 * dt * P / mu
        F = force(R, c)
        P += 0.5 * dt * F
        if i % every == 0:
            record(i * dt)
    res = {k_: np.array(v) for k_, v in out.items()}
    res["P_bound"] = (res["R"] < R_cut).mean(axis=1)
    res["mean_R"] = res["R"].mean(axis=1)
    return res


# ----------------------------------------------------------------------------- FSSH (branching test)
def propagate_FSSH(grid: CIGrid, R0, P0, t_end: float, dt: float = 0.05, every: int = 20,
                   R_cut: float = 6.0, edc: float | None = 0.1, seed: int = 0, nstate: int | None = None):
    """Fewest-switches surface hopping on the same H(R) as B (branching-correction test).

    Electrons: c propagated exactly in the Löwdin-pair basis (as in B). Active adiabatic state
    followed by local diabatisation (overlap of eigenvectors between steps); hop probabilities
    from adiabatic population changes (Granucci-Persico 2001 form); momentum rescaled along R,
    frustrated hops rejected; optional energy-based decoherence (EDC, C = ``edc`` Eh,
    Granucci-Persico 2007). Initial active state drawn from |<k|c_p(R0)>|^2.
    Force on the active state: -w_a^T H'(R) w_a. ``nstate`` limits the adiabatic manifold used
    for hopping (default: all).
    """
    rng = np.random.default_rng(seed)
    m_ = grid.model
    sp, dsp = grid.spline(), grid.spline().derivative()
    Rlo, Rhi = grid.R[0], grid.R[-1]
    cp_sp = CubicSpline(grid.R, grid.cp, axis=0)
    mu = m_.mu_d
    R = np.array(R0, float); P = np.array(P0, float); n = len(R)
    c = cp_sp(R).astype(np.complex128); c /= np.linalg.norm(c, axis=1)[:, None]
    H = lambda x: sp(np.clip(x, Rlo, Rhi))
    def dH(x):
        D = dsp(np.clip(x, Rlo, Rhi)); D[(x < Rlo) | (x > Rhi)] = 0.0; return D
    E, W = np.linalg.eigh(H(R))
    ns = nstate or E.shape[1]
    a = np.einsum("nji,nj->ni", W, c)
    pop = np.abs(a[:, :ns]) ** 2
    act = np.array([rng.choice(ns, p=p / p.sum()) for p in pop])
    idx = np.arange(n)
    def force(Wx, act_):
        w = Wx[idx, :, act_]
        return -np.einsum("ni,nij,nj->n", w, dH(R), w)
    F = force(W, act)
    E0 = E[idx, act] + P ** 2 / (2 * mu)
    out = {k: [] for k in ("t", "R", "act", "dE", "nhop")}
    nhop = np.zeros(n, int)
    def record(t):
        out["t"].append(t); out["R"].append(R.copy()); out["act"].append(act.copy())
        out["dE"].append(E[idx, act] + P ** 2 / (2 * mu) - E0); out["nhop"].append(nhop.copy())
    record(0.0)
    for it in range(1, int(round(t_end / dt)) + 1):
        P += 0.5 * dt * F
        R += 0.5 * dt * P / mu
        e, V = np.linalg.eigh(H(R))
        c = np.einsum("nij,nj,nkj,nk->ni", V, np.exp(-1j * dt * e), V.conj(), c)
        R += 0.5 * dt * P / mu
        Eo, Wo, ao = E, W, a
        E, W = np.linalg.eigh(H(R))
        # local diabatisation: align eigenvector order/sign with the previous step
        O = np.einsum("nji,njk->nik", Wo, W)
        perm = np.argmax(np.abs(O), axis=2)
        ok = np.all(np.sort(perm, axis=1) == np.arange(E.shape[1]), axis=1)
        perm[~ok] = np.arange(E.shape[1])
        W = np.take_along_axis(W, perm[:, None, :], axis=2)
        E = np.take_along_axis(E, perm, axis=1)
        sgn = np.sign(np.einsum("nji,nji->ni", Wo, W)); sgn[sgn == 0] = 1
        W = W * sgn[:, None, :]
        a = np.einsum("nji,nj->ni", W, c)
        rho_o, rho_n = np.abs(ao[:, :ns]) ** 2, np.abs(a[:, :ns]) ** 2
        # hopping
        dra = rho_o[idx, act] - rho_n[idx, act]
        gain = np.clip(rho_n - rho_o, 0, None); gain[idx, act] = 0
        prob = np.where(dra[:, None] > 0, dra[:, None] / np.maximum(rho_o[idx, act], 1e-14)[:, None]
                        * gain / np.maximum(gain.sum(1), 1e-14)[:, None], 0.0)
        cum = np.cumsum(prob, axis=1)
        x = rng.random(n)
        tgt = np.where(x < cum[:, -1], np.argmax(cum > x[:, None], axis=1), -1)
        for k in np.nonzero(tgt >= 0)[0]:
            b = tgt[k]
            Ekin_new = P[k] ** 2 / (2 * mu) + E[k, act[k]] - E[k, b]
            if Ekin_new > 0:
                P[k] = np.sign(P[k]) * np.sqrt(2 * mu * Ekin_new)
                act[k] = b; nhop[k] += 1
        # energy-based decoherence on the adiabatic amplitudes
        if edc:
            Ekin = P ** 2 / (2 * mu)
            dEa = np.abs(E - E[idx, act][:, None])
            tau = (1.0 + edc / np.maximum(Ekin, 1e-12))[:, None] / np.maximum(dEa, 1e-12)
            damp = np.exp(-dt / tau); damp[idx, act] = 1.0
            a = a * damp
            rest = 1 - np.sum(np.abs(a) ** 2, axis=1) + np.abs(a[idx, act]) ** 2
            a[idx, act] *= np.sqrt(np.clip(rest, 0, None)) / np.maximum(np.abs(a[idx, act]), 1e-14)
            c = np.einsum("nij,nj->ni", W, a)
        F = force(W, act)
        P += 0.5 * dt * F
        if it % every == 0:
            record(it * dt)
    res = {k: np.array(v) for k, v in out.items()}
    res["P_bound"] = (res["R"] < R_cut).mean(axis=1)
    res["mean_R"] = res["R"].mean(axis=1)
    return res


# ----------------------------------------------------------------------------- A0: predecessor
def a0_predecessor(npz_path: str, system: str, recoil: float = 0.0, t_end: float = 80.0, dt: float = 0.1):
    """Re-run the predecessor's uncoupled-channel propagation (scripts/run_*_with_rep.py) from its
    saved PES/amplitude data, using the verbatim legacy nuclear module. Returns (t, mean_R)."""
    from .legacy.nuclear import ground_state_fd, initial_channel_packets, propagate_channels
    d = np.load(npz_path)
    Rg, Up, Ud, a = d["R_bohr"], d["U_parent"], d["U_daughter"], d["a_tracked"]
    refine = 10 if system == "HT" else 2
    model = get_model(system)
    R_all = np.linspace(Rg[0], Rg[-1], (len(Rg) - 1) * refine + 1)
    dR = R_all[1] - R_all[0]
    Rn = R_all[1:-1]
    Vp = CubicSpline(Rg, Up, extrapolate=False)(Rn)
    _, chi_p = ground_state_fd(Vp, dR, model.mu_p)
    chi_d0, _ = initial_channel_packets(chi_p, CubicSpline(Rg, a, axis=0, extrapolate=False)(Rn))
    Vd = CubicSpline(Rg, Ud, axis=0, extrapolate=False)(Rn)
    chi = chi_d0 * np.exp(1j * recoil_wavevector(model, recoil) * Rn[:, None])
    t, rho = propagate_channels(chi, Vd, dR, model.mu_d, dt=dt, n_steps=int(round(t_end / dt)),
                                save_interval=10)
    return t, dR * (rho.sum(axis=2) @ Rn)
