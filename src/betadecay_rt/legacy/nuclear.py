# Copied verbatim from the predecessor project ~/projects/beta-decay/src/betadecay/nuclear.py
# Original sha256: 5313d39ae4c9344105a3060ecdefece05b63b11f5d702f99d0fb973ce91ba100 (see data/legacy_manifest.csv). Do not edit; wrap or rewrite elsewhere.
import numpy as np
from scipy.fft import dst, idst
from scipy.linalg import eigh_tridiagonal


def split_step(psi, phase_V, phase_T):
    modes = dst(phase_V * psi, type=1, axis=0, norm="ortho")  # V half step, DST
    modes = phase_T * modes                                   # T one step
    return phase_V * idst(modes, type=1, axis=0, norm="ortho") # iDST, V half step -> return


# calculate ground state using finite difference method
def ground_state_fd(Vp, dR, mu):
    t = 1.0 / (2 * mu * dR**2)
    diag = Vp + 2 * t
    off = np.full(Vp.size - 1, -t)

    E, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))
    chi_p = vec[:, 0] / np.sqrt(dR)
    return E[0], chi_p

def initial_channel_packets(chi_p, a_interp):
    norm = np.sum(np.abs(a_interp)**2, axis=1)
    np.testing.assert_allclose(norm, 1.0, atol=1e-4, rtol=0)

    interp_error = np.max(np.abs(norm - 1))

    a_nuc = a_interp / np.sqrt(norm)[:, None]
    chi_d0 = chi_p[:, None] * a_nuc
    return chi_d0, interp_error

def propagate_channels(chi_d0, Vd, dR, mu, dt, n_steps, save_interval:int = 10):
    if chi_d0.ndim != 2 or chi_d0.shape != Vd.shape:
        raise ValueError("chi_d0 and Vd must both have shape (n_grid, n_channels)")

    psi = np.array(chi_d0, dtype=np.complex128, copy=True)
    N = chi_d0.shape[0]
    n = np.arange(1, N + 1)

    T_n = 2 / (mu * dR**2) * np.sin(np.pi * n / (2 * (N + 1)))**2
    phase_V = np.exp(-0.5j * dt * Vd)
    phase_T = np.exp(-1j * dt * T_n)[:, None]
    
    
    times=[0.0]
    densities=[np.abs(psi)**2]

    for i in range(1, n_steps +1):
        psi=split_step(psi, phase_V, phase_T)
        if i % save_interval == 0:
            densities.append(np.abs(psi)**2)
            times.append(i * dt)
    return np.asarray(times), np.stack(densities)

if __name__ == "__main__":
    pass