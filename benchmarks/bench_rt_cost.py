"""Per-step cost benchmark for RT-TDDFT/Ehrenfest after a T -> 3He quench.

For each system: build the daughter molecule (decay center = He with union H+He basis),
take the parent SCF density, and time
  t_scf   : parent SCF (needed once per sampled initial geometry)
  t_fock  : one Fock build for a complex Hermitian DM = J+XC[Re P] (+ K[Re P] + K[Im P] for hybrids)
  t_grad  : one nuclear gradient evaluation (proxy for Ehrenfest force)
Results -> bench_results.csv
"""
import sys, time, json, csv, os
import numpy as np
from pyscf import gto, scf, dft, lib

NTHREADS = int(os.environ.get("NT", lib.num_threads()))
lib.num_threads(NTHREADS)

from rdkit import Chem
from rdkit.Chem import AllChem


def rdkit_xyz(smiles, seed=7):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    conf = m.GetConformer()
    return [(a.GetSymbol(), tuple(conf.GetAtomPosition(i))) for i, a in enumerate(m.GetAtoms())]


def tco4_xyz():
    # rough C3v HCo(CO)4 geometry in Angstrom (timing only)
    at = [("Co", (0, 0, 0)), ("H", (0, 0, 1.56)), ("C", (0, 0, -1.82)), ("O", (0, 0, -2.96))]
    th = np.deg2rad(80.0)
    for k in range(3):
        ph = 2 * np.pi * k / 3
        d = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        at.append(("C", tuple(1.80 * d)))
        at.append(("O", tuple(2.94 * d)))
    return at


SYSTEMS = {
    "HT": [("H", (0, 0, 0)), ("H", (0, 0, 0.741))],
    "HTO": [("O", (0, 0, 0.117)), ("H", (0, 0.757, -0.469)), ("H", (0, -0.757, -0.469))],
    "CH3T": rdkit_xyz("C"),
    "C2H5T": rdkit_xyz("CC"),
    "toluene-T": rdkit_xyz("Cc1ccccc1"),
    "thymine-T": rdkit_xyz("CC1=CNC(=O)NC1=O"),
    "CuT": [("Cu", (0, 0, 0)), ("H", (0, 0, 1.463))],
    "TCo(CO)4": tco4_xyz(),
}
# which H becomes T: last H for organics/HTO, the only H otherwise
def decay_index(atoms):
    return max(i for i, (s, _) in enumerate(atoms) if s == "H")


def union_basis(name):
    return gto.basis.load(name, "H") + gto.basis.load(name, "He")


def build(atoms, basis, parent=True, charge0=0, ecp=None):
    idx = decay_index(atoms)
    lines, bas = [], {}
    for i, (s, xyz) in enumerate(atoms):
        if i == idx:
            lab = "H1" if parent else "He1"
            bas[lab] = union_basis(basis)
        else:
            lab = s
            bas[s] = basis
        lines.append(f"{lab} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
    mol = gto.M(atom="\n".join(lines), basis=bas, charge=charge0 + (0 if parent else 1),
                spin=0, verbose=0, max_memory=40000)
    return mol


def run(sysname, basis, xc, df, charge0=0):
    atoms = SYSTEMS[sysname]
    molp = build(atoms, basis, True, charge0)
    mold = build(atoms, basis, False, charge0)
    mk = (lambda m: dft.RKS(m, xc=xc)) if xc != "HF" else (lambda m: scf.RHF(m))
    mfp, mfd = mk(molp), mk(mold)
    if df:
        mfp, mfd = mfp.density_fit(), mfd.density_fit()
    mfp.max_memory = mfd.max_memory = 40000
    mfp.conv_tol = 1e-8
    t0 = time.perf_counter(); mfp.kernel(); t_scf = time.perf_counter() - t0
    dm = mfp.make_rdm1()
    # complex Hermitian DM: add a small antisymmetric imaginary part
    rng = np.random.default_rng(0)
    A = rng.normal(size=dm.shape) * 1e-3; A = A - A.T
    dmc = dm + 1j * A
    # build grids / DF tensors once (not timed: one-time setup per trajectory)
    if xc != "HF":
        mfd.grids.build()
    mfd.get_veff(mold, dmc.real)
    hyb = (xc == "HF") or mfd._numint.libxc.is_hybrid_xc(xc)
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        v = mfd.get_veff(mold, dmc.real)
        if hyb:
            if xc == "HF":
                ka = 1.0
            else:
                omega, alpha, hyb_c = mfd._numint.rsh_and_hybrid_coeff(xc, spin=0)
                ka = hyb_c
            vk = mfd.get_k(mold, dmc.imag, hermi=2)
            if xc != "HF" and omega != 0:
                vk = vk * (alpha + hyb_c) / max(hyb_c, 1e-12)  # crude: LR-K same cost order
                mfd.get_k(mold, dmc.imag, hermi=2, omega=omega)  # time the LR K too
    t_fock = (time.perf_counter() - t0) / reps
    # gradient with the daughter Hamiltonian at the parent MOs (non-stationary DM)
    g = mfd.nuc_grad_method()
    if xc != "HF":
        g.grids = mfd.grids
    t0 = time.perf_counter()
    g.kernel(mo_energy=mfp.mo_energy, mo_coeff=mfp.mo_coeff, mo_occ=mfp.mo_occ)
    t_grad = time.perf_counter() - t0
    return dict(system=sysname, basis=basis, xc=xc, df=int(df), nao=mold.nao, nelec=mold.nelectron,
                threads=NTHREADS, t_scf=t_scf, scf_cycles=mfp.cycles if hasattr(mfp, "cycles") else -1,
                t_fock=t_fock, t_grad=t_grad)


JOBS = [
    ("HT", "aug-cc-pvtz", "pbe0", False),
    ("HTO", "cc-pvtz", "pbe0", True), ("HTO", "aug-cc-pvtz", "pbe0", True),
    ("HTO", "aug-cc-pvtz", "pbe", True), ("HTO", "aug-cc-pvtz", "camb3lyp", True),
    ("CH3T", "cc-pvtz", "pbe0", True), ("CH3T", "aug-cc-pvtz", "pbe0", True),
    ("C2H5T", "cc-pvtz", "pbe0", True),
    ("toluene-T", "6-31g**", "pbe0", True), ("toluene-T", "cc-pvtz", "pbe0", True),
    ("thymine-T", "6-31g**", "pbe0", True), ("thymine-T", "cc-pvtz", "pbe0", True),
    ("CuT", "def2-tzvp", "pbe0", True), ("CuT", "def2-qzvpp", "pbe0", True),
    ("TCo(CO)4", "def2-svp", "pbe0", True), ("TCo(CO)4", "def2-tzvp", "pbe0", True),
]

if __name__ == "__main__":
    sel = sys.argv[1:] or None
    out = "bench_results.csv"
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = None
        for job in JOBS:
            if sel and job[0] not in sel:
                continue
            try:
                r = run(*job)
            except Exception as e:
                print("FAIL", job, repr(e)[:200], flush=True); continue
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r)); 
                if new: w.writeheader()
            w.writerow(r); f.flush()
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
