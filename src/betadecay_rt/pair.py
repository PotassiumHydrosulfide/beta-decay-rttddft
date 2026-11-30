"""Parent/daughter molecule pairs for the sudden T -> 3He quench.

The decaying centre carries the same basis functions in the parent and the daughter, so both
Hamiltonians act in one finite one-electron space (common-basis principle of the predecessor
project). Three choices are offered for the functions on that centre:

* ``"union"``    : H basis + He basis (default for this project)
* ``"parent"``   : H basis only (reproduces the predecessor project, H 6-31G on the He centre)
* ``"daughter"`` : He basis only
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import gto
from pyscf.data import elements, nist

from .constants import M_H, M_HE3, M_T

# Atom labels used for the decaying centre (digits are allowed in PySCF labels)
PARENT_LABEL = "H777"
DAUGHTER_LABEL = "He777"


def decay_center_basis(basis: str, mode: str = "union") -> list:
    """Basis functions placed on the decaying centre."""
    if mode == "union":
        return gto.basis.load(basis, "H") + gto.basis.load(basis, "He")
    if mode == "parent":
        return gto.basis.load(basis, "H")
    if mode == "daughter":
        return gto.basis.load(basis, "He")
    raise ValueError(f"unknown decay-centre basis mode: {mode!r}")


@dataclass
class DecayPair:
    parent: gto.Mole
    daughter: gto.Mole
    decay_index: int
    masses_parent: np.ndarray  # (natm,) electron masses
    masses_daughter: np.ndarray


def _default_mass(symbol: str) -> float:
    z = elements.charge(symbol)
    return elements.COMMON_ISOTOPE_MASSES[z] * nist.AMU2AU


def build_pair(
    atoms,
    decay_index: int,
    basis="6-31g",
    charge: int = 0,
    spin: int = 0,
    unit: str = "Angstrom",
    decay_basis: str = "union",
    ecp=None,
    verbose: int = 0,
    max_memory: int = 8000,
) -> DecayPair:
    """Build the parent (with T) and daughter (with 3He) molecules.

    Parameters
    ----------
    atoms : list of (symbol, (x, y, z))
        Geometry. ``atoms[decay_index]`` must be hydrogen (the tritium).
    basis : str or dict
        Basis for all non-decaying atoms; a dict maps element symbol -> basis.
        The decaying centre always gets :func:`decay_center_basis` built from the
        hydrogen/helium entries (``basis`` if str, else ``basis.get("H")``).
    charge, spin : parent charge and 2S. The daughter has charge + 1 and the same 2S.
    """
    sym = atoms[decay_index][0]
    if sym.strip().capitalize() not in ("H", "T"):
        raise ValueError(f"decaying atom must be hydrogen/tritium, got {sym!r}")
    bname = basis if isinstance(basis, str) else basis.get("H")
    center = decay_center_basis(bname, decay_basis)

    def make(label, chg):
        lines, bas = [], {}
        for i, (s, xyz) in enumerate(atoms):
            if i == decay_index:
                lab = label
                bas[lab] = center
            else:
                lab = "H" if s in ("T", "D") else s
                bas[lab] = basis if isinstance(basis, str) else basis[lab]
            lines.append(f"{lab} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}")
        return gto.M(atom="\n".join(lines), basis=bas, ecp=ecp, charge=chg, spin=spin,
                     unit=unit, verbose=verbose, max_memory=max_memory)

    mol_p = make(PARENT_LABEL, charge)
    mol_d = make(DAUGHTER_LABEL, charge + 1)

    mp, md = [], []
    for i, (s, _) in enumerate(atoms):
        if i == decay_index:
            mp.append(M_T); md.append(M_HE3)
        elif s in ("H",):
            mp.append(M_H); md.append(M_H)
        else:
            m = _default_mass("H" if s in ("T", "D") else s)
            mp.append(m); md.append(m)
    return DecayPair(mol_p, mol_d, decay_index, np.array(mp), np.array(md))


def at_geometry(mol: gto.Mole, coords_bohr: np.ndarray) -> gto.Mole:
    """Copy of ``mol`` at new nuclear coordinates (Bohr)."""
    return mol.set_geom_(np.asarray(coords_bohr), unit="Bohr", inplace=False)
