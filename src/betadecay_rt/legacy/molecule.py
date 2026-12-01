# Copied verbatim from the predecessor project ~/projects/beta-decay/src/betadecay/molecule.py
# Original sha256: f4b767211eeac397e6a00348283cc8c8610007d01ac678b46ec9f21e5e6f39e1 (see data/legacy_manifest.csv). Do not edit; wrap or rewrite elsewhere.
from pyscf import gto


def build_HT_mol(R):
    if R<=0: raise ValueError("R must be greater than 0.")

    basis_conf=gto.basis.load("6-31g", "H")

    parent=gto.M(
        atom=f"H 0 0 0; H 0 0 {R}",
        unit="Bohr",
        basis=basis_conf,
        charge=0,
        spin=0,
        verbose=0,
    )
    daughter=gto.M(
        atom=f"H 0 0 0; He 0 0 {R}",
        unit="Bohr",
        basis=basis_conf,
        charge=1,
        spin=0,
        verbose=0,
    )
    return parent, daughter

def build_H2T_mol(r, R):
    if R <= 0 or r <= 0: raise ValueError("R and r must be greater than 0.")

    basis_conf=gto.basis.load("6-31g", "H")

    parent=gto.M(
        atom=f"H {-r/2} 0 0; H {r/2} 0 0; H 0 0 {R}",
        unit="Bohr",
        basis=basis_conf,
        charge=1,
        spin=0,
        verbose=0,
    )
    daughter=gto.M(
        atom=f"H {-r/2} 0 0; H {r/2} 0 0; He 0 0 {R}",
        unit="Bohr",
        basis=basis_conf,
        charge=2,
        spin=0,
        verbose=0,
    )
    return parent, daughter
# Isosceles Triangle with distance between two H: r, centre of H-H and T: R


if __name__ == "__main__":
    pass