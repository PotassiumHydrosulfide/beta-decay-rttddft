"""Named molecular systems for campaigns: (atoms [Angstrom], index of the tritium, default basis).

Same geometries as ``scripts/phase0/systems.py`` (near-equilibrium starting points, not optimized).
"""

HT = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.741))]
HTO = [("O", (0.0, 0.0, 0.117)), ("H", (0.0, 0.757, -0.469)), ("H", (0.0, -0.757, -0.469))]
_a = 1.087 / 3 ** 0.5   # CH4, C-H 1.087 A, tetrahedral; the last H is the tritium
CH3T = [("C", (0.0, 0.0, 0.0)), ("H", (_a, _a, _a)), ("H", (-_a, -_a, _a)), ("H", (-_a, _a, -_a)),
        ("H", (_a, -_a, -_a))]



def _ethane_t():
    """Staggered ethane (C-C 1.531, C-H 1.094 A, HCC 111.2 deg); atom 2 (a methyl H) is the tritium."""
    import math
    cc, ch, ang = 1.531, 1.094, math.radians(111.2)
    z, r = ch * math.cos(math.pi - ang), ch * math.sin(math.pi - ang)
    atoms = [("C", (0.0, 0.0, cc / 2)), ("C", (0.0, 0.0, -cc / 2))]
    for k in range(3):
        phi = 2 * math.pi * k / 3
        atoms.append(("H", (r * math.cos(phi), r * math.sin(phi), cc / 2 + z)))
    for k in range(3):
        phi = 2 * math.pi * k / 3 + math.pi / 3
        atoms.append(("H", (r * math.cos(phi), r * math.sin(phi), -cc / 2 - z)))
    return atoms


C2H5T = _ethane_t()

SYSTEMS = {
    "HT": (HT, 1, "aug-cc-pvtz"),
    "HTO": (HTO, 2, "aug-cc-pvtz"),
    "CH3T": (CH3T, 4, "cc-pvtz"),
    "C2H5T": (C2H5T, 2, "cc-pvtz"),
}

# Phase 2 production bases (docs/research_plan.md section 6.2); union basis on the decay centre
PHASE2_BASIS = {"HTO": "aug-cc-pvtz", "CH3T": "aug-cc-pvtz", "C2H5T": "cc-pvtz"}
