"""Phase 0 test systems: (atoms [Angstrom], index of the tritium, basis).

Geometries are near-equilibrium starting points for numerical tests, not optimized structures.
"""

HT = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.741))]
HTO = [("O", (0.0, 0.0, 0.117)), ("H", (0.0, 0.757, -0.469)), ("H", (0.0, -0.757, -0.469))]
# CH4 (C-H 1.087 A, tetrahedral); the last H is the tritium
_a = 1.087 / 3 ** 0.5
CH3T = [("C", (0.0, 0.0, 0.0)), ("H", (_a, _a, _a)), ("H", (-_a, -_a, _a)), ("H", (-_a, _a, -_a)),
        ("H", (_a, -_a, -_a))]

SYSTEMS = {
    "HT": (HT, 1, "aug-cc-pvtz"),
    "HTO": (HTO, 2, "aug-cc-pvtz"),
    "CH3T": (CH3T, 4, "cc-pvtz"),
}
