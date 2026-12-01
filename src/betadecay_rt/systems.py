"""Named molecular systems for campaigns: (atoms [Angstrom], index of the tritium, default basis).

Same geometries as ``scripts/phase0/systems.py`` (near-equilibrium starting points, not optimized).
"""

HT = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.741))]
HTO = [("O", (0.0, 0.0, 0.117)), ("H", (0.0, 0.757, -0.469)), ("H", (0.0, -0.757, -0.469))]
_a = 1.087 / 3 ** 0.5   # CH4, C-H 1.087 A, tetrahedral; the last H is the tritium
CH3T = [("C", (0.0, 0.0, 0.0)), ("H", (_a, _a, _a)), ("H", (-_a, -_a, _a)), ("H", (-_a, _a, -_a)),
        ("H", (_a, -_a, -_a))]

SYSTEMS = {
    "HT": (HT, 1, "aug-cc-pvtz"),
    "HTO": (HTO, 2, "aug-cc-pvtz"),
    "CH3T": (CH3T, 4, "cc-pvtz"),
}
