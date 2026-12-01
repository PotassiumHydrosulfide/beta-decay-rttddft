"""RT-TDDFT / Ehrenfest dynamics after tritium beta decay (successor of the read-only `betadecay` project).

The numerical API is imported lazily (PEP 562), so the stdlib-only modules ``sites``, ``coord`` and
``transport`` can be imported in a Python without numpy/pyscf (e.g. a coordinator on a laptop).
"""
__version__ = "0.1.0"

_LAZY = {
    "AU_PER_FS": "constants", "FS_PER_AU": "constants", "M_H": "constants", "M_HE3": "constants",
    "M_T": "constants",
    "DecayPair": "pair", "at_geometry": "pair", "build_pair": "pair", "decay_center_basis": "pair",
    "Hamiltonian": "hamiltonian", "make_mf": "hamiltonian",
    "ElectronState": "propagate", "density_ao": "propagate", "magnus2_step": "propagate",
    "run_fixed": "propagate", "state_from_mos": "propagate",
    "energy_gradient": "forces",
    "EhrenfestRun": "ehrenfest",
}
__all__ = sorted(_LAZY)


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'betadecay_rt' has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals()) + __all__)
