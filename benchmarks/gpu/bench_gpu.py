"""CPU (PySCF) vs GPU (GPU4PySCF, HIP/ROCm) timings for the per-step kernels of RT-TDDFT/Ehrenfest.

Run on the host (the analysis sandbox has no GPU). See README.md in this folder.

    python benchmarks/gpu/bench_gpu.py --cpu-only          # native CPU baseline (all host threads)
    python benchmarks/gpu/bench_gpu.py                     # CPU + GPU

Per system (daughter molecule, union basis on the decay centre, PBE0, RI-JK with def2-universal-jkfit):
  t_scf     : SCF to convergence
  t_veff    : one Fock build J+XC+K for a real density            (2 per Magnus step)
  t_kimag   : one K build for an antisymmetric density (hermi=0)  (imaginary exchange)
  t_grad    : one nuclear gradient                                (Ehrenfest force)
plus a dense FP64 matrix-multiply throughput test (numpy vs cupy).
Results: benchmarks/gpu/results/bench_gpu_<cpu|gpu>.csv
"""
import argparse
import csv
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_rt_cost as b  # noqa: E402  (geometries, union-basis builder; needs rdkit)
from pyscf import dft, lib  # noqa: E402

CASES = [("HTO", "aug-cc-pvtz"), ("CH3T", "aug-cc-pvtz"), ("toluene-T", "6-31g**"),
         ("toluene-T", "cc-pvtz"), ("thymine-T", "cc-pvtz"), ("TCo(CO)4", "def2-tzvp")]
AUX = "def2-universal-jkfit"


def timeit(fn, reps=3, sync=lambda: None):
    fn(); sync()                       # warm-up (kernel compilation, caches)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def gemm_tflops(n=4096, gpu=False):
    if gpu:
        import cupy as cp
        a = cp.random.random((n, n)); bm = cp.random.random((n, n))
        t = timeit(lambda: a @ bm, sync=cp.cuda.Device().synchronize)
    else:
        a = np.random.random((n, n)); bm = np.random.random((n, n))
        t = timeit(lambda: a @ bm)
    return 2 * n ** 3 / t / 1e12


def run_case(sysname, basis, gpu):
    atoms = b.SYSTEMS[sysname]
    mol = b.build(atoms, basis, parent=False)
    rng = np.random.default_rng(0)
    B = rng.normal(size=(mol.nao, mol.nao)) * 1e-3
    A = B - B.T
    mf = dft.RKS(mol, xc="pbe0").density_fit(auxbasis=AUX)
    mf.verbose = 0; mf.conv_tol = 1e-9
    if gpu:
        import cupy as cp
        sync = cp.cuda.Device().synchronize
        mf = mf.to_gpu()
        A = cp.asarray(A)
    else:
        sync = lambda: None
    t0 = time.perf_counter(); mf.kernel(); sync(); t_scf = time.perf_counter() - t0
    dm = mf.make_rdm1()
    t_veff = timeit(lambda: mf.get_veff(mol, dm), sync=sync)
    t_kimag = timeit(lambda: mf.get_k(mol, A, hermi=0), sync=sync)
    g = mf.nuc_grad_method(); g.verbose = 0
    t_grad = timeit(lambda: g.kernel(), reps=2, sync=sync)
    return dict(system=sysname, basis=basis, nao=mol.nao, device="gpu" if gpu else "cpu",
                threads=lib.num_threads(), t_scf=round(t_scf, 4), t_veff=round(t_veff, 5),
                t_kimag=round(t_kimag, 5), t_grad=round(t_grad, 5), e_tot=float(mf.e_tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--systems", nargs="*", help="subset, e.g. CH3T toluene-T")
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "results"); os.makedirs(out_dir, exist_ok=True)
    devices = ["cpu"] if a.cpu_only else ["cpu", "gpu"]
    info = {"cpu": platform.processor() or platform.machine(), "threads": lib.num_threads()}
    if "gpu" in devices:
        import cupy as cp
        import gpu4pyscf
        p = cp.cuda.runtime.getDeviceProperties(0)
        info.update(gpu=p["name"].decode() if isinstance(p["name"], bytes) else p["name"],
                    gpu4pyscf=gpu4pyscf.__version__, cupy=cp.__version__,
                    runtime=cp.cuda.runtime.runtimeGetVersion())
    print("env:", info, flush=True)
    for dev in devices:
        print(f"[{dev}] FP64 GEMM 4096: {gemm_tflops(gpu=(dev == 'gpu')):.2f} TFLOPS", flush=True)
        rows = []
        for sysname, basis in CASES:
            if a.systems and sysname not in a.systems:
                continue
            try:
                r = run_case(sysname, basis, dev == "gpu")
            except Exception as e:                      # keep going; report the failure
                print(f"[{dev}] {sysname}/{basis} FAILED: {e!r}"[:300], flush=True)
                continue
            rows.append(r); print(f"[{dev}]", r, flush=True)
        if rows:
            with open(os.path.join(out_dir, f"bench_gpu_{dev}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("done; results in benchmarks/gpu/results/", flush=True)


if __name__ == "__main__":
    main()
