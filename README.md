# beta-decay-rttddft

Real-time TDDFT / Ehrenfest simulation of electron–nuclear dynamics immediately after tritium β⁻ decay (T → ³He⁺) in many-electron molecules, including transition-metal-containing molecules (Phase 4).

- Research plan: [`docs/research_plan.md`](docs/research_plan.md)
- Predecessor project (two-electron FCI + sudden projection + split-operator wavepackets for HT, H₂T⁺):
  `~/projects/beta-decay` — **read-only reference; this project does not depend on it.**
  When predecessor code or data is needed, copy the needed part into this folder
  (`src/betadecay_rt/legacy/`, `data/legacy/`, with a provenance header and the original sha256) or rewrite it here
  with a regression test against the predecessor results. Original hashes: `data/legacy_manifest.csv`.
- Per-step cost benchmark on the local Ryzen 7 9800X3D: [`benchmarks/`](benchmarks/)

## Layout

| Path | Contents |
|---|---|
| `docs/` | research plan and notes |
| `benchmarks/` | `bench_rt_cost.py` and measured timings (`results/`) |
| `src/betadecay_rt/` | RT-TDDFT / Ehrenfest driver (Phase 0); `legacy/` for code copied from the predecessor |
| `scripts/` | phase-specific run scripts |
| `data/` | generated data; `legacy/` for copied predecessor data; `legacy_manifest.csv` |
| `tests/` | regression tests (TiDES comparison, energy conservation, FCI benchmarks) |

## Environment (uv)

Managed with uv (`pyproject.toml` + `uv.lock`, Python ≥ 3.14, PySCF 2.15.1):

    uv sync --extra bench          # creates .venv from uv.lock
    uv run python benchmarks/bench_rt_cost.py HT

`requirements.txt` is kept only as a plain list; `uv.lock` is authoritative.

## Tests and Phase 0 checks

    uv run pytest -q                                   # 22 tests, < 1 min
    python scripts/phase0/tides_regression.py          # in an env with TiDES; refreshes tests/data/tides_reference.npz
    uv run python scripts/phase0/dt_scan.py HTO        # time-step / Magnus tolerance scan (fixed nuclei)
    uv run python scripts/phase0/ehrenfest_conservation.py HTO   # 20 fs energy conservation

## Running ensembles locally

Pin BLAS/OpenMP threads per process (unpinned concurrent runs were ~300x slower in testing):

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python scripts/<run>.py   # e.g. 4 processes x 2 threads

## Multi-server campaigns

Trajectory ensembles can be spread over heterogeneous Linux servers (x86_64 / aarch64) from a
local coordinator that needs only the Python standard library and SSH:

* `betadecay_rt.coord` - master manifest, assignment ledger, `sync` (harvest, rebalance, dispatch);
  usage and placement policy in its module docstring.
* `betadecay_rt.siteagent` - server-side commands (append, revoke, pack, ack, status, workers).
* `betadecay_rt.sites` - `sites.toml` profiles and environment fingerprints (`numerics_key`).
* `betadecay_rt.transport` - local, OpenSSH and Claude Science transports.
* `scripts/site/` - `push_code.sh` + `bootstrap.sh` (server onboarding), `twin_check.py`
  (cross-architecture agreement with `tests/data/twin_reference.npz`), optional systemd unit.

A trajectory always runs to completion on one site; only rows that have not started are moved.
