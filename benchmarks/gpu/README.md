# GPU 실험 (Phase 0, 선택): RX 9070 XT + GPU4PySCF (HIP/ROCm)

분석 샌드박스에는 GPU가 보이지 않으므로 이 실험은 **사용자 호스트에서** 실행한다. 목적은 RT-TDDFT/Ehrenfest
한 스텝의 비용 요소(Fock 빌드, 허수부 교환, 핵 기울기)가 CPU 대비 얼마나 빨라지는지 측정하는 것이다.
채택 기준: cc-pVTZ 크기 계(toluene-T, thymine-T, TCo(CO)₄)에서 `t_veff`와 `t_grad`가 **호스트 CPU 대비 2배 이상** 빠를 것.

알려진 제약 (2026-11-30 확인):
- RDNA4 FP64는 FP32의 1/32 (사양상 약 1.5 TFLOPS). 9800X3D의 이론 FP64 피크(약 1.3 TFLOPS)와 비슷하다.
- GPU4PySCF의 HIP 백엔드는 소스 빌드만 가능하고, XC 적분은 CPU의 libXC로 계산된다(README 명시).
- 상류 테스트 GPU는 gfx1151, gfx1100, MI300X이며 gfx1201(RX 9070 XT) 검증 사례는 확인하지 못했다.

## 1. 호스트 CPU 기준선 (GPU 불필요, 먼저 실행)

프로젝트 환경에서 실행한다. 샌드박스(논리 CPU 8개)에서 낸 비용 추정을 실제 16스레드로 보정하는 데 쓴다.

```bash
cd ~/projects/beta-decay-rttddft
uv sync --extra bench
uv run python benchmarks/gpu/bench_gpu.py --cpu-only
```

## 2. GPU 환경 (프로젝트 `uv.lock`과 분리된 별도 가상환경)

```bash
# ROCm 확인 (ROCm 7.x, Ubuntu 24.04/22.04 공식 지원)
rocminfo | grep -m1 gfx1201 && rocm-smi

# 별도 venv (Python 3.12: CuPy ROCm 휠 호환성 때문)
cd ~/projects/beta-decay-rttddft
uv venv .venv-gpu --python 3.12
source .venv-gpu/bin/activate
uv pip install pyscf==2.15.1 rdkit numpy scipy
uv pip install cupy-rocm-7-0          # 설치한 ROCm 버전에 맞는 CuPy ROCm 패키지 (CuPy 설치 문서 참조)

# GPU4PySCF를 HIP 백엔드로 소스 빌드 (프로젝트 폴더 밖에서)
git clone https://github.com/pyscf/gpu4pyscf ~/src/gpu4pyscf
cd ~/src/gpu4pyscf
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 pip install .

# 동작 확인
python -c "import cupy, gpu4pyscf; p=cupy.cuda.runtime.getDeviceProperties(0); print(p['name'], gpu4pyscf.__version__)"
```

## 3. 실행

```bash
cd ~/projects/beta-decay-rttddft
.venv-gpu/bin/python benchmarks/gpu/bench_gpu.py          # CPU와 GPU를 같은 환경에서 비교
```

결과는 `benchmarks/gpu/results/bench_gpu_cpu.csv`, `bench_gpu_gpu.csv`에 저장된다. 이 폴더에 남겨 두면
분석 쪽에서 바로 읽을 수 있다. 빌드나 실행이 실패하면 출력 로그를 그대로 전달하면 된다.

측정 항목 (daughter 분자, 붕괴 중심 union 기저, PBE0, RI-JK `def2-universal-jkfit`):

| 열 | 의미 | RT 스텝당 사용 횟수 |
|---|---|---|
| `t_scf` | SCF 수렴 | 궤적당 1회 (parent) |
| `t_veff` | 실수 밀도 Fock 빌드 (J + XC + K) | Magnus 스텝당 약 3–4회 |
| `t_kimag` | 반대칭 밀도 K 빌드 | Fock 빌드마다 1회 |
| `t_grad` | 핵 기울기 | 핵 스텝당 1회 |
