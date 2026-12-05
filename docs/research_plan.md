# 다전자 분자에서 삼중수소 β 붕괴 직후의 비단열 동역학: RT-TDDFT/Ehrenfest 연구 계획

작성: 2026-11-30 · **개정 4: 2026-12-01** (Phase 0 완료, GCP 실행 체계 구축, GPU 실험 취소를 반영한 전면 재정리) · 상태 갱신 2026-12-02 (Phase 1 완료) · **개정 5: 2026-12-05** (Phase 2.0 사전 점검 반영, Phase 2 생산 설계)
작업 폴더: `~/projects/beta-decay-rttddft` · 선행 프로젝트: `~/projects/beta-decay` (읽기 전용)

---

## 0. 한눈에 보는 현재 상태

| 항목 | 상태 | 비고 |
|---|---|---|
| Phase 0 (드라이버·검증) | ✓ 완료 (11-30) | `betadecay_rt` 0.1.0, 유한차분 힘 ≤ 1e-8, TiDES 일치, 생산 설정 확정(§4). 상세는 부록 A |
| 원격 실행 체계 (GCP) | ✓ 완료 (12-01) | Spot VM `gcp-n4a` + 체크포인트 캠페인 + 자동 재시작, 선점 모의 시험 통과. VM은 꺼져 있음 |
| 생산용 초기조건 (Wigner·반동 샘플링) | ✓ 구현 (12-01) | `sampling.py`: 1D 정확 Wigner, 조화 Wigner(ZPE/열), β 스펙트럼 + β–ν̄ 반동. 다원자 생산 캠페인 연결은 Phase 2에서 |
| Phase 1 (HT·H₂T⁺ 근사 계층) | ✓ 완료 (12-02) | `docs/phase1_report.md`. 2 fs까지 모든 방법 일치(≤0.09 bohr), 그 뒤 Ehrenfest는 결합 채널(~60 %)을 잃음. FSSH는 정확. **Phase 2 방법 결정 필요** |
| Phase 1 후속: 채널 분해 초기화 | ✓ 완료 (12-04) | `docs/phase1_cr_report.md`. CR-TDDFT가 이봉 분포 복원, 남은 오차는 KS 채널 가중치(+0.04–0.05) |
| Phase 2.0 사전 점검 (F1–F5) | ✓ 완료 (12-05) | `docs/phase2pre_report.md`. 층화 CR, 정확 채널 표집, 상관 w₀(CASCI) 보정 −0.05, UKS 비용 4.7배 |
| Phase 2 생산 | 설계 결정 대기 | §5 Phase 2 rev 5. 설계 B(들뜬 채널 20 fs) ≈ 15,100 GCP 슬롯·시간 |
| Phase 3–4 | 대기 | §6 |
| OCI 서버 | 제안 단계 | 30일 시한 → Phase 2 설정 동결 후 가입 |
| GPU (RX 9070 XT) | **취소** (12-01) | FP64 1:32, GPU4PySCF HIP 미성숙. 관련 스크립트 삭제(이력은 git 258deba) |
| Octopus | 보류 | conda-forge 미제공, 소스 빌드 필요. Phase 3 교차검증에만 필요 |

---

## 1. 목표

선행 프로젝트는 HT와 H₂T⁺에서 2전자 singlet FCI + sudden projection + split-operator 파속으로 β 붕괴 직후(≈ 2 fs)의 핵 동역학을 계산했다. 이 프로젝트는 같은 질문을 **다전자 분자**로 확장한다.

1. **방법 검증**: 2전자계에서 정확 파속 → FCI-Ehrenfest → TDHF → TDDFT의 근사 계층을 분리하여, RT-TDDFT/Ehrenfest가 신뢰할 수 있는 관측량을 정한다.
2. **다전자 분자**: HTO, CH₃T, C₂H₅T(, 톨루엔 이성질체)에서 He 이탈 시간척도, 조각 전하(He 대 He⁺) 분지, 전자 비평형이 핵 결과에 주는 효과(BO-AIMD 대비).
3. **전이금속 분자** (사용자 추가): CuT 등 수소화물성 M–T 결합에서 붕괴할 때 He + M⁺ 대 He⁺ + M 분지와 d 전자 차폐.

## 2. 선행 프로젝트에서 이어받을 것

### 2.1 코드 자산 (`src/betadecay/`)

| 모듈 | 내용 | 재사용 방식 |
|---|---|---|
| `molecule.py` | parent/daughter `gto.M` 생성. daughter He 중심에 **H의 6-31G 기저를 그대로** 둠 | 같은 원칙(공통 기저)을 다전자 분자에 일반화 → `build_pair(mol, decay_atom_index)` |
| `electronic.py` | Löwdin 직교화, singlet FCI, 기하 간 overlap 기반 상태 추적 | 2전자 벤치마크용 **FCI-Ehrenfest** 드라이버의 전자 부분으로 재사용 |
| `nuclear.py` | DST-I split-operator, 유한차분 바닥상태 | 정확 양자 파속 기준값 재생성. Wigner 샘플링용 χ_p(R) 제공 |
| `*.npz` | HT·H₂T⁺ 1D/2D PES, 추적된 진폭 a_k(Q) | 벤치마크 비교 데이터 |

환경: Python ≥ 3.14, uv, PySCF ≥ 2.14 (현재 PyPI 최신 2.15.1 확인).

### 2.2 벤치마크 기준값 (선행 보고서에서 인용)

| 계 | 관측량 | FCI/파속 값 |
|---|---|---|
| HT | daughter 채널 가중치 k = 0, 1, 2 | 57.6 %, 19.2 %, 13.3 % (나머지 9.9 %) |
| HT | ⟨R⟩, 0 → 80 a.u. (1.94 fs), 무반동 | 1.45 → 1.97 bohr. 최종 밀도 극대 R ≈ 1.59, 2.71 bohr |
| HT | ⟨R⟩(80 a.u.), P∥ = −37.31 / 0 / +37.31 a.u. | 1.69 / 1.97 / 2.36 bohr |
| H₂T⁺ (1D, r 고정) | 채널 0, 2 가중치 | 59.9 %, 24.0 % |
| H₂T⁺ (1D) | ⟨R⟩, 0 → 80 a.u. | 1.43 → 1.91 bohr. 반동 시 1.55 / 1.91 / 2.34 |
| H₂T⁺ (2D) | 채널 조건부 ⟨r⟩ at 60 a.u. | 2.11 (k = 0), 2.26 (k = 2) bohr |

선행 연구의 한계로 명시된 항목(기저 수렴, 이온화 연속체 부재, 비단열 결합 무시, 고정 Jacobi 각)이 이번 프로젝트에서 부분적으로 해소된다. Ehrenfest는 비단열 결합을 평균장 수준에서 자동 포함하고, 3N 자유도를 모두 다루며, CAP/실공간 격자로 shake-off를 다룰 수 있다.

---

## 3. 이론 틀

### 3.1 Sudden 초기조건

t = 0⁻에서 parent KS 바닥상태 밀도행렬 P_p(Q₀)를 구한다(기저 {χ_μ}는 붕괴 중심에 H와 He 기저를 합친 **union 기저**를 parent와 daughter에 공통으로 둔다). t = 0⁺에서 Ĥ_KS^(d)[P](t)로 교체한다. 전자 수는 유지되고 분자 전하는 +1 증가한다(HTO → [HeOH]⁺).

- 평균 여기 에너지 ΔE_sud = E^(d)[P_p] − E^(d)_0. 전파 중 보존되는 양이므로 수치 검증 지표로 쓴다.
- 바닥상태 생존 확률 근사: P₀ ≈ |det(C_d0† S C_p,occ)|². KS 행렬식 간 overlap이며 HT에서 FCI 57.6 %와 비교한다.

### 3.2 Ehrenfest 운동방정식 (움직이는 원자중심 기저)

i Ċ = S⁻¹(F − iB) C, B_μν = ⟨χ_μ|d/dt χ_ν⟩
M_A R̈_A = −∂E/∂R_A (Hellmann–Feynman + Pulay + B 관련 항)

- 전파자: Magnus 2차 예측–수정(생산 설정은 §4). 핵은 Strang 분할 velocity-Verlet(Δt_N = n_e·Δt_e).
- 핵 질량: (m_H, m_T, m_³He) = (1836.152673, 5496.921536, 5495.885280) mₑ (선행과 동일). t < 0에서는 m_T, t > 0에서는 m_³He.

### 3.3 초기 핵 앙상블과 반동 (미구현, §5 Phase 1의 1.1)

- parent 해시안 → 조화 Wigner 분포(필요 시 HT는 선행 χ_p(R)의 정확 Wigner 함수)에서 N_traj ≈ 50–200개를 샘플링한다.
- 반동: 선행 연구처럼 He에 P = ±37.31 a.u.(종단점 부근)를 결정론적으로 주는 비교와, β 스펙트럼(Fermi 함수)과 β–ν̄ 각상관에서 사건별로 샘플링한 **현실적 분포**를 둘 다 사용한다. 질량중심 운동은 제거한다.

### 3.4 관측량

1. 내부 좌표 분포 ρ(R, t)(궤적 히스토그램)와 ⟨R⟩(t). 선행 1D/2D 결과와 직접 비교한다.
2. 붕괴 중심 주변 전하(Löwdin/Hirshfeld. Mulliken은 diffuse union 기저에서 무의미, 부록 A.3)와 조각 전하, 즉 He vs He⁺ 분지.
3. 해리 분지비(t ≈ 20–100 fs): 예) CH₃He⁺ → CH₃⁺ + He vs CH₃ + He⁺.
4. 투영 분석: 시간 의존 행렬식을 daughter ΔSCF/LR-TDDFT 상태에 투영한 근사 채널 분포. 단열 XC의 한계 때문에 정성 지표로만 쓴다.
5. 에너지 분배: 전자 여기, 핵 운동, 반동.
6. (CAP/실공간) shake-off 이온화 확률.

---

## 4. 확정된 수치 설정 (Phase 0 결과)

| 항목 | 값 | 근거 (부록 A) |
|---|---|---|
| 전파자 | Magnus-2 예측–수정, tol 1e-5 | 시간 대칭, HF 에너지 1e-11 Eh 보존. tol 1e-5는 1e-7과 같은 정확도에 Fock 빌드 25–30 % 절약 |
| 전자 Δt_e | **0.05 a.u.** | HTO 10 fs O–H 최대 오차 0.009 bohr (0.1에서는 0.08–0.13) |
| 핵 스텝 | 0.5 a.u. (n_e = 10) | 오차는 n_e가 아니라 Δt_e가 좌우 |
| 힘 | 정확 기울기 (Löwdin 항, 격자 응답 `grid_response=True`, DF 보조기저 응답) | 유한차분 ≤ 1e-8 Eh/bohr |
| 밀도 맞춤 | RI-JK, 보조기저 `def2-universal-jkfit` | cc-pVXZ-JKFIT에는 He 없음 |
| SCF | conv_tol 1e-10 | |
| 전하 분석 | 쌍극자, Löwdin, Hirshfeld | Mulliken 사용 금지 |
| 품질 감시 | 궤적별 에너지 변동 > 5 mEh이면 실패 처리 | 20 fs 시험: HT 0.45, HTO 0.41, CH₃T 0.74 mEh |
| 실행 배치 | 프로세스 × 스레드 고정(BLAS 스레드 고정 필수) | 로컬 4×2, GCP 12×1. 고정하지 않으면 ~300배 감속 |

알려진 문제: PySCF 2.15.1의 DF 기울기 `vk.aux` 부호 오류(반대칭 밀도)를 `forces.py`에서 보정했다(PySCF 보고 후보). CFM4(4차)는 시간 대칭이 아니어서 에너지가 표류하므로 실험 옵션으로만 둔다.

---

## 5. 작업 계획

### Phase 1: 2전자 벤치마크와 근사 계층 분리 — **다음 단계** (약 2–3주)

대상: HT, H₂T⁺. 기준값은 §2.2.

| 단계 | 전자 | 핵 | 분리되는 오차 | 상태 |
|---|---|---|---|---|
| A (기준) | FCI 채널 | 정확 파속(선행) | — | 선행 데이터를 `data/legacy/`로 복사 예정 |
| B | FCI 시간전파 | Ehrenfest 앙상블 | 평균장(Ehrenfest) 오차 | 미구현 |
| C | RT-TDHF | Ehrenfest | 단일 행렬식 오차 | 드라이버 준비됨 |
| D | RT-TDDFT (LDA, PBE, PBE0, CAM-B3LYP) | Ehrenfest | XC·단열 근사 오차 | 드라이버 준비됨 |

구현 (Phase 2–4 생산 캠페인에도 필요):
- 1.1 **초기조건 샘플링** (`betadecay_rt.sampling`, 신규): parent 해시안 → 조화 Wigner(ZPE) 분포. HT는 선행 χ_p(R)의 정확 Wigner 분포와 비교. **반동**: ±37.31 a.u. 결정론적 비교 + β 스펙트럼(Fermi 함수)과 β–ν̄ 각상관에서 사건별 샘플링. 질량중심 운동 제거. `campaign.init_campaign`에 연결한다.
- 1.2 **FCI-Ehrenfest (B)**: 선행 `electronic.py`(singlet FCI, Löwdin, 상태 추적)를 `src/betadecay_rt/legacy/`로 복사하고(출처·sha256 기록), 시간 의존 CI 계수 + FCI 힘으로 Ehrenfest를 구성한다. 선행 `nuclear.py`로 A를 재생성하는 회귀 테스트를 둔다.
- 1.3 **분석**: 채널 투영(daughter 상태로), ρ(R, t), ⟨R⟩(t), 조각 전하.

계산:
- 1.4 B 대 A: **이중 피크(R ≈ 1.59, 2.71 bohr) 분기가 Ehrenfest에서 어떻게 평균화되는지** 정량화. 단일 궤적에서 HT가 해리한 결과(부록 A.5)가 앙상블에서 어떻게 보이는지 확인.
- 1.5 C, D: 무반동 앙상블(각 100 궤적, 10 fs), 반동 ±(TDHF, PBE0), 기저 수렴(6-31G → aug-cc-pVTZ union).
- 1.6 **생산 설정 동결**: 함수(주: PBE0, 비교: CAM-B3LYP), 기저, 관측량 목록을 확정한다. 이후 Phase 2 캠페인과 OCI 가입이 이 시점에 맞춰진다.

병행 (비용 절감 후보, 성공 시 Phase 2–4 비용이 비례해서 준다):
- 1.7 시간 대칭 4차 전파자(가우스 노드 자기일관 CFM4 또는 Gauss–Legendre). Δt_e를 2–4배 키울 수 있으면 비용도 그만큼 준다.
- 1.8 union 기저에서 가장 조밀한 He 함수 정리 → Δt_e 증가 가능성 점검.

산출물: 근사 계층 오차 표, ⟨R⟩(t)·ρ(R, t) 비교 그림, "TDDFT-Ehrenfest로 신뢰할 수 있는 관측량" 목록.

### Phase 2: 다전자 분자 (GCP 장기 실행, 약 2개월)

| 분자 | daughter | 질문 | 비교 대상 |
|---|---|---|---|
| **HTO** | [HeOH]⁺ | He 이탈 시간척도, OH⁺ 여기(바닥상태 삼중항 → UKS) | Ikuta 외 (≈ 3.6 eV) |
| **CH₃T** | CH₃He⁺ | 반발성 PES 위 즉시 해리, CH₃⁺ + He 대 CH₃ + He⁺ | Ikuta (II) P₀ 66.5 %, Snell/Wexler 질량분석 |
| **C₂H₅T** | C₂H₅He⁺ | 해리 후 C₂H₅⁺ 재배열, 2차 해리 | Ikuta (II) 64.8 % |
| 톨루엔-T (메틸·para 2종) | — | 위치(이성질체) 효과 | Okuno 1978 |
| (선택) thymine-T | — | 생물학적 손상 전구 과정 | Sassi 2014 |

- 2.1 parent 최적화와 해시안, Wigner 앙상블(1.1).
- 2.2 Ehrenfest 앙상블 0–50 fs(톨루엔 30 fs). 규모는 §6.
- 2.3 스핀: RKS 대 UKS(broken symmetry). 해리 극한의 조각 전하·스핀이 정수에 가까운지 확인.
- 2.4 BO-AIMD(daughter 바닥 PES)와 비교 → 전자 비평형의 효과.
- 선결 조건: 실험 조각 분포 원문(Snell/Wexler 1950년대, HT·CH₃T) 확보.

#### Phase 2 생산 설계 rev 5 (2026-12-05, Phase 2.0 결과 반영)

`docs/phase2pre_report.md`의 결과를 반영해 위 2.2–2.3을 다음으로 바꾼다.
- **초기화**: 층화 채널 분해로 한다. 기하마다 바닥 채널(RKS, 가중치 W₀)과 들뜬 채널 1개(BS-UKS, `channels.sample_excited`로 컷오프 없이 정확 표집)를 돌린다. 연속체 유사 채널(ε > 0)은 빼고 가중치를 기록한다. 채널 행렬식은 frozen이고, daughter 일중항 RKS를 기준으로 한다.
- **앙상블**: 0 K Wigner와 사건별 반동을 쓴다. 기하 수는 HTO·CH₃T가 PBE0 50, CAM-B3LYP 15이고, C₂H₅T는 PBE0 25다. 바닥 채널은 50 fs까지 전파한다.
- **들뜬 채널 전파 시간**: 설계 B(20 fs)를 권장한다. 첫 회수 때 들뜬 채널 10개를 50 fs까지 돌려 운명이 20 fs 이후에 바뀌지 않는지 확인한다.
- **분지비 보고**: KS 가중치 결과와 혼합 궤도 CASCI 기하별 w₀로 다시 가중한 결과를 함께 낸다(PBE0 보정 −0.05).
- **전하 분석**: Hirshfeld와 쌍극자를 기본으로 하고, Löwdin은 union 기저에서 He 전하를 음수로 준다.
- 2.4 BO-AIMD 비교는 유지한다.

### Phase 3: 이온화와 Ehrenfest 너머 (선택)

- 3a **Shake-off**: PySCF + CAP로 이온화 확률과 그 뒤의 Coulomb 폭발 경로(HTO, CH₃T, 각 50 궤적 × 20 fs). OCI에 배정.
- 3b 분기 보정(MASH/RADIANT, MTEF): 원래 추정 208일로 자원 밖. **보류**. 2상태 부분계 시험만 여유가 생기면 한다.
- 3c 양자 핵(RT-NEO): 접근 경로 미확인, 보류.

### Phase 4: 전이금속 분자에서 T의 붕괴 (사용자 추가)

**질문.** O–T·C–T(양성자성 T^δ+)와 달리 Cu–T 같은 금속 수소화물에서는 T가 수소화물성(T^δ−)이므로 붕괴 직후 He 주위에 전자가 더 많이 남는다. "He + M⁺"가 우세하고 He⁺ 생성과 Coulomb 반발이 억제되는지, 금속 d 전자가 전하 결손을 얼마나 빨리 차폐하는지 본다.

| 분자 | daughter | 계획 |
|---|---|---|
| **CuT** | [CuHe]⁺ | 4.1 정적 기준: CASSCF(parent) → daughter CASCI 투영 + 1D 파속(선행 파이프라인, 로컬). 4.2 앙상블: PBE0 100, CAM-B3LYP·TPSSh·UKS-PBE0·X2C 각 30, def2-QZVPP 점검 10 (def2-TZVP, 50 fs) |
| AgT, AuT | [AgHe]⁺, [AuHe]⁺ | def2-ECP, PBE0 각 50 궤적 (11족 경향, 상대론) |
| TCo(CO)₄ | [HeCo(CO)₄]⁺ | def2-SVP, PBE0 30 궤적 × 30 fs (리간드 장에 의한 전하 분산) |
| PdT/TiT₂ 클러스터 | — | 예산 밖, 제외 |

관측량: He 주위 전하(He 대 He⁺), M의 d 점유 변화(Löwdin/IAO), [MHe]⁺ 해리 시간과 운동에너지, 반동 방향 의존성. 붕괴 중심은 union(H+He) 기저, 금속은 def2 계열.

### Phase 5: 정리

재현 가능한 스크립트, 데이터(HDF5/npz), 그림, 보고서 또는 논문 초안.

---

## 6. 계산 규모와 자원 배분 (핵심 설계)

### 6.1 자원

| 자원 | 사양 | 가용 기간 | 처리량 (로컬 샌드박스 = 1) | 상태 |
|---|---|---|---|---|
| 로컬 | Ryzen 7 9800X3D (샌드박스는 논리 CPU 8개) | 상시 | 1.0 | 개발·Phase 1·정적 계산 |
| GCP `gcp-n4a` | n4a-custom-12-24576 Spot (Axion 12코어), us-central1-b | $300 크레딧으로 약 75일 (Spot ≈ $0.17/h). 단 체험 크레딧의 **유효기간(가입 후 90일)** 확인 필요 | **0.82** (C₂H₅T 12×1 실측) | 준비 완료, 꺼짐 |
| OCI (제안) | A1.Flex 16코어 + E6.Flex 4 OCPU, on-demand | 가입 후 **30일** (크레딧 $300 ≈ 28일분) | 미측정, 약 1.0으로 가정 | 미가입 |
| GPU | RX 9070 XT | — | — | **취소** |

### 6.2 핵심 설계의 비용

원래 설계(부록 A.4: Phase 2 150–363일, Phase 4 109–178일)는 위 자원의 몇 배다. 궤적 수와 함수 비교를 질문에 필요한 만큼으로 줄였다. 비용은 Phase 0 실측 스텝 비용(Δt_e = 0.05, Fock 3.3회/스텝, 동시실행 이득 1.5배) 기반이며, 작업별 값은 `benchmarks/results/core_design_cost.csv`에 있다.

| Phase | 내용 (궤적 수 × 시간) | 로컬 기준 일수 | 배정 |
|---|---|---:|---|
| 1 | HT, H₂T⁺ aug-cc-pVTZ: 함수 5종 × 100, 반동 ±(TDHF, PBE0) × 100, 기저 점검 60 (10 fs) | 5.5 | 로컬 |
| 2 | HTO aug: PBE0 100, CAM 30, UKS 30 (50 fs) | 7.4 | GCP |
| 2 | CH₃T aug: PBE0 100, CAM 30, UKS 30 (50 fs) | 20.3 | GCP |
| 2 | C₂H₅T cc-pVTZ: PBE0 50 (50 fs) | 8.5 | GCP |
| 2 | 톨루엔-T 6-31G** 2종 × 30 (30 fs) | 9.9 | OCI |
| 3a | CAP: HTO, CH₃T 각 50 (20 fs) | 5.7 | OCI |
| 4 | CuT/AgT/AuT (위 표) | 9.0 | GCP |
| 4 | TCo(CO)₄ def2-SVP 30 (30 fs) | 5.1 | OCI |
| (선택) | thymine-T 6-31G** 30 (30 fs) | 6.5 | OCI 여유분 |
| **합계** | | **71** (+6.5) | |

배정 합계: **GCP 45.1 로컬일 ≈ 55 VM일** (75일 중 약 20일은 선점·재시작 지연과 Phase 1 초과분 여유), **OCI 20.7 로컬일** (+ 선택 6.5), 로컬 5.5일 + FCI-Ehrenfest·CuT 정적 계산. 1.7–1.8의 비용 절감이 성공하면 여유분을 궤적 수 증가(통계 오차 감소)에 쓴다.

**개정 5 비용(2026-12-05, 실측 단가)**: Phase 2 층화 설계를 GCP 슬롯·시간으로 다시 계산했다. 설계 A(두 채널 50 fs)는 29,920 h, 설계 B(들뜬 채널 20 fs)는 15,117 h다. 위 핵심 설계를 같은 단가로 계산하면 17,810 h다. 설계 B의 일수는 GCP 12슬롯만 쓰면 58일, AWS 4대를 더하면 42일, 로컬 6코어까지 더하면 26일이다(효율 90 %). 상세는 `data/phase2/phase2pre_phase2_cost_revised.csv`에 있다. 비용의 가장 큰 변수는 UKS Fock 빌드 비용(RKS의 4.7배)이다.

**Fock 비용 최적화 이후(2026-12-05, `docs/phase2_fock_cost.md`)**: 궤도 경로 K를 기본값으로 바꾸고 UKS `to_orth`의 einsum 문제를 수정했다. 궤적은 이전 코드와 1e-12 bohr 이내로 같다. 스텝 비용은 RKS 1.44배, UKS 3.7배 줄었고, UKS/RKS 비는 1.85다. Phase 2 비용은 설계 A 9,988 h, 설계 B 6,072 h(+ 50 fs 검증 895 h)다. GCP와 AWS 4대를 쓰면 A는 28일, B는 17일 걸린다.

### 6.3 일정 (목표)

| 기간 | 로컬 | GCP | OCI |
|---|---|---|---|
| 12-01 – 12-14 | Phase 1 구현(1.1–1.3), 전파자 개선(1.7) | 꺼짐 | — |
| 12-08 – 12-21 | Phase 1 계산·분석, **설정 동결(1.6)** | (선택) Phase 1 일부 | — |
| 12-21경 – 2월 중순 | CuT 정적 기준(4.1), Phase 2 중간 분석 | Phase 2 (HTO → CH₃T → C₂H₅T), 이어서 Phase 4 CuT/AgT/AuT | 12월 말 가입 → 1월 말까지: 톨루엔, TCo(CO)₄, CAP, (thymine) |
| 2월 – 3월 | Phase 5 정리 | 종료 | 종료 (A1 2 OCPU는 Always Free로 유지 가능) |

GCP 체험 크레딧이 2월 중순 전에 만료되면 Phase 4 CuT를 로컬이나 OCI로 옮긴다.

---

## 7. 주요 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| Ehrenfest 평균장이 분기를 놓침 (HT 단일 궤적이 이미 해리) | 결합/해리 분지비 왜곡 | Phase 1 B 대 A로 크기 정량화. 분지비는 앙상블 통계와 함께 "Ehrenfest 상한/하한"으로 보고 |
| 단열 XC가 shake-up·이중 여기를 기술하지 못함 | 채널 분포·여기 에너지 왜곡 | FCI(2전자) 대비 정량화, TDHF 병행. 결론은 핵 관측량 위주 |
| 해리 극한 분수 전하(비국소화 오차) | He 대 He⁺ 분지 오판 | CAM-B3LYP, UKS, 전하 분석 방법 간 비교 |
| 기저 연속체 부재 | shake-off 누락 | CAP(3a), 이온화 확률 상한 보고 |
| 전이금속 정적 상관, 상대론 | 함수 의존성, M–T 극성 오판 | CuT CASCI 기준(4.1), 함수 3종 + RKS/UKS, ECP 대 X2C |
| 계산 자원 부족·Spot 선점/재고 부족 | 일정 지연 | 핵심 설계(§6), 체크포인트 재시작(검증됨), 비용 절감(1.7–1.8), 작업 재배정 |
| GCP 체험 크레딧 유효기간 | 캠페인 중단 | 콘솔에서 만료일 확인, 우선순위 순서(HTO → CH₃T → C₂H₅T → CuT)로 실행 |
| 실제 Spot 선점·재고 부족은 아직 관측 안 됨 | 복구 지연 | 첫 생산 캠페인 초기에 events.csv 감시 |
| 실험 분지비 원문 미확보 | 정량 검증 약화 | Phase 2 착수 전 Snell/Wexler 원문 회수 |
| BLAS 과구독 | 수백 배 감속(측정됨) | 스레드 수 고정(캠페인 러너가 설정) |

---

## 8. 바로 할 일

1. 사용자 결정: 설계 A 대 B(들뜬 채널 전파 시간), 기하 수, CAM 부분집합 크기, 사이트(GCP·AWS·로컬, OCI 가입 시점).
2. ✓ UKS Fock 비용 줄이기(12-05): 궤도 경로 K와 `to_orth` 수정을 적용했다(`docs/phase2_fock_cost.md`). 다음 비용 지렛대는 XC 격자 적분이다.
3. `make_p2_campaign.py`로 HTO 생산 캠페인을 만든다(정확 표집, 반동). 첫 회수 때 들뜬 채널 20 fs 검증과 계 크기별 사이트 speed 보정을 한다.
4. Hirshfeld 전하를 관측량에 추가한다.
5. 몇 주 동안 이어지는 캠페인의 coordinator 동기화 위치(이 샌드박스 대 원격 상시 노드)를 정한다.
6. Snell/Wexler 원문을 확보하면 HT·CH₃T 조각 분포를 대조한다.

---

## 9. 소프트웨어 후보와 선택

| 패키지 | 역할 | 장점 | 주의점 | 상태(확인 결과) |
|---|---|---|---|---|
| **PySCF 2.15.1** | 주 엔진: 적분, SCF, LR-TDDFT, 해시안 | 선행 코드와 동일. Z와 기저를 자유롭게 분리 가능(선행처럼 He 중심에 H 기저를 부착하거나 원자별 basis dict로 union 기저 지정) | 분자용 RT/Ehrenfest 공식 모듈이 없음 → 자체 드라이버 또는 TiDES 사용 | PyPI 확인 ✓ |
| **TiDES** (Kretchmer group) | PySCF 기반 RT-SCF·**RT_Ehrenfest** 클래스 | Python. RHF/UHF/RKS/UKS 전파, 관측량 훅 | 반드시 **GitHub**(`jskretchmer/TIDES`)에서 설치. PyPI의 `tides`는 무관한 조석 API 패키지 | GitHub 접근 ✓ |
| `pyscf/rt` | 최소 RT-TDDFT 확장 | 참고 구현 | v0.1(2021), 고정핵 | GitHub 접근 ✓ |
| **Octopus** | 교차검증, shake-off, MTEF | 실공간 격자(연속체 표현), 흡수 경계, 핵 전하를 임의로 지정한 all-electron 종 | 컴파일 또는 conda-forge 필요. 경계 근처 He 핵의 격자 수렴 | conda-forge에 없음 → 소스 빌드 필요, **보류** |
| CP2K / NWChem | 대체 Gaussian RT-Ehrenfest | 대형 계, 주기계 | 입력 기반이라 Z 변경 처리에 우회가 필요 | 미확인 |
| RADIANT / TDMASH_pack | Ehrenfest를 넘는 분기 동역학 | RT-TDDFT 기반 surface hopping | 2상태 MASH. β 붕괴처럼 다상태가 채워지는 경우에는 확장이 필요 | GitHub 접근 ✓ |
| GPU4PySCF (HIP/ROCm) | RX 9070 XT 가속 | J/K·기울기 GPU 오프로드 | 소스 빌드 필요, HIP에서 XC는 CPU, FP64 1:32 | **사용 안 함** (2026-12-01 GPU 실험 취소) |
| RT-NEO (Q-Chem, FHI-aims, PySCF-NEO 포크) | T/He 핵 양자화 | 선행 연구의 양자 핵 효과와 직접 연결 | 접근 경로와 라이선스 확인 필요 | 미확인 |

**결정**: (a) 주 엔진은 PySCF 위의 **자체 RT-Ehrenfest 드라이버**이고, TiDES 구현을 참조 및 회귀 테스트 기준으로 삼는다. (b) 교차검증과 이온화는 Octopus(가능하면)나 PySCF+CAP로 한다. (c) 분기 효과는 FCI-Ehrenfest 대비 정확 파속 비교로 정량화하고, 필요 시 MTEF/MASH를 선택적으로 쓴다.

자체 드라이버를 택한 이유는 다음과 같다. β 붕괴 시뮬레이션의 핵심인 (1) parent/daughter 공통 기저, (2) t = 0에서 전자 상태는 유지하고 Z만 바꾸는 처리, (3) 시간 의존 KS 행렬식을 daughter 상태에 투영하는 분석은 범용 코드의 입력 수준에서 다루기 어렵다. 반면 PySCF로는 이 세 가지를 모두 직접 통제할 수 있다.

---

## 10. 관련 문헌

### 10.1 분자 내 삼중수소 β 붕괴: 정적 이론과 실험

1. T. A. Claxton, S. Schafroth, P. F. Meier, *Phys. Rev. A* **45**, 6209 (1992). HT, CH₃T의 sudden-approximation 최종상태 확률. 선행 연구의 기준 문헌. (doi:10.1103/PhysRevA.45.6209)
2. N. Doss, J. Tennyson, A. Saenz, S. Jonsell, *Phys. Rev. C* **73**, 025502 (2006). T₂/DT/HT 최종상태 분포, 반동 포함. (doi:10.1103/PhysRevC.73.025502)
3. L. I. Bodine, D. S. Parno, R. G. H. Robertson, "Assessment of molecular effects on neutrino mass measurements from tritium β decay", *Phys. Rev. C* (2015), arXiv:1502.03497. 분자 효과, 반동, 해리 이온 에너지를 리뷰함.
4. S. Ikuta, K. Okuno, K. Yoshihara, T. Shiokawa, "Fragmentation by β-decay in tritium-labelled compounds. I. HT", *J. Nucl. Sci. Technol.* **14** (1977). HHe⁺의 약 60 % 이상이 해리하지 않는다는 결과.
5. 같은 저자 그룹, "… (II): Dissociation of daughter species in tritiated alkanes", *J. Nucl. Sci. Technol.* **14**(9) (1977), doi:10.1080/18811248.1977.9730816. **CH₃He⁺, C₂H₅He⁺의 바닥상태는 반발성이라 즉시 CH₃⁺/C₂H₅⁺ + He로 해리**하고, 바닥상태 전이확률은 66.5 %, 64.8 %(STO-3G). → 다전자 RT-TDDFT의 1차 검증 표적.
6. Okuno, Yoshihara, Shiokawa, "… Pt. 4. Isomer effect in tritiated propanes and toluenes" (1978). 이성질체별 조각 이온 분포 **실험값**과 MINDO/2 해석. → 분지비 비교 대상.
7. Ikuta 외, "Tritium decay and its effects on simple molecule" (INIS). HTO 붕괴 후 OH⁺ 조각이 고여기 상태(약 3.6 eV 방출)라는 결과. → HTO 표적의 동기.
8. (회수 필요) Snell, Pleasonton 등 1950년대 HT·CH₃T·C₂H₅T 붕괴 조각 질량분석 실험(Wexler 등). 분지비의 실험 기준값이며, 이번 조사에서 원문 수치는 아직 확인하지 못했다.

### 10.2 핵 변환(transmutation) 후 동역학: 시뮬레이션 선례

9. J. Kohanoff, A. A. Correa, G. Gribakin, C. Johnston, A. Saúl, "Radioactive decay of ⁹⁰Sr in cement: a non-equilibrium first-principles investigation", *Eur. Phys. J. D* **75**, 248 (2021), doi:10.1140/epjd/s10053-021-00202-8. **Z → Z+1 갑작스러운 변화를 rt-TDDFT + Ehrenfest로 직접 시뮬레이션한, 방법론적으로 가장 가까운 선례**이다. 붕괴 위치의 원자가 전하가 1 fs 이내에 진동 후 안정화된다.
10. M. Sassi, D. J. Carter, B. P. Uberuaga, C. R. Stanek, N. A. Marks, "Carbon-14 decay as a source of non-canonical bases in DNA", *BBA – General Subjects* (2014). VASP 기반 BO-AIMD로 ¹⁴C → ¹⁴N 반동과 결합 파괴를 계산. 같은 그룹의 *J. Phys. Chem. B* **118**, 10430 (2014)에는 수소결합 교란 결과가 있다. → 이 연구들은 **전자 비평형을 무시한 BO 근사**이므로, 본 프로젝트가 RT-TDDFT로 차별화되는 지점이다.
11. 삼중수소 치환 DNA/고분자의 ReaxFF MD(Jpn. J. Appl. Phys. 2019, arXiv:2407.05970). He를 제거하는 "scar model"만 쓰고 전자 과정은 없다. → 다중 스케일 연결 대상.
12. 그래핀 결합 삼중수소(PTOLEMY): arXiv:2203.11228 등. ³He⁺ 최종상태와 기판 전자 shake-up(X-ray edge, arXiv:2202.07406). → 확장 표적(주기계 RT-TDDFT).

### 10.3 방법론: RT-TDDFT/Ehrenfest와 그 한계

13. CP2K RT-TDDFT/Ehrenfest(움직이는 원자중심 기저의 Pulay 항, B 행렬): arXiv:2508.15559, arXiv:2607.22916.
14. PySCF 주기계 RT-TDDFT 구현(RT-TDHF/TDDFT, restricted/unrestricted/generalized, Ehrenfest, **복소 흡수 퍼텐셜(CAP)로 이온화 처리**). *Int. J. Quantum Chem.* 계열 2023(eScholarship qt3r84x9zv).
15. Octopus 최신 개발 보고: arXiv:2611.12018. 실공간, all-electron(δ 또는 Gaussian 핵 전하), **multi-trajectory Ehrenfest(MTEF)**.
16. R. Zhou, J. O. Richardson, "Surface hopping dynamics on adiabatic states propagated with real-time TDDFT", arXiv:2610.41686 (2026-10). Ehrenfest의 평균장이 **파속 분기(branching)를 기술하지 못한다**는 점을 지적하고, RT-TDDFT와 MASH를 결합. 구현은 TDMASH_pack, RADIANT(GitHub).
17. Real-time NEO-TDDFT(Hammes-Schiffer 그룹): arXiv:2605.27344(constrained traveling proton basis), arXiv:2407.18842. **경핵(H/T/He)을 양자적으로** 다루는 RT 방법이다.
18. 단열 XC 근사의 한계: shake-up은 단열 XC로 기술되지 않음(*Commun. Chem.* 2021, ionised adenine), 비단열 TDDFT 리뷰 arXiv:2302.11366. sudden-quench 초기조건의 이론적 정당성(Runge–Gross 정리가 비정상 초기상태를 허용함)은 Gross & Maitra, *Introduction to TDDFT*, Ch. 4.
19. Sudden ↔ adiabatic 전이: arXiv:nucl-th/9805040. 3H β 전자(평균 5.7 keV)에서는 sudden 근사가 타당하다는 근거.

### 10.4 금속–삼중수소 계와 ³He (Phase 4 관련)

20. "Consequences of helium production from the radioactive decay of tritium on the properties of palladium tritide", *Phys. Rev. B* **66**, 014105 (2002). ³He 반동 에너지가 약 1.03 eV로 원자 변위를 만들기에는 작고, ³He가 생성된 팔면체 자리에 준안정 상태로 남는다는 정적 전자구조 계산 결과.
21. 같은 계열의 MRS 1998 학회 논문(PdT)과 TiT₂ 평면파 계산(2005, ETDE 20796487). ³He가 인접 M–T 결합을 강화하고 Ti–T σ 결합을 고갈시킨다는 결과.
22. R. Lässer, *Tritium and Helium-3 in Metals* (Springer, 1989), doi:10.1007/978-3-642-73510-3. 금속 삼중수소화물과 ³He 거동 총설.
23. 금속 삼중수소화물의 ³He 대량 방출 거동 모형: arXiv:2604.26697 (2026).

이번 조사 범위에서는 **분자 전이금속 수소화물에서 T 붕괴 직후의 실시간 전자–핵 동역학을 다룬 연구를 찾지 못했다**(정적 고체 계산만 확인됨). 따라서 Phase 4는 새로운 기여가 될 수 있다. 단, 이는 제한된 웹 검색에 근거한 판단이므로 Phase 4 착수 전에 체계적 문헌 검색으로 확인한다.

---

## 11. 프로젝트 구조와 폴더 정책

- **작업 폴더** `~/projects/beta-decay-rttddft/` (git, master). 모든 코드·데이터·문서를 둔다.
- **선행 폴더** `~/projects/beta-decay/`는 읽기 전용 참조. 이 프로젝트는 선행 폴더에 의존하지 않는다(경로 import 금지). 필요한 코드는 `src/betadecay_rt/legacy/`, 데이터는 `data/legacy/`로 복사하고 출처와 sha256(`data/legacy_manifest.csv`)을 기록하거나, 새로 작성하고 회귀 테스트를 둔다.
- 환경은 uv(`pyproject.toml` + `uv.lock`, Python 3.14, PySCF 2.15.1). TiDES는 회귀 기준 전용으로 별도 환경에 둔다.

```
beta-decay-rttddft/
├── docs/                     research_plan.md (이 문서), gcp_operations.md, figures/
├── src/betadecay_rt/         constants, pair, hamiltonian, propagate, forces, ehrenfest,
│                             analysis, checkpoint, campaign, systems (+ sampling, legacy/ 예정)
├── scripts/phase0/           TiDES 회귀, Δt 스캔, 에너지 보존, 그림
├── scripts/gcp/              vm/ (systemd 워커, 동기화), restarter/ (Cloud Run, deploy.sh, bdrt-ctl.sh)
├── benchmarks/               bench_rt_cost.py, results/ (비용 측정·추정)
├── data/                     phase0/, legacy_manifest.csv (+ legacy/ 예정)
└── tests/                    test_phase0, test_campaign, test_gcp_scripts
```

---

## 부록 A. Phase 0 결과 상세 (2026-11-30)

코드: `src/betadecay_rt/` 0.1.0. 테스트: `tests/test_phase0.py`, 13개 통과. 그림: `docs/figures/phase0_validation.png`.
데이터: `data/phase0/`. 계산은 모두 분석 샌드박스(논리 CPU 8개)에서 수행했다.

### A.1 구현

- **sudden quench**: parent KS 행렬식을 Löwdin 직교 기저 계수 C′로 옮긴 뒤, t = 0⁺부터 daughter 해밀토니안으로 전파한다. 붕괴 중심에는 union(H+He) 기저를 둔다.
- **복소 밀도 P = R + iA**: 허수부 A는 정확 교환 항에만 들어간다. F = … − i(k/2)K[A](RKS), E에는 +(k/4)Tr[K[A]A]를 더한다. 이로써 dE = Re Tr[F dP]가 성립한다.
- **전파자**: 2차 Magnus(암묵적 중점 규칙, 예측–수정).
- **Ehrenfest**: Löwdin 계수를 이어 가는 방식이며, 힘은 E(C′, R)의 정확한 기울기다(Löwdin 미분 항, 격자 응답, DF 보조기저 응답 포함). 적분은 Strang 분할(kick–drift–전자–drift–kick)을 쓰고, 동위원소 질량(T, ³He)을 적용한다.

### A.2 검증

| 항목 | 결과 |
|---|---|
| 정지 상태(parent 바닥상태를 parent H로 전파) | ΔE < 1e-10 Eh, max\|ΔP\| < 1e-6 |
| 유한차분 힘 (HF/PBE0/CAM-B3LYP, RKS/UKS, 4중심/DF, \|Im P\| ≈ 1) | 오차 ≤ 1e-8 Eh/bohr (11개 설정) |
| TiDES 1.0.0 대비, 고정핵 (HTO 6-31G, HF/PBE0) | 에너지·쌍극자 차이 ~1e-11 |
| TiDES 대비, Ehrenfest (HT 6-31G HF) | 핵간거리 차이 3.3e-7(Δt = 0.05) → 5.4e-8(Δt = 0.02) bohr, O(Δt²) |
| HF 에너지 보존 (Magnus-2) | 1e-11 Eh (시간 대칭 적분기) |
| 생존 확률 P₀ = \|⟨Φ_d0\|Φ_p⟩\|², HT/6-31G, R_e | RHF 61.5 %, PBE0 63.2 % (FCI 핵 분포 평균 57.6 %) |

**PySCF 2.15.1 문제 발견**: 반대칭 밀도행렬에 대한 DF 기울기의 보조기저 응답(`vk.aux`)이 부호가 반대로 나온다. 3중심 항은 정확하다. `forces.py`에서 보정했고, 유한차분 진단 스크립트는 `scripts/phase0/diag_df_aux_sign.py`이다. PySCF에 보고할 후보다.

**보조기저**: cc-pVXZ-JKFIT 계열에는 He 함수가 없다. 그래서 DF 기본값을 `def2-universal-jkfit`으로 바꿨다.

### A.3 시간 간격과 전파자 (PBE0, RI, union 기저)

- **핵 고정, 5 fs** (그림 a): 쌍극자 오차는 Δt²에 비례한다. Δt = 0.1에서 HT 0.036, HTO 0.022, CH₃T 0.013 a.u.이고, Δt = 0.05에서는 0.010, 0.0055, 0.0045 a.u.이다.
- **수렴 기준 tol**: 1e-5와 1e-7의 정확도 차이는 무시할 수준이고, tol 1e-5에서 Fock 빌드가 25–30% 적다. 스텝당 Fock 빌드는 Δt = 0.05에서 약 2.9회, 0.1에서 약 3.0–3.4회다.
- **Mulliken 전하**: diffuse union 기저에서 의미 없는 값이 나온다(오차 O(1)–O(10)). 이후에는 쌍극자와 Löwdin/Hirshfeld 전하를 쓴다.
- **Ehrenfest 20 fs** (평형 구조에서 출발, 초기 속도 0, 그림 b): 총에너지 변동은 HT 0.45, HTO 0.41, CH₃T 0.74 mEh다. 대부분이 붕괴 직후 1 fs 안에 생긴다. CH₃T에서는 완만한 하강이 이어진다. HTO를 Δt = 0.025로 10 fs 돌린 경우의 변동은 0.033 mEh였다(20 fs 실행이 아니라 길이가 다르다. 다만 변동 대부분이 첫 1 fs에 생기므로 감소 자체는 유의미하다).
- **핵 궤적의 Δt 수렴** (HTO 10 fs, Δt = 0.025 기준, 그림 c): 남은 O–H 결합 길이의 최대 차이는 Δt = 0.05에서 0.009 bohr, 0.1에서 0.08–0.13 bohr, 0.2에서 0.13 bohr다. 오차는 힘 갱신 간격(n_e)이 아니라 전자 Δt가 좌우한다. **생산 계산에는 Δt_e = 0.05 a.u.가 필요하다.** 핵 스텝은 0.5 a.u.(n_e = 10)로 충분하다.
- **CFM4 (4차 무교환자 Magnus)**: 짧은 시간에서는 4차로 수렴하는 것을 확인했다(HF 쌍극자 오차, Δt = 0.2에서 2.4e-4 대 Magnus-2 Δt = 0.05에서 8.0e-4). 그러나 Fock 행렬 보간이 시간 대칭이 아니어서 에너지가 계속 한쪽으로 빠진다(40 a.u.에 −3.9e-2 Eh). 실험 옵션으로만 남긴다. 시간 대칭 4차 전파자(가우스 노드에서 자기일관적으로 푸는 CFM4 또는 Gauss–Legendre 방법)는 Phase 1과 병행할 개선 후보다.

### A.4 비용 추정 (기록)

측정값(Δt_e = 0.05, 전자 스텝당 Fock 약 3.3회, 핵 스텝 0.5 a.u.마다 기울기 1회)을 반영한 원래 설계의 비용은 Phase 1 11일, Phase 2 363/150일(전체/축소), Phase 3a 6일, 3b(MASH) 208일, Phase 4 178/109일이다(로컬 샌드박스 기준, Phase 0 이전 추정의 2.4–2.8배). 이 설계는 확보한 자원을 크게 넘으므로 §6의 핵심 설계로 대체했다. 작업별 값은 `benchmarks/results/phase_cost_estimates_detail.csv`.

### A.5 단일 궤적에서 본 정성적 경향 (물리적 결론 아님)

평형 구조에서 정지 상태로 출발해 반동이 없는 단일 Ehrenfest 궤적의 결과다.
- **HT**: He–H 거리가 1.40 → 14.8 bohr로 해리한다. FCI에서는 약 60 %가 결합 채널에 남는다. 평균장이 채널을 분기시키지 못하는 Ehrenfest의 한계가 바로 드러난 것으로 보이며, Phase 1에서 정량화한다.
- **HTO**: He–O 1.81 → 4.96 bohr로 He가 이탈하고, O–H는 1.81 → 2.49 bohr로 크게 신장한다(OH⁺ 여기와 부합).
- **CH₃T**: He–C 2.05 → 6.9 bohr로 He가 즉시 이탈한다. Ikuta 등(1977)이 CH₃He⁺ 바닥상태가 반발성이라고 본 결과와 부합한다.
