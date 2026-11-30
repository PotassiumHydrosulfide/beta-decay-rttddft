# 연구 계획서: 실시간 TDDFT(RT-TDDFT)를 이용한 다전자 분자 내 삼중수소 β⁻ 붕괴 직후 전자–핵 동역학

작성일: 2026-11-30 (개정 3: §10 Phase 0 결과와 비용 추정 수정 · 개정 1: Phase 4 전이금속계 추가, §6 측정 기반 계산 시간 추정 · 개정 2: 새 프로젝트 폴더 `~/projects/beta-decay-rttddft`로 분리) · 선행 프로젝트: `~/projects/beta-decay` (읽기 전용 참조) (HT, H₂T⁺; 2전자 singlet FCI + sudden projection + split-operator 파속 전파)

---

## 0. 요약

선행 연구는 2전자계(HT, H₂T⁺)에서 **(i) 고정 기하에서의 sudden projection → (ii) 각 daughter 채널 위의 독립 핵 파속 전파**라는 2단계 구조를 사용했다. 이 구조는 전자 고유상태를 전부 구할 수 있는 2전자계에서만 실용적이다. 본 프로젝트에서는 이를 다음 방식으로 대체한다.

- **전자**: parent 바닥상태 Kohn–Sham(KS) 행렬식을 t = 0에서 그대로 두고, 해밀토니안만 daughter(Z_T: 1 → 2)로 바꾼 뒤 RT-TDDFT로 전파한다. 이것은 sudden approximation을 실시간으로 구현한 것이다.
- **핵**: 고전 Ehrenfest 동역학을 쓰고, parent 진동 바닥상태의 Wigner 분포에서 초기조건 앙상블을 샘플링한다. 반동(recoil)은 He 핵에 운동량 kick으로 넣는다.
- **검증**: 2전자계는 선행 FCI 결과를 기준값으로 삼는다. 근사를 하나씩 추가하는 계층(정확 파속 → FCI-Ehrenfest → TDHF-Ehrenfest → TDDFT-Ehrenfest)을 비교하여 *Ehrenfest 평균장 오차*와 *XC 함수 오차*를 분리한다.
- **다전자 대상**: HTO, CH₃T, C₂H₅T, (선택) 삼중수소화 방향족과 thymine이다. 해리 분지비와 조각 전하처럼 1970년대 질량분석 실험과 비교할 수 있는 관측량을 중심에 둔다.
- **전이금속 포함 분자 (Phase 4, 개정 추가)**: CuT, (선택) AgT·AuT, TCo(CO)₄에서 금속이 아닌 T가 붕괴하는 경우를 다룬다. 수소화물성(M–T^δ−) 대 양성자성(O/C–T^δ+) 결합 극성이 He 대 He⁺ 생성물과 차폐 동역학을 어떻게 바꾸는지가 질문이다.
- **계산 환경 (§6, 개정)**: 로컬 9800X3D에서 측정한 스텝당 비용으로 보면 Phase 0, 1, 3a는 로컬에서 각 5일 이내다. Phase 2와 4의 앙상블은 중앙 추정 40–133일이라 원격 CPU 또는 축소 설계가 필요하다. RX 9070 XT는 FP64 제약(1:32) 때문에 주 경로에서 제외한다.

---

## 1. 선행 프로젝트에서 이어받을 것

### 1.1 코드 자산 (`src/betadecay/`)

| 모듈 | 내용 | 재사용 방식 |
|---|---|---|
| `molecule.py` | parent/daughter `gto.M` 생성. daughter He 중심에 **H의 6-31G 기저를 그대로** 둠 | 같은 원칙(공통 기저)을 다전자 분자에 일반화 → `build_pair(mol, decay_atom_index)` |
| `electronic.py` | Löwdin 직교화, singlet FCI, 기하 간 overlap 기반 상태 추적 | 2전자 벤치마크용 **FCI-Ehrenfest** 드라이버의 전자 부분으로 재사용 |
| `nuclear.py` | DST-I split-operator, 유한차분 바닥상태 | 정확 양자 파속 기준값 재생성. Wigner 샘플링용 χ_p(R) 제공 |
| `*.npz` | HT·H₂T⁺ 1D/2D PES, 추적된 진폭 a_k(Q) | 벤치마크 비교 데이터 |

환경: Python ≥ 3.14, uv, PySCF ≥ 2.14 (현재 PyPI 최신 2.15.1 확인).

### 1.2 벤치마크 기준값 (선행 보고서에서 인용)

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

## 2. 관련 문헌

### 2.1 분자 내 삼중수소 β 붕괴: 정적 이론과 실험

1. T. A. Claxton, S. Schafroth, P. F. Meier, *Phys. Rev. A* **45**, 6209 (1992). HT, CH₃T의 sudden-approximation 최종상태 확률. 선행 연구의 기준 문헌. (doi:10.1103/PhysRevA.45.6209)
2. N. Doss, J. Tennyson, A. Saenz, S. Jonsell, *Phys. Rev. C* **73**, 025502 (2006). T₂/DT/HT 최종상태 분포, 반동 포함. (doi:10.1103/PhysRevC.73.025502)
3. L. I. Bodine, D. S. Parno, R. G. H. Robertson, "Assessment of molecular effects on neutrino mass measurements from tritium β decay", *Phys. Rev. C* (2015), arXiv:1502.03497. 분자 효과, 반동, 해리 이온 에너지를 리뷰함.
4. S. Ikuta, K. Okuno, K. Yoshihara, T. Shiokawa, "Fragmentation by β-decay in tritium-labelled compounds. I. HT", *J. Nucl. Sci. Technol.* **14** (1977). HHe⁺의 약 60 % 이상이 해리하지 않는다는 결과.
5. 같은 저자 그룹, "… (II): Dissociation of daughter species in tritiated alkanes", *J. Nucl. Sci. Technol.* **14**(9) (1977), doi:10.1080/18811248.1977.9730816. **CH₃He⁺, C₂H₅He⁺의 바닥상태는 반발성이라 즉시 CH₃⁺/C₂H₅⁺ + He로 해리**하고, 바닥상태 전이확률은 66.5 %, 64.8 %(STO-3G). → 다전자 RT-TDDFT의 1차 검증 표적.
6. Okuno, Yoshihara, Shiokawa, "… Pt. 4. Isomer effect in tritiated propanes and toluenes" (1978). 이성질체별 조각 이온 분포 **실험값**과 MINDO/2 해석. → 분지비 비교 대상.
7. Ikuta 외, "Tritium decay and its effects on simple molecule" (INIS). HTO 붕괴 후 OH⁺ 조각이 고여기 상태(약 3.6 eV 방출)라는 결과. → HTO 표적의 동기.
8. (회수 필요) Snell, Pleasonton 등 1950년대 HT·CH₃T·C₂H₅T 붕괴 조각 질량분석 실험(Wexler 등). 분지비의 실험 기준값이며, 이번 조사에서 원문 수치는 아직 확인하지 못했다.

### 2.2 핵 변환(transmutation) 후 동역학: 시뮬레이션 선례

9. J. Kohanoff, A. A. Correa, G. Gribakin, C. Johnston, A. Saúl, "Radioactive decay of ⁹⁰Sr in cement: a non-equilibrium first-principles investigation", *Eur. Phys. J. D* **75**, 248 (2021), doi:10.1140/epjd/s10053-021-00202-8. **Z → Z+1 갑작스러운 변화를 rt-TDDFT + Ehrenfest로 직접 시뮬레이션한, 방법론적으로 가장 가까운 선례**이다. 붕괴 위치의 원자가 전하가 1 fs 이내에 진동 후 안정화된다.
10. M. Sassi, D. J. Carter, B. P. Uberuaga, C. R. Stanek, N. A. Marks, "Carbon-14 decay as a source of non-canonical bases in DNA", *BBA – General Subjects* (2014). VASP 기반 BO-AIMD로 ¹⁴C → ¹⁴N 반동과 결합 파괴를 계산. 같은 그룹의 *J. Phys. Chem. B* **118**, 10430 (2014)에는 수소결합 교란 결과가 있다. → 이 연구들은 **전자 비평형을 무시한 BO 근사**이므로, 본 프로젝트가 RT-TDDFT로 차별화되는 지점이다.
11. 삼중수소 치환 DNA/고분자의 ReaxFF MD(Jpn. J. Appl. Phys. 2019, arXiv:2407.05970). He를 제거하는 "scar model"만 쓰고 전자 과정은 없다. → 다중 스케일 연결 대상.
12. 그래핀 결합 삼중수소(PTOLEMY): arXiv:2203.11228 등. ³He⁺ 최종상태와 기판 전자 shake-up(X-ray edge, arXiv:2202.07406). → 확장 표적(주기계 RT-TDDFT).

### 2.3 방법론: RT-TDDFT/Ehrenfest와 그 한계

13. CP2K RT-TDDFT/Ehrenfest(움직이는 원자중심 기저의 Pulay 항, B 행렬): arXiv:2508.15559, arXiv:2607.22916.
14. PySCF 주기계 RT-TDDFT 구현(RT-TDHF/TDDFT, restricted/unrestricted/generalized, Ehrenfest, **복소 흡수 퍼텐셜(CAP)로 이온화 처리**). *Int. J. Quantum Chem.* 계열 2023(eScholarship qt3r84x9zv).
15. Octopus 최신 개발 보고: arXiv:2611.12018. 실공간, all-electron(δ 또는 Gaussian 핵 전하), **multi-trajectory Ehrenfest(MTEF)**.
16. R. Zhou, J. O. Richardson, "Surface hopping dynamics on adiabatic states propagated with real-time TDDFT", arXiv:2610.41686 (2026-10). Ehrenfest의 평균장이 **파속 분기(branching)를 기술하지 못한다**는 점을 지적하고, RT-TDDFT와 MASH를 결합. 구현은 TDMASH_pack, RADIANT(GitHub).
17. Real-time NEO-TDDFT(Hammes-Schiffer 그룹): arXiv:2605.27344(constrained traveling proton basis), arXiv:2407.18842. **경핵(H/T/He)을 양자적으로** 다루는 RT 방법이다.
18. 단열 XC 근사의 한계: shake-up은 단열 XC로 기술되지 않음(*Commun. Chem.* 2021, ionised adenine), 비단열 TDDFT 리뷰 arXiv:2302.11366. sudden-quench 초기조건의 이론적 정당성(Runge–Gross 정리가 비정상 초기상태를 허용함)은 Gross & Maitra, *Introduction to TDDFT*, Ch. 4.
19. Sudden ↔ adiabatic 전이: arXiv:nucl-th/9805040. 3H β 전자(평균 5.7 keV)에서는 sudden 근사가 타당하다는 근거.

### 2.4 금속–삼중수소 계와 ³He (Phase 4 관련)

20. "Consequences of helium production from the radioactive decay of tritium on the properties of palladium tritide", *Phys. Rev. B* **66**, 014105 (2002). ³He 반동 에너지가 약 1.03 eV로 원자 변위를 만들기에는 작고, ³He가 생성된 팔면체 자리에 준안정 상태로 남는다는 정적 전자구조 계산 결과.
21. 같은 계열의 MRS 1998 학회 논문(PdT)과 TiT₂ 평면파 계산(2005, ETDE 20796487). ³He가 인접 M–T 결합을 강화하고 Ti–T σ 결합을 고갈시킨다는 결과.
22. R. Lässer, *Tritium and Helium-3 in Metals* (Springer, 1989), doi:10.1007/978-3-642-73510-3. 금속 삼중수소화물과 ³He 거동 총설.
23. 금속 삼중수소화물의 ³He 대량 방출 거동 모형: arXiv:2604.26697 (2026).

이번 조사 범위에서는 **분자 전이금속 수소화물에서 T 붕괴 직후의 실시간 전자–핵 동역학을 다룬 연구를 찾지 못했다**(정적 고체 계산만 확인됨). 따라서 Phase 4는 새로운 기여가 될 수 있다. 단, 이는 제한된 웹 검색에 근거한 판단이므로 Phase 4 착수 전에 체계적 문헌 검색으로 확인한다.

---

## 3. 소프트웨어 후보와 선택

| 패키지 | 역할 | 장점 | 주의점 | 상태(확인 결과) |
|---|---|---|---|---|
| **PySCF 2.15.1** | 주 엔진: 적분, SCF, LR-TDDFT, 해시안 | 선행 코드와 동일. Z와 기저를 자유롭게 분리 가능(선행처럼 He 중심에 H 기저를 부착하거나 원자별 basis dict로 union 기저 지정) | 분자용 RT/Ehrenfest 공식 모듈이 없음 → 자체 드라이버 또는 TiDES 사용 | PyPI 확인 ✓ |
| **TiDES** (Kretchmer group) | PySCF 기반 RT-SCF·**RT_Ehrenfest** 클래스 | Python. RHF/UHF/RKS/UKS 전파, 관측량 훅 | 반드시 **GitHub**(`jskretchmer/TIDES`)에서 설치. PyPI의 `tides`는 무관한 조석 API 패키지 | GitHub 접근 ✓ |
| `pyscf/rt` | 최소 RT-TDDFT 확장 | 참고 구현 | v0.1(2021), 고정핵 | GitHub 접근 ✓ |
| **Octopus** | 교차검증, shake-off, MTEF | 실공간 격자(연속체 표현), 흡수 경계, 핵 전하를 임의로 지정한 all-electron 종 | 컴파일 또는 conda-forge 필요. 경계 근처 He 핵의 격자 수렴 | 설치 경로 미확인(anaconda API 차단) |
| CP2K / NWChem | 대체 Gaussian RT-Ehrenfest | 대형 계, 주기계 | 입력 기반이라 Z 변경 처리에 우회가 필요 | 미확인 |
| RADIANT / TDMASH_pack | Ehrenfest를 넘는 분기 동역학 | RT-TDDFT 기반 surface hopping | 2상태 MASH. β 붕괴처럼 다상태가 채워지는 경우에는 확장이 필요 | GitHub 접근 ✓ |
| GPU4PySCF (HIP/ROCm) | RX 9070 XT 가속 시험 | J/K·기울기 GPU 오프로드 | 소스 빌드. HIP에서 XC는 CPU 실행. gfx1201 검증 사례 미확인. FP64 1:32 | ROCm 공식 지원 ✓, 성능 미측정(§6.4) |
| RT-NEO (Q-Chem, FHI-aims, PySCF-NEO 포크) | T/He 핵 양자화 | 선행 연구의 양자 핵 효과와 직접 연결 | 접근 경로와 라이선스 확인 필요 | 미확인 |

**결정**: (a) 주 엔진은 PySCF 위의 **자체 RT-Ehrenfest 드라이버**이고, TiDES 구현을 참조 및 회귀 테스트 기준으로 삼는다. (b) 교차검증과 이온화는 Octopus(가능하면)나 PySCF+CAP로 한다. (c) 분기 효과는 FCI-Ehrenfest 대비 정확 파속 비교로 정량화하고, 필요 시 MTEF/MASH를 선택적으로 쓴다.

자체 드라이버를 택한 이유는 다음과 같다. β 붕괴 시뮬레이션의 핵심인 (1) parent/daughter 공통 기저, (2) t = 0에서 전자 상태는 유지하고 Z만 바꾸는 처리, (3) 시간 의존 KS 행렬식을 daughter 상태에 투영하는 분석은 범용 코드의 입력 수준에서 다루기 어렵다. 반면 PySCF로는 이 세 가지를 모두 직접 통제할 수 있다.

---

## 4. 이론 틀

### 4.1 Sudden 초기조건

t = 0⁻에서 parent KS 바닥상태 밀도행렬 P_p(Q₀)를 구한다(기저 {χ_μ}는 붕괴 중심에 H와 He 기저를 합친 **union 기저**를 parent와 daughter에 공통으로 둔다). t = 0⁺에서 Ĥ_KS^(d)[P](t)로 교체한다. 전자 수는 유지되고 분자 전하는 +1 증가한다(HTO → [HeOH]⁺).

- 평균 여기 에너지 ΔE_sud = E^(d)[P_p] − E^(d)_0. 전파 중 보존되는 양이므로 수치 검증 지표로 쓴다.
- 바닥상태 생존 확률 근사: P₀ ≈ |det(C_d0† S C_p,occ)|². KS 행렬식 간 overlap이며 HT에서 FCI 57.6 %와 비교한다.

### 4.2 Ehrenfest 운동방정식 (움직이는 원자중심 기저)

i Ċ = S⁻¹(F − iB) C, B_μν = ⟨χ_μ|d/dt χ_ν⟩
M_A R̈_A = −∂E/∂R_A (Hellmann–Feynman + Pulay + B 관련 항)

- 전파자: Magnus 2차/4차 + 예측–수정, 또는 MMUT. Δt_e ≈ 0.02–0.1 a.u.이며 He 근방 고에너지 성분 때문에 수렴 테스트가 필요하다. 핵은 velocity-Verlet(Δt_N = n·Δt_e).
- 핵 질량: (m_H, m_T, m_³He) = (1836.152673, 5496.921536, 5495.885280) mₑ (선행과 동일). t < 0에서는 m_T, t > 0에서는 m_³He.

### 4.3 초기 핵 앙상블과 반동

- parent 해시안 → 조화 Wigner 분포(필요 시 HT는 선행 χ_p(R)의 정확 Wigner 함수)에서 N_traj ≈ 50–200개를 샘플링한다.
- 반동: 선행 연구처럼 He에 P = ±37.31 a.u.(종단점 부근)를 결정론적으로 주는 비교와, β 스펙트럼(Fermi 함수)과 β–ν̄ 각상관에서 사건별로 샘플링한 **현실적 분포**를 둘 다 사용한다. 질량중심 운동은 제거한다.

### 4.4 관측량

1. 내부 좌표 분포 ρ(R, t)(궤적 히스토그램)와 ⟨R⟩(t). 선행 1D/2D 결과와 직접 비교한다.
2. 붕괴 중심 주변 전하(Mulliken/Hirshfeld/Bader)와 조각 전하, 즉 He vs He⁺ 분지.
3. 해리 분지비(t ≈ 20–100 fs): 예) CH₃He⁺ → CH₃⁺ + He vs CH₃ + He⁺.
4. 투영 분석: 시간 의존 행렬식을 daughter ΔSCF/LR-TDDFT 상태에 투영한 근사 채널 분포. 단열 XC의 한계 때문에 정성 지표로만 쓴다.
5. 에너지 분배: 전자 여기, 핵 운동, 반동.
6. (CAP/실공간) shake-off 이온화 확률.

---

## 5. 작업 계획

### Phase 0: 환경과 인프라 (1–2주)

- 0.1 `betadecay` 패키지에 `rt/` 서브모듈 생성: `pair.py`(공통 기저 parent/daughter 생성, 임의 분자, 붕괴 원자 지정), `propagate.py`(Magnus/MMUT, 고정핵 RT), `ehrenfest.py`(B 행렬, 힘), `analysis.py`.
- 0.2 TiDES를 GitHub에서 설치하고 H₂ Ehrenfest 예제를 재현한다. 자체 드라이버와 궤적을 1e-6 수준에서 일치시킨다.
- 0.3 수치 검증: 무섭동 바닥상태의 정상성, 에너지 보존(drift < 1e-5 Eh/fs), Δt 수렴, 시간가역성.
- 0.4 (병행) Octopus 설치 가능성 확인(conda-forge 또는 소스 빌드). 불가하면 PySCF+CAP로 대체한다.

### Phase 1: 2전자 벤치마크, 근사 계층 분리 (2–3주)

대상: HT(1D), H₂T⁺(선행 1D/2D와 동일 구속 → 이후 구속 해제 3D).

| 단계 | 전자 | 핵 | 분리되는 오차 |
|---|---|---|---|
| A (기준) | FCI 채널 | 정확 파속(선행) | — |
| B | FCI 시간전파 | Ehrenfest 앙상블 | 평균장(Ehrenfest) 오차 |
| C | RT-TDHF | Ehrenfest | 단일 행렬식 오차 |
| D | RT-TDDFT(LDA, PBE, B3LYP, CAM-B3LYP, ωB97X) | Ehrenfest | XC·단열 근사 오차 |

- 1.1 B는 선행 `singlet_hamiltonian`과 상태 추적 코드를 재사용해 FCI-Ehrenfest(10×10, 21×21 CI)를 구현한다. B 대 A 비교로 **이중 피크(R ≈ 1.59, 2.71 bohr) 분기가 Ehrenfest에서 어떻게 평균화되는지** 정량화한다.
- 1.2 기저 수렴: 6-31G(H-only) → cc-pVTZ, aug-cc-pVTZ(union 기저). P₀, ΔE_sud, 초기 힘이 수렴하는지 확인한다.
- 1.3 반동 3경우를 선행 표 2와 비교한다.
- 산출물: 그림(⟨R⟩(t), ρ(R, t) 비교), 오차 표, "TDDFT-Ehrenfest가 신뢰 가능한 관측량"의 목록.

### Phase 2: 다전자 분자 (3–5주)

| 분자 | daughter | 질문 | 비교 대상 |
|---|---|---|---|
| **HTO** | [HeOH]⁺ (10 e⁻) | He 이탈 시간척도, OH⁺ 전자 여기(스핀 문제: OH⁺ 바닥상태는 삼중항) | Ikuta 외 (≈ 3.6 eV) |
| **CH₃T** | CH₃He⁺ | 반발성 PES 위 즉시 해리, CH₃⁺ 대 CH₃ + He⁺ 분지 | Ikuta (II): P₀ = 66.5 %, Claxton 1992, 질량분석 실험 |
| **C₂H₅T** | C₂H₅He⁺ | 해리 후 C₂H₅⁺ 재배열과 2차 해리 | Ikuta (II): 64.8 % |
| (선택) C₆H₅T / 톨루엔 이성질체 | — | 위치(이성질체) 효과 | Okuno 1978 실험 |
| (선택) 삼중수소화 thymine | — | 생물학적 손상 전구 과정, ¹⁴C 연구와 대비 | Sassi 2014 |

- 2.1 각 분자의 parent 최적화와 해시안, Wigner 앙상블 생성.
- 2.2 고정핵 RT-TDDFT(전자만): 0–5 fs의 전하 재분배와 ΔE_sud.
- 2.3 Ehrenfest 앙상블(무반동 → 반동 분포), 0–50 fs(해리까지).
- 2.4 **스핀**: RKS와 UKS(broken symmetry)를 비교한다. 해리 극한에서 조각 스핀 상태와 전하가 정수에 가까운지 확인한다(비국소화 오차 → 범위분리 혼성 사용).
- 2.5 BO-AIMD(daughter 바닥 PES 위)와 비교하여 "전자 비평형이 핵 결과를 바꾸는 정도"를 정량화한다. 선행 ¹⁴C 연구가 놓친 부분이다.

### Phase 3: 이온화와 Ehrenfest 너머 (선택, 2–4주)

- 3.1 Shake-off: PySCF+CAP 또는 Octopus 흡수경계에서 이온화 확률과 그 뒤의 Coulomb 폭발 경로.
- 3.2 분기 보정: Octopus MTEF 또는 RT-TDDFT/MASH(RADIANT)를 2상태 부분계(예: CH₃He⁺ 바닥/첫 여기)에 적용.
- 3.3 양자 핵: RT-NEO로 He/T 핵을 양자화하고 선행 파속 결과와 비교(접근 가능 시).

### Phase 4: 전이금속 포함 분자에서 비금속 원자(T)의 붕괴 (3–6주, 신규)

**질문.** 붕괴하는 T가 전이금속(M)에 결합해 있을 때 결과가 어떻게 달라지는가. 핵심 대비는 결합 극성이다. Phase 2의 O–T, C–T 결합에서는 T가 양성자성(H^δ+)이다. 반면 Cu–T 같은 금속 수소화물에서는 T가 수소화물성(H^δ−)으로 전자 밀도를 더 많이 가진다. 따라서 붕괴 직후 He 핵(Z = 2) 주위에 남는 전자 수가 많아진다. 그 결과 "중성 He + M⁺" 생성물이 우세해지고, He⁺ 생성과 Coulomb 반발 경로는 억제될 것으로 예상한다. 금속의 d 전자가 sudden quench로 생긴 전하 결손을 얼마나 빠르게 차폐하는지(as–fs 시간척도)가 두 번째 질문이다.

| 분자 | daughter | 질문 | 기준/비교 |
|---|---|---|---|
| **CuT** (X¹Σ⁺) | [CuHe]⁺ | 수소화물성 T → He(중성) + Cu⁺ 대 He⁺ + Cu 분지. Cu 3d 차폐 시간척도 | 정적 기준: CASCI/MRCI sudden projection + 1D 파속(선행 파이프라인 재사용) |
| AgT, AuT (선택) | [AgHe]⁺, [AuHe]⁺ | 11족 경향. Au에서 상대론 효과로 M–H 공유성이 커질 때 생성물 분지 변화 | ECP(def2) 대 X2C 비교 |
| **TCo(CO)₄** | [HeCo(CO)₄]⁺ | 산성 수소화물 착물(포화 18전자). 리간드 장(CO π-역결합)이 전하 결손을 분산하는 경로 | CuT(수소화물성)와의 대비 |
| (확장) PdT/TiT₂ 클러스터·주기계 | — | 금속 삼중수소화물의 ³He 생성 초기 전자 과정 | 정적 DFT 문헌(§2.4). 로컬 예산 밖 |

- 4.1 **정적 기준값 (CuT)**: 선행 2단계 방식을 확장한다. 공통 기저 + CASSCF(parent) 활성공간에서 daughter CASCI 상태로 투영하고, 1D 퍼텐셜 곡선 위에서 split-operator 파속을 전파한다. CuT는 이원자이므로 선행 `nuclear.py`를 그대로 쓸 수 있다. 결과는 Phase 1과 같은 방식의 근사 계층 비교 기준이 된다.
- 4.2 **함수 의존성**: d 전자 정적 상관 때문에 PBE0, TPSSh(meta-hybrid), CAM-B3LYP를 비교한다. RKS와 UKS(broken symmetry) 모두 수행한다. 해리 극한 Cu⁺(¹S) + He(¹S)는 닫힌 껍질이지만 Cu(²S) + He⁺(²S)는 열린 껍질이므로 UKS가 필요하다.
- 4.3 **상대론**: Cu는 X2C(스칼라)와 비상대론의 차이를 점검한다. Ag와 Au는 def2-ECP를 쓴다. 붕괴 원자는 T이므로 금속에 ECP를 써도 sudden 투영의 일관성(공통 기저)은 유지된다.
- 4.4 **관측량**: He 주위 전하(He 대 He⁺), M의 d 점유 변화(Löwdin/IAO), [MHe]⁺ 해리 시간과 운동에너지 분포, 반동 방향 의존성.
- 4.5 **기저**: Cu는 def2-TZVP로 스크리닝한 뒤 def2-QZVPP로 생산 계산(all-electron)을 한다. 붕괴 중심에는 Phase 1–2와 동일하게 union(H+He) 기저를 쓴다.

### Phase 5: 정리 (1–2주)

- 재현 가능한 스크립트, 데이터(npz/parquet), 그림, 보고서 또는 논문 초안.

---

## 6. 계산 환경과 Phase별 로컬 소요 시간 추정

### 6.1 측정 방법

로컬 머신(AMD Ryzen 7 9800X3D, AVX-512, 62 GiB)에서 PySCF 2.15.1로 실제 대상계의 스텝당 비용을 측정했다(2026-11-30). 측정 스크립트는 [`benchmarks/bench_rt_cost.py`](../benchmarks/bench_rt_cost.py), 측정 원자료는 [`benchmarks/results/bench_results.csv`](../benchmarks/results/bench_results.csv), 작업별 추정 내역은 [`benchmarks/results/phase_cost_estimates_detail.csv`](../benchmarks/results/phase_cost_estimates_detail.csv)이다.

- **daughter 분자**(붕괴 중심 = He, union H+He 기저)에 parent SCF 밀도(복소 에르미트 행렬로 확장)를 넣고 측정:
  - t_fock: Fock 빌드 1회 = J+XC[Re P] + K[Re P] + K[Im P] (PBE0, RI-JK density fitting).
  - t_grad: 비정상 밀도에서의 핵 기울기 1회 (Ehrenfest 힘의 대리값).
  - t_geom: 핵이 움직일 때마다 필요한 격자·DF 3-index 텐서·1전자 적분 재구성.
  - t_scf: 궤적 초기 기하마다 1회 필요한 parent SCF.
- 비용 모형: 궤적 1개 = t_scf + N_step × [2·t_fock + (t_grad + t_geom)/n_f]. 2·t_fock은 Magnus-2 예측–수정 스텝, n_f는 힘을 갱신하는 전자 스텝 간격이다.
- 앙상블 처리량: 궤적 4개를 2스레드씩 동시에 돌리면 1궤적 × 8스레드보다 **1.5–1.7배** 빨랐다(측정). 추정에는 1.5배를 적용했다.
- **주의**: 측정 샌드박스는 논리 CPU 8개만 보였다. 실제 9800X3D는 8코어/16스레드이므로 아래 수치는 다소 보수적이다(SMT 이득은 측정하지 않았다). 또 BLAS 스레드를 고정하지 않고 여러 프로세스를 돌리면 과구독으로 수백 배 느려지는 것이 확인되었다. 실행 시 `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`를 반드시 설정해야 한다.

### 6.2 측정된 스텝당 비용 (8스레드, PBE0, RI)

| 계 | 기저 | n_AO | t_fock (s) | t_grad (s) | t_geom (s) | 궤적 1개 50 fs* (h) |
|---|---|---:|---:|---:|---:|---:|
| HT | aug-cc-pVTZ | 69 | 0.0095 | 0.057 | 0.012 | 0.19 |
| H₂T⁺ | aug-cc-pVTZ | 92 | 0.017 | 0.050 | — | 0.27 |
| HTO | aug-cc-pVTZ | 115 | 0.032 | 0.089 | 0.023 | 0.50 |
| CH₃T | aug-cc-pVTZ | 161 | 0.089 | 0.242 | 0.043 | 1.35 |
| C₂H₅T | cc-pVTZ | 158 | 0.145 | 0.396 | 0.062 | 2.19 |
| toluene-T | 6-31G** | 143 | 0.230 | 0.769 | 0.135 | 3.68 |
| toluene-T | cc-pVTZ | 336 | 0.937 | 2.456 | 0.269 | 13.9 |
| thymine-T | 6-31G** | 161 | 0.304 | 0.973 | 0.156 | 4.79 |
| thymine-T | cc-pVTZ | 368 | 1.216 | 2.930 | 0.341 | 17.7 |
| CuT | def2-TZVP | 57 | 0.017 | 0.085 | — | 0.31 |
| CuT | def2-QZVPP | 160 | 0.092 | 0.274 | 0.037 | 1.41 |
| TCo(CO)₄ | def2-SVP | 153 | 0.230 | 0.945 | — | 3.89 |
| TCo(CO)₄ | def2-TZVP | 305 | 0.816 | 2.309 | 0.275 | 12.3 |

\* 중앙 시나리오(Δt_e = 0.1 a.u., n_f = 5), 단일 궤적 8스레드 기준. "—"는 미측정(인접 값으로 보간). 함수별 상대 비용(측정 또는 가정): CAM-B3LYP ≈ 1.35×(측정, HTO), 순수 GGA ≈ 0.9×, TDHF(2전자) ≈ 0.5×(측정), TPSSh 1.3×, UKS 1.8×, X2C 1.1×, FCI-Ehrenfest 2×는 가정.

### 6.3 Phase별 로컬 소요 시간 (CPU 전용)

> **Phase 0 이후 수정 (§10.4)**: 생산 계산에는 Δt_e = 0.05 a.u.가 필요하고 Fock 빌드는 스텝당 약 3.3회라서, 아래 수치는 약 2.4–2.8배로 늘어난다(Phase 1 약 11일, Phase 2 363/150일, Phase 4 178/109일).

시간 스텝 시나리오는 세 가지다. **낙관**은 Δt_e = 0.2 a.u. + 힘 10스텝마다, **중앙**은 0.1 a.u. + 5스텝마다, **보수**는 0.05 a.u. + 매 스텝이다. 실제 값은 Phase 0의 수렴 테스트로 결정한다.

| Phase | 작업량 (가정한 설계) | 낙관 | **중앙** | 보수 |
|---|---|---:|---:|---:|
| 0 인프라·검증 | Δt/전파자 스캔(HT, HTO, CH₃T), 20 fs 에너지 보존 | 2 h | **4 h** | 15 h |
| 1 2전자 벤치마크 | HT·H₂T⁺, 10 fs, 6개 방법 × 100궤적(무반동) + 4개 방법 × ±반동 × 100 + 기저 수렴 | 1.8 일 | **4.4 일** | 21 일 |
| 2 다전자 (전체 설계) | HTO·CH₃T(aug, PBE0/CAM/UKS × 100), C₂H₅T, toluene 4 이성질체 × 2함수 × 50, thymine × 2함수 × 100, cc-pVTZ 점검, BO-AIMD 대조; 50 fs | 59 일 | **133 일** | 542 일 |
| 2 다전자 (축소 설계) | 대형계(toluene, thymine): PBE0 50궤적 × 30 fs, CAM 20궤적, cc-pVTZ 5궤적 | 25 일 | **55 일** | 220 일 |
| 3a CAP shake-off | HTO·CH₃T, 확장 diffuse 기저, 고정핵 + 50궤적 × 20 fs | 0.9 일 | **2.2 일** | 8.6 일 |
| 3b RT-TDDFT/MASH | CH₃T 2상태, 200궤적 × 50 fs (상태 2배 × Δt 5배 축소 가정) | 33 일 | **75 일** | 295 일 |
| 4 전이금속 (전체 설계) | CuT(QZVPP) 5설정 × 100, TZVP 점검, AgT·AuT 각 100, TCo(CO)₄(SVP) 2함수 × 100 + TZVP 20; 50 fs | 28 일 | **66 일** | 280 일 |
| 4 전이금속 (축소 설계) | CuT/AgT/AuT는 그대로, TCo(CO)₄만 PBE0 50궤적 × 30 fs, TPSSh 20, TZVP 5 | 18 일 | **40 일** | 166 일 |
| 5 정리 | — | 0 | 0 | 0 |

- Phase 2 중앙값 133일의 내역은 toluene 56일, thymine 41일, CH₃T 16일, C₂H₅T 14일, HTO 6일이다. **비용은 대형 방향족계에 집중**된다.
- Phase 4 중앙값 66일의 내역은 CuT·AgT·AuT 34일(8개 앙상블), TCo(CO)₄ 32일이다. CuT 생산 계산을 def2-TZVP로 하면 궤적당 0.31 h로 약 4.5배 줄어든다.
- Phase 3b는 MASH의 에너지 스케일링(α)에 따른 Δt 축소폭을 5배로 **가정**한 값이라 불확실성이 가장 크다.
- RT-NEO와 Octopus 실공간 계산은 설치 경로가 확인되지 않아 추정하지 않았다.

### 6.4 GPU (Radeon RX 9070 XT) 활용 평가

- **FP64 성능**: RDNA4 소비자 GPU는 FP64가 FP32의 1/32이다. 사양상 FP32 48.7 TFLOPS 대비 FP64 약 1.5 TFLOPS(일부 자료는 0.76 TFLOPS)이다. 9800X3D의 이론 FP64 피크는 8코어 × 2 FMA × 512-bit × 약 5 GHz ≈ 1.3 TFLOPS(본인 계산)이므로 **GPU 피크가 CPU와 비슷한 수준**이다. 양자화학 적분과 위상 정밀도가 필요한 실시간 전파는 FP64가 필수다.
- **소프트웨어**: ROCm은 RX 9070 XT(gfx1201)를 Ubuntu 24.04/22.04, RHEL에서 공식 지원한다. GPU4PySCF에는 HIP/ROCm 지원이 최근 병합되었지만(PR #1042) 다음 제약이 있다:
  - 소스 빌드가 필요하고 ROCm용 휠이 없다.
  - HIP 경로에서는 XC 적분을 매 SCF 주기마다 CPU에서 평가한다.
  - 테스트된 GPU는 gfx1151, gfx1100, MI300X이며, gfx1201 검증 사례는 이번 조사에서 확인하지 못했다.
- **결론**: 이 프로젝트의 계(n_AO ≲ 400)에서는 GPU 이득이 작거나 없을 가능성이 높다. 원인은 커널 실행 오버헤드, FP64 제한, XC의 CPU 실행이다. GPU는 주 경로에서 제외하고, Phase 0에서 **1일 이내의 선택적 시험**만 한다. 시험 내용은 GPU4PySCF HIP를 빌드해 CH₃T/aug와 toluene/cc-pVTZ의 J/K 시간을 측정하는 것이다. 2배 이상 빠를 때만 대형계(toluene, thymine, TCo(CO)₄의 cc-pVTZ/TZVP 점검)에 투입한다. 샌드박스에서는 GPU가 보이지 않아(`/dev/kfd` 없음) 직접 측정은 사용자 호스트에서 해야 한다.

### 6.5 권장 배치

| Phase | 권장 위치 | 근거 |
|---|---|---|
| 0, 1, 3a | **로컬 CPU** | 중앙 추정 각 ≤ 5일 |
| 4.1(정적 CASCI + 1D 파속) | 로컬 | 이원자, 분 단위 |
| 2, 4 (앙상블) | **원격 CPU 클러스터** 또는 축소 설계 + 로컬 장기 실행 | 중앙 추정 40–133일. 궤적 간 독립이므로 수백 코어에서 수일로 단축 가능 |
| 3b MASH | 원격(선택) | 불확실성이 크고 비용이 큼 |

추가 절감 수단:
1. 대형계 궤적을 30 fs로 줄인다. 해리는 대부분 그 안에 시작된다.
2. 함수는 PBE0를 주로 쓰고 CAM-B3LYP는 부분표본으로만 돌린다.
3. 반동 사건을 중요도 샘플링한다.
4. Phase 0에서 Δt_e = 0.2 a.u.가 허용되는지 확인한다. 허용되면 비용이 약 2.3배 줄어든다.

---

## 7. 주요 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| 단열 XC는 shake-up과 이중 여기를 기술하지 못함 | 채널 분포·여기 에너지 왜곡 | FCI(2전자) 대비 정량화. TDHF 병행. 결론은 핵 관측량 위주로 |
| Ehrenfest 평균장이 분기를 놓침 | 이중 피크 → 단일 피크, 해리 분지비 왜곡 | Phase 1 B–A 비교로 오차 크기 확인. 필요 시 MTEF/MASH |
| 기저 연속체 부재 | shake-off 누락, 인공 반사 | CAP, 실공간 교차검증, 이온화 확률 상한 보고 |
| 움직이는 기저의 Pulay/B 항 구현 오류 | 에너지 비보존 | TiDES·유한차분 힘 테스트, 에너지 drift 감시 |
| 해리 극한에서 분수 전하(비국소화 오차) | He 대 He⁺ 분지 오판 | 범위분리 혼성, UKS, 전하 분석 방법 간 비교 |
| 실험 분지비 원문 미확보 | 정량 검증 약화 | Phase 2 시작 전에 Snell/Wexler 계열 원문 회수 |
| 전이금속 d 전자 정적 상관 | 함수 의존성 큼, 스핀 오염 | CuT CASCI/MRCI 정적 기준(4.1), 함수 3종 + RKS/UKS 비교 |
| 상대론 효과(Ag, Au) | M–T 결합 극성·생성물 분지 오판 | ECP 대 X2C 비교 |
| Phase 2·4 앙상블의 로컬 비용(중앙 40–133일) | 일정 지연 | 축소 설계, Δt 최적화, 원격 CPU 사용(§6.5) |
| 다중 프로세스 실행 시 BLAS 과구독 | 수백 배 감속(측정됨) | `OMP/OPENBLAS_NUM_THREADS` 고정, 4 프로세스 × 2스레드 배치 |

---

## 8. 즉시 시작할 작업 (다음 세션)

1. 환경은 **uv로 관리**한다(`pyproject.toml` + `uv.lock`, Python ≥ 3.14, PySCF 2.15.1; 2026-11-30 lock 완료). TiDES는 프로젝트 의존성에 넣지 않고 회귀 기준 전용으로 별도 환경에 pip로 설치한다(`pip install git+https://github.com/jskretchmer/TIDES`; 분석 샌드박스의 uv는 git URL에서 설치할 수 없음). 회귀 스크립트: `scripts/phase0/tides_regression.py`. 선행 코드가 필요하면 §9에 따라 이 폴더로 복사하거나 새로 작성한다.
2. `rt/pair.py`: 임의 분자의 parent/daughter 쌍 생성(union 기저). HT에서 선행 `build_HT_mol`과 일치하는지 테스트.
3. HT 고정핵 RT-TDHF/TDDFT: ΔE_sud 보존과 P₀ 대 FCI 57.6 % 비교.
4. 2전자 FCI-Ehrenfest 프로토타입.
5. 실험 문헌(HT·CH₃T 조각 분포) 원문 확보.
6. (선택, 호스트에서) ROCm + GPU4PySCF HIP 빌드 후 CH₃T/aug-cc-pVTZ, toluene/cc-pVTZ의 J/K 시간을 `bench_rt_cost.py` CPU 값과 비교. 2배 미만이면 GPU 경로를 종료한다.
7. 원격 계산 자원(클러스터/클라우드 CPU) 확보 여부 결정. Phase 2 착수 전에 필요하다.

---

## 9. 프로젝트 구조와 폴더 정책

- **작업 폴더**: `~/projects/beta-decay-rttddft/`. 이 프로젝트의 모든 코드, 데이터, 문서를 여기에 둔다.
- **선행 폴더** `~/projects/beta-decay/`는 **읽기 전용 참조**로만 쓴다. 파일을 수정, 추가, 삭제하지 않는다. 이 프로젝트의 코드와 실행 환경은 선행 폴더에 의존하지 않는다(경로 import나 path 의존성 금지).
  - 선행 코드가 필요해지면 **필요한 부분만 이 폴더로 복사하거나 새로 작성**한다. 복사한 코드는 `src/betadecay_rt/legacy/`에 두고, 파일 머리에 출처(선행 경로)와 원본 sha256을 주석으로 남긴다. 새로 작성할 때는 선행 구현과 수치 결과를 비교하는 회귀 테스트를 `tests/`에 둔다.
  - 선행 데이터(`ht_631g.npz`, `h2t_631g.npz`, `h2t_631g_2d.npz` 등)도 필요할 때 `data/legacy/`로 복사해서 쓴다.
  - 선행 폴더는 git 저장소가 아니다. 복사의 출처 확인을 위해 원본 파일의 sha256을 `data/legacy_manifest.csv`에 기록해 두었다. 복사본의 해시가 이 기록과 같아야 한다.

```
beta-decay-rttddft/
├── README.md
├── pyproject.toml            # uv 프로젝트 정의
├── uv.lock                   # 고정된 의존성 (uv sync로 .venv 재현)
├── requirements.txt          # 참고용 목록 (uv.lock이 기준)
├── docs/research_plan.md     # 이 문서
├── benchmarks/
│   ├── bench_rt_cost.py      # 스텝당 비용 측정 (§6)
│   └── results/              # bench_results.csv, phase_cost_estimates_detail.csv
├── src/betadecay_rt/         # RT-TDDFT/Ehrenfest 드라이버 (Phase 0에서 작성)
│   └── legacy/               # 선행 코드에서 복사한 모듈 (필요 시)
├── scripts/                  # Phase별 실행 스크립트
├── data/                     # 생성 데이터 + legacy_manifest.csv
│   └── legacy/               # 선행 데이터 복사본 (필요 시)
└── tests/
```

---

## 10. Phase 0 결과 (2026-11-30)

코드: `src/betadecay_rt/` 0.1.0. 테스트: `tests/test_phase0.py`, 13개 통과. 그림: `docs/figures/phase0_validation.png`.
데이터: `data/phase0/`. 계산은 모두 분석 샌드박스(논리 CPU 8개)에서 수행했다.

### 10.1 구현

- **sudden quench**: parent KS 행렬식을 Löwdin 직교 기저 계수 C′로 옮긴 뒤, t = 0⁺부터 daughter 해밀토니안으로 전파한다. 붕괴 중심에는 union(H+He) 기저를 둔다.
- **복소 밀도 P = R + iA**: 허수부 A는 정확 교환 항에만 들어간다. F = … − i(k/2)K[A](RKS), E에는 +(k/4)Tr[K[A]A]를 더한다. 이로써 dE = Re Tr[F dP]가 성립한다.
- **전파자**: 2차 Magnus(암묵적 중점 규칙, 예측–수정).
- **Ehrenfest**: Löwdin 계수를 이어 가는 방식이며, 힘은 E(C′, R)의 정확한 기울기다(Löwdin 미분 항, 격자 응답, DF 보조기저 응답 포함). 적분은 Strang 분할(kick–drift–전자–drift–kick)을 쓰고, 동위원소 질량(T, ³He)을 적용한다.

### 10.2 검증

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

### 10.3 시간 간격과 전파자 (PBE0, RI, union 기저)

- **핵 고정, 5 fs** (그림 a): 쌍극자 오차는 Δt²에 비례한다. Δt = 0.1에서 HT 0.036, HTO 0.022, CH₃T 0.013 a.u.이고, Δt = 0.05에서는 0.010, 0.0055, 0.0045 a.u.이다.
- **수렴 기준 tol**: 1e-5와 1e-7의 정확도 차이는 무시할 수준이고, tol 1e-5에서 Fock 빌드가 25–30% 적다. 스텝당 Fock 빌드는 Δt = 0.05에서 약 2.9회, 0.1에서 약 3.0–3.4회다.
- **Mulliken 전하**: diffuse union 기저에서 의미 없는 값이 나온다(오차 O(1)–O(10)). 이후에는 쌍극자와 Löwdin/Hirshfeld 전하를 쓴다.
- **Ehrenfest 20 fs** (평형 구조에서 출발, 초기 속도 0, 그림 b): 총에너지 변동은 HT 0.45, HTO 0.41, CH₃T 0.74 mEh다. 대부분이 붕괴 직후 1 fs 안에 생긴다. CH₃T에서는 완만한 하강이 이어진다. HTO를 Δt = 0.025로 돌리면 변동이 0.033 mEh로 줄어든다.
- **핵 궤적의 Δt 수렴** (HTO 10 fs, Δt = 0.025 기준, 그림 c): 남은 O–H 결합 길이의 최대 차이는 Δt = 0.05에서 0.009 bohr, 0.1에서 0.08–0.13 bohr, 0.2에서 0.13 bohr다. 오차는 힘 갱신 간격(n_e)이 아니라 전자 Δt가 좌우한다. **생산 계산에는 Δt_e = 0.05 a.u.가 필요하다.** 핵 스텝은 0.5 a.u.(n_e = 10)로 충분하다.
- **CFM4 (4차 무교환자 Magnus)**: 짧은 시간에서는 4차로 수렴하는 것을 확인했다(HF 쌍극자 오차, Δt = 0.2에서 2.4e-4 대 Magnus-2 Δt = 0.05에서 8.0e-4). 그러나 Fock 행렬 보간이 시간 대칭이 아니어서 에너지가 계속 한쪽으로 빠진다(40 a.u.에 −3.9e-2 Eh). 실험 옵션으로만 남긴다. 시간 대칭 4차 전파자(가우스 노드에서 자기일관적으로 푸는 CFM4 또는 Gauss–Legendre 방법)는 Phase 1과 병행할 개선 후보다.

### 10.4 Phase 2–4 비용 추정 수정 (§6.3 대체, 샌드박스 기준)

측정값(Δt_e = 0.05, 전자 스텝당 Fock 약 3.3회, 핵 스텝 0.5 a.u.마다 기울기 1회와 구조 재구성 2회)을 반영하면 작업별 비용은 기존 중앙 추정의 **2.4–2.8배**가 된다.

| Phase | 기존 중앙 | **Phase 0 반영** |
|---|---:|---:|
| 0 | 0.2 일 | 0.4 일 (실제 사용: 약 6 h, 2스레드 × 4 병렬) |
| 1 2전자 벤치마크 | 4.4 일 | **11 일** |
| 2 다전자 (전체 / 축소) | 133 / 55 일 | **363 / 150 일** |
| 3a CAP | 2.2 일 | **6 일** |
| 3b MASH | 75 일 | 208 일 |
| 4 전이금속 (전체 / 축소) | 66 / 40 일 | **178 / 109 일** |

결론:
1. Phase 1(약 11일)까지는 로컬에서 할 수 있다.
2. Phase 2와 4는 원격 CPU 없이 로컬에서 할 수 없다.
3. 비용을 줄이는 수단은 세 가지다.
   - (i) 시간 대칭 고차 전파자: Δt를 2–4배 키울 수 있다면 비용이 같은 비율로 준다.
   - (ii) 붕괴 중심의 union 기저에서 가장 조밀한(tight) He 함수를 정리: 고주파 성분이 줄어 Δt를 키울 수 있는지 확인이 필요하다.
   - (iii) 호스트 CPU 실측(16스레드)과 GPU 실험(`benchmarks/gpu/`)으로 기준값을 다시 잡는다.

### 10.5 단일 궤적에서 본 정성적 경향 (물리적 결론 아님)

평형 구조에서 정지 상태로 출발해 반동이 없는 단일 Ehrenfest 궤적의 결과다.
- **HT**: He–H 거리가 1.40 → 14.8 bohr로 해리한다. FCI에서는 약 60 %가 결합 채널에 남는다. 평균장이 채널을 분기시키지 못하는 Ehrenfest의 한계가 바로 드러난 것으로 보이며, Phase 1에서 정량화한다.
- **HTO**: He–O 1.81 → 4.96 bohr로 He가 이탈하고, O–H는 1.81 → 2.49 bohr로 크게 신장한다(OH⁺ 여기와 부합).
- **CH₃T**: He–C 2.05 → 6.9 bohr로 He가 즉시 이탈한다. Ikuta 등(1977)이 CH₃He⁺ 바닥상태가 반발성이라고 본 결과와 부합한다.

### 10.6 미해결 항목

- **Octopus**: conda-forge 패키지가 없어 소스 빌드가 필요하다. 보류.
- **GPU 실험**: 호스트에서 실행해야 한다. `benchmarks/gpu/README.md` 참조.
- **TiDES**: 회귀 기준 전용이며 별도 환경(pip)에 설치한다.
