# GCP Spot VM 운영 (Ehrenfest 캠페인)

## 구성
| 위치 | 구성 요소 | 역할 |
|---|---|---|
| VM (`n4a-custom-12-24576`, Spot, us-central1-b) | `bdrt-worker.service` | 부팅 시 `CAMPAIGN_DIR` 캠페인 실행 (`python -m betadecay_rt.campaign run`) |
| | `bdrt-shutdown-sync.service` | 부팅 기록, 종료 시(워커가 멈춘 뒤) 선점 여부 기록 + 최종 GCS 업로드 |
| | `bdrt-sync.timer` | 15분마다 `~/bdrt-runs` → `gs://computation-project-bdrt/runs/` |
| | `bdrt-run.sh` 크래시 카운터 | 워커가 오류로 연속 3번 종료 → 플래그 삭제 (+ 전원 끔). 수동 재시작·선점은 세지 않음 |
| Cloud Run 함수 `bdrt-restarter` | `scripts/gcp/restarter/main.py` | 5분마다: 플래그가 있고 VM이 `TERMINATED`면 `start` |
| Cloud Scheduler `bdrt-restarter` | | 함수 호출 (OIDC) |
| GCS | `control/run_enabled` | 자동 재시작 허용 플래그. 캠페인 완료/크래시 루프 시 VM이 직접 삭제 |

설정 파일: VM의 `/etc/bdrt/bdrt.env` (`scripts/gcp/vm/bdrt.env.example` 참고).

## 재시작 보장 방식
* 각 궤적은 `CKPT_WALL_S`(기본 300 s)마다, 그리고 SIGTERM을 받으면 현재 핵 스텝을 마친 뒤
  `traj/<id>/ckpt.h5`에 정확한 상태(R, v, grad, C', Fock 이력)를 원자적으로 저장한다.
  재개 결과는 중단 없는 계산과 수치적으로 같다 (`tests/test_campaign.py`).
* 관측량 `obs.h5`는 재개 시 체크포인트 시점까지 잘라낸다.
* 궤적이 오류로 2번 실패하면 `FAILED`로 격리하고 나머지를 계속한다. 에너지 보존 위반
  (`e_drift_max`, 기본 5 mEh)도 실패로 처리한다.
* Spot 선점 시 종료 유예는 최대 30 s(best effort): 워커 15 s, 최종 업로드 12 s. 시간이 모자라도
  디스크는 STOP 상태에서 보존되므로 다음 부팅에서 이어 간다.

## 일상 운영 (로컬 PC, `export BDRT_INSTANCE=<VM 이름>`)
```bash
scripts/gcp/restarter/bdrt-ctl.sh status    # 플래그, VM 상태, 함수 로그, 최근 이벤트
scripts/gcp/restarter/bdrt-ctl.sh enable    # 자동 재시작 허용 (캠페인 시작 전에)
scripts/gcp/restarter/bdrt-ctl.sh stop      # 플래그 해제 + VM 정지 (수동 정지는 항상 이걸로)
```
수동으로 VM을 끌 때 플래그를 먼저 지우지 않으면 5분 안에 함수가 다시 켠다.

## 새 캠페인 시작 (VM)
```bash
cd ~/beta-decay-rttddft
.venv/bin/python -m betadecay_rt.campaign init ~/bdrt-runs/<name> --system HTO --n 100 --t-fs 50
#   (smoke 샘플링; 실제 Phase 2는 init/<id>.npz 를 Wigner 샘플로 교체)
sudo sed -i "s#^CAMPAIGN_DIR=.*#CAMPAIGN_DIR=$HOME/bdrt-runs/<name>#" /etc/bdrt/bdrt.env
sudo systemctl restart bdrt-worker
.venv/bin/python -m betadecay_rt.campaign status ~/bdrt-runs/<name>
```
그 다음 로컬에서 `bdrt-ctl.sh enable`.

## 재시작 함수 배포 (1회, 로컬 PC)
```bash
scripts/gcp/restarter/deploy.sh <VM 이름>
gcloud scheduler jobs run bdrt-restarter --location=us-central1   # 즉시 1회 실행
gcloud functions logs read bdrt-restarter --gen2 --region=us-central1 --limit=10
```
권한: `bdrt-restarter` 서비스 계정은 이 VM의 `instances.get/start`(사용자 정의 역할, VM 단위 바인딩)와
버킷 읽기만 가진다. `start`가 권한 오류로 실패하면 로그의 누락 권한을 `bdrtInstanceStarter`에 추가.
