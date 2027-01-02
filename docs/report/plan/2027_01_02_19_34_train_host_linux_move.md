# 학습 호스트 Linux 이전 인계

사용자 결정(2027-01-02): 학습 호스트를 Linux로 부팅해 학습(배포판은 설치 때 확정, Manjaro에서 Xubuntu 26.04 LTS로 바꾸는 쪽을 검토 중). 같은 SSD를 나눠 Windows와 듀얼 부팅, 개발 파일은 Linux로 옮김. 이유: RAM·VRAM을 덜 쓰고 공식 PyTorch 커널 지원을 받기 위함.

## 멈춘 지점
| 일 | 상태 | 이어 갈 곳 |
|---|---|---|
| 본 학습 `stage1-main` | 47,576에서 저장하고 멈춤. 공용 사본 해시 확인 | [본 학습 기록](../experiment/2026_12_23_10_26_stage1_main.md#다른-환경에서-이어-가기) |
| 승패 가중 0.1 시험(`main01`) | 전체 888(푼 뒤 632)에서 멈춤. 목표 1,477(푼 뒤 1,221), 589 update 남음 | [위치 원인 시험](../experiment/2027_01_02_16_35_position_cause_tests.md) |
| 여러 판 섞기 시험(`mix01`) | 시작 전. CPU 시험 통과, CUDA에서는 안 돌림. `main01`의 256 저장본에서 시작 | 같은 문서 "진행 중" |
| 손실 끊기 시험(`cut01`) | 시작 전. `mix01`에서도 위치가 지워질 때만 | 같은 문서 "진행 중" |
| 승패 가중·끊기·섞기·저장본 변환 코드 | 브랜치 `outcome-weight`, `outcome-weight-src4`. 기본 끔, master 미반영. 실제 `mix01` 저장본 변환과 GPU 시험은 안 함 | 브랜치 안 `docs/report/plan/2027_01_02_10_40_outcome_weight_move.md` |
| 유닛 위치 디코더 | 위치 문제 결론까지 보류. 예측 127창, 실제 위치 1,980판 저장, 학습은 시작 전 | 백업 `extra/` 안 `decode/HANDOFF.md` |
| 세계 모델 화면 | 지도·게임 화면 두 가지 완성(세 판, 36,808). CPU 호스트 `local/work/wmview/view`의 `games`·`pred_gpu`·`rep`는 복원할 때까지 지우지 않음 | 백업 `small/` 안 `wmview/FORMAT.md` |

## 다른 호스트에서 도는 일
학습 호스트가 꺼져도 계속됨. 그 호스트가 재부팅되면 이어지지 않음. 다시 시작하는 명령은 마지막 칸의 파일(백업, `local/work/area2/` 기준).

| 일 | 결과 위치(`<shared>/scratch/`) | 명령 |
|---|---|---|
| 본 학습 저장본 넷의 능력 점수(오르내림 확인) | `area2_lanes32/spread/table.txt` | `lanes32/HANDOVER.md` 5절 |
| 1만 판 장면 모음 | `area2_posfix/scene_bank_10k/`(`state/host0.txt`가 `DONE: ok:`로 시작하면 끝) | `opt4/train/HANDOFF_0102.md` 1절 |
| `outcome-weight-src4` 전체 CPU 시험 | `area2_posfix/src4j_fulltest/`(`DONE` 또는 `FROZEN.txt`) | 같은 파일 1절 |
| 본 학습 둘째 반 바퀴 저장본 기다림(10분마다 폴더만 확인) | 없음 | `s6prep/main/HANDOFF_0102.md` 5절 |

## 백업
`<shared>/host_backup/train_host_20270102/`. 저장소가 공개라 중간 브랜치는 GitHub에 올리지 않음.

| 경로 | 내용 |
|---|---|
| `git/uranium_all.bundle`, `refs.txt`, `worktrees.txt` | 모든 브랜치·태그·원격 기록. 다른 호스트에서 풀어 참조 843개 일치 확인(01-02 19:3x) |
| `local/` | 작업 폴더의 1 MiB 이상 파일. 같은 내용은 한 번만 |
| `big_index.jsonl` | 1 MiB 이상 파일마다 원래 경로 전부, sha256, 둔 곳. 공용 드라이브에 이미 같은 해시가 있으면 그 위치 |
| `small/` | 1 MiB 미만 파일(tar.zst) |
| `extra/` | worktree별 작업 폴더, 대화 기록·작업 기억, 시험 스크립트 |
| `README.md`, `START_PROMPT.md`, `restore.py`, `VERIFY.txt` | 되돌리는 법, 새 환경에서 붙여 넣을 프롬프트, 스크립트, 검증 결과 |

- `.env` 사본은 `extra/late/windows.env`. 넣지 않음: ssh 키와 설정, 로그인 정보(따로 옮김), 컴파일 캐시(`inductor`), `.venv`, `third_party/`(`tools/pins.txt`와 패치로 다시 받음).
- `VERIFY.txt`가 `ALL OK`로 끝나기 전에는 원본을 지우지 않음.

### 먼저 되돌릴 것
작업 폴더 `local/work/area2/` 기준.

| 경로 | 쓰는 곳 |
|---|---|
| `s6prep/main/`(`stage1_main.toml`, `envmain.ps1`, `RUNBOOK.md`, `HANDOFF_0102.md`, `venv_freeze_0102.txt`, `R/`) | 본 학습 설정·스위치·기록 |
| `s6prep/main/keep40291/` | 공용 체크포인트 폴더에 없는 본 학습 저장본 |
| `lanes32/`: `RULES.md`, `HANDOVER.md`, `gpu/main01/`의 `state-00888`·`state-00256`·`state-00556`·`state-00856`, `enc-*`, `rows-*`, `*.jsonl`, `source.json` | `main01` 이어 가기와 비교. `mix01`은 `main01` 기록이 없으면 시작 안 함 |
| `lanes32/base/main01` | `main01` 시작점. 공용의 47,092는 본 학습을 재개하면 밀려서 지워짐 |
| `encdiag/bank`, `encdiag/threshold.json`, `revive/gpu/revive/state-01500` | 위치 평가 |
| `opt4/train/`(`PROGRESS.md`, `HANDOFF_0102.md`, `gate300/`, `gpu3/`) | 시험 절차와 기록 |
| `compare_run/`(`skipguard.py`, `PROGRESS.md`) | 학습 시작에 필요 |

## 새 환경 순서
1. NVIDIA 드라이버, `uv`, Python 3.14, PyTorch 2.14.1(CUDA 13.0), 일반 `triton`, CUDA 도구, CMake, GCC. 지금 값: 드라이버 621.47, CUDA 13.4, Python 3.14.9, numpy 2.5.4, safetensors 0.8.0.
2. 공용 드라이브 연결, ssh 별칭, `.env`(경로를 Linux로).
3. bundle에서 저장소 복원, `origin` 연결, 백업에서 `local/` 복원.
4. `tools/openbw/build.sh`, `tools/openbw/build_bridge.sh`, `tools/cpp/build.sh`. 커널은 첫 사용 때 빌드. 본 학습은 `cb6d4cc7` 사본에서 따로 빌드.
5. 전체 CPU 시험, GPU 시험(`-m gpu`). Linux CUDA 학습 경로는 처음.
6. 데스크톱을 끈 상태에서 카드·일반 메모리 측정.
7. [spec 변경](#사용자-확인이-필요한-spec-변경) 사용자 확인. 그 전에는 아래를 시작하지 않음.
8. 같은 저장본(47,576)에서 첫 30 update의 손실·시간·메모리를 옛 기록과 비교. 비트 단위로는 같지 않을 수 있음. 지금 값: 중앙값 약 9.1 s, 예약 최대 12.24 GiB(43,595~43,596), 빈 캐시 첫 update 약 2,733 s.
9. 끊고 이은 결과 비교(재개 시험).
10. `main01`을 888부터. 첫 30 update 기준: 9.2 s, 예약 11.8 GiB까지, 손실 0.92~0.94. OS가 바뀐 것을 결과 옆에 적음.
11. `main01` 1,477 능력 점수 → `mix01`.

정지 파일: 본 학습 것(`STOP`, `GUARDSTOP` 등)은 지우지 않고 이름을 바꿈, 시작은 `-ClearStop`. 시험의 `STOPALL`은 시작 스크립트가 치움.

## Windows에 묶인 것
| 지금 | Linux에서 |
|---|---|
| 시작·중지·자동 재개 스크립트(`.ps1`), 분리 실행(WMI) | 새로 씀 |
| `memguard.py`(Windows commit 메모리), 카드 공유 메모리 기록 | 기준을 새로 정함. Linux에서는 넘친 카드 메모리가 일반 메모리로 밀리지 않고 오류로 끝날 수 있음 [추정] |
| `triton-windows`, `URANIUM_TRITON_BINARY_ONLY` | 일반 `triton`. 스위치가 필요한지 확인 |
| compile 캐시, GPU 커널, DLL | 다시 만듦 |
| 스크립트 안 드라이브 경로 | 고침 |
| [래더 리플레이 수집](../../spec/2026_10_16_22_48_043-ladder-replay-collector.md), SC:R | Windows 전용. Windows로 부팅했을 때만 |

## 사용자 확인이 필요한 spec 변경
아직 고치지 않음. 학습은 짧은 시험까지 Windows 학습 호스트에서만 하는 규칙([060](../../spec/2026_10_15_22_24_060-infra.md)-R8)이라, 확인 전에는 Linux에서 어떤 학습도 시작하지 않음.

| spec | 바꿀 것 |
|---|---|
| [060](../../spec/2026_10_15_22_24_060-infra.md) 제목·7행·OS 표·R3·R8, [061](../../spec/2026_10_15_22_24_061-shared-storage.md) OS 표·AC4·AC5·AC9, [020](../../spec/2026_10_15_22_24_020-env-orchestration.md)-R7, [000](../../spec/2026_10_15_22_24_000-overview.md), [001](../../spec/2026_10_15_22_24_001-system-architecture.md), [032](../../spec/2026_10_15_22_24_032-model-architecture.md), [041](../../spec/2026_10_15_22_24_041-imitation-learning.md)-R15, [042](../../spec/2026_10_15_22_24_042-rl-training.md), [spec 목록](../../spec/README.md) 000·060 행, [명령어](../../guide/commands.md), `AGENTS.md` | "Windows CUDA 학습 호스트" → "Linux CUDA 학습 호스트" |
| [062](../../spec/2026_12_05_08_06_062-rust-migration-cpp.md)-R6·R7, [001](../../spec/2026_10_15_22_24_001-system-architecture.md)-R8, [031](../../spec/2026_10_15_22_24_031-action-space.md)-R7 | Windows(MSVC) 빌드와 비트 일치 시험을 계속 지킬지 |
| [043](../../spec/2026_10_16_22_48_043-ladder-replay-collector.md) | 래더 수집을 Windows 부팅 때만 할지, 멈출지 |
