# 명령어 상세

옵션·동작·운영 주의. 요구사항은 괄호 안 spec ID.

## 0. 명령 현황 (2026-12-06, Rust 삭제 뒤)
`python -m uranium <명령> --help`로 확인한 명령: `ladder`·`hostd serve`·`agent`·`supervise`·`worker`·`manifest`·`devices`·`plan-check`·`run`·`cmddump`·`opsdump`·`eval-worker`·`eval-status`·`calibrate`·`branch`. 그 밖에 `python -m uranium.shard.{build,teacher,model_games,automation,remeta,split,relabel,dagger}`, `tools/eval/{protocol,tables,granularity,rush_check_plan,iron_botgen_plan}.py`.

| 옛 명령 (Rust, 삭제) | 지금 |
|---|---|
| `uranium-hostd serve` | `python -m uranium hostd serve` |
| `uranium-env run`·`calibrate` | `python -m uranium run`·`calibrate` |
| `uranium-agent serve --listen --out` | `python -m uranium agent --listen <주소> [--policy t0\|random\|model] [--checkpoint <공용 드라이브 상대 경로>] [--results <jsonl>]` |
| `uranium-agent summarize` | 이관 안 됨(`run`이 `summary.md`를 씀) |
| `uranium-train worker`·`supervise`·`manifest` | `python -m uranium worker`·`supervise`·`manifest <dir> [--verify] [--jobs N] [--work <로컬>]`(자식 `bc`·`rl`은 없음, 8절) |
| 이관 안 됨 `bc-epoch`·`split-stats`·`eval-games`·`feed-digest`·`label-check`·`mix-fractions`·`z-table` | 이관 안 됨 |
| `uranium-replay build` | `python -m uranium.shard.build --manifest <목록 TSV> --out <로컬> --work <로컬>`(048). 목록은 `uranium.shard.teacher`·`model_games`가 만듦. 옛 `--src`·`--records`·`--until-frame`·`--time-limit`·`--relabel`·`--memory-log` 인자는 없음(6절) |
| `uranium-replay cmddump`·`opsdump` | `python -m uranium cmddump`·`opsdump` |
| `uranium-replay inspect`·`convert`·`check-screp`·`ophist`·`play`·`roundtrip`·`shard-stats`·`dataset-stats`·`granularity`·`mapgen` | 이관 안 됨(헤더·명령 읽기는 라이브러리 `uranium.replay`뿐) |
| `casc-extract` | 이관 안 됨 |
| `cargo build` | 없음. C++는 `tools/cpp/build.sh`·`build.ps1`, 브리지는 `tools/openbw/build_bridge.*` |
| `cargo test` | `python -m pytest tests/python`(C++ 시험은 라이브러리 필요) |

- `tools/eval/rush_check_plan.py` 인자는 `--botgen`·`--teacher-tp`·`--botgen-tp`(+`--extra-p`·`--extra-t`·`--part`·`--name`·`--out`·`--out-dir`·`--first-game`)만 남음. `--dagger`·`--distill`·`--teacher-round`·`--teacher`·`--checkpoint`·`--memory-log`는 삭제(P3.7), 4·5절의 그 인자 설명은 기록용.
- 옛 Python 모델 명령(`bc`·`bc-eval`·`bc-profile`·`bench`·`rl`·`serve`·`scr`·`random-checkpoint`·`distill-label`·`diag`, 도구 `branch_plan.py`·`explore_plan.py`·`per_action.py` 등)도 지금은 없음. 7·9·10·11절과 2절은 기록용.


### 옛 로컬 경로 → 백업 위치 (영역 ① 정리, 2026-12-05 백업)
- 백업 루트 `<shared>/archive/migration_area1/`. 파일 단위 SHA-256 목록 `SHA256SUMS`(21,998개) 대조 전부 일치.
- 리포트는 옛 경로를 그대로 둠. 옛 경로에서 찾을 때 아래 규칙으로 변환.

| 옛 경로 | 백업 위치 |
|---|---|
| `local/raw/` | `local_raw/` (통째) |
| `local/work/<폴더>/` | `local_work/<폴더>/` (파일당 50 MB 이하만, `target/`·`.git` 제외, 큰 중간물은 삭제) |
| `local/work/refactor/` | `local_work/refactor/` (옛 히스토리 bundle 포함, 통째) |
| `runs/<이름>/` | `runs/<이름>/` (통째) |
| `local/work/understand_probe/dump/out/` | 원본 `<shared>/eval/understand-probe-20261203/dumps/` |

- `local/work/<폴더>` 안 경로를 쓰는 측정 프로토콜 조건 해시(`PROTOCOL_PATHS`)는 옛 지점을 비울 때 바뀜.


목차: [0 명령 현황](#0-명령-현황-2026-12-06-rust-삭제-뒤) · [1 설치·설정](#1-설치설정) · [2 벤치·프로파일](#2-벤치프로파일) · [3 게임 실행](#3-게임-실행) · [4 교사·DAgger·증류 데이터](#4-교사dagger증류-데이터) · [5 분기 게임·경로 측정](#5-분기-게임경로-측정) · [6 리플레이](#6-리플레이) · [7 BC](#7-bc) · [8 감시·작업자](#8-감시작업자) · [9 RL](#9-rl) · [10 단서 진단](#10-단서-진단) · [11 계획 JEPA S0](#11-계획-jepa-s0) · [12 래더 수집](#12-래더-수집) · [13 Windows](#13-windows) · [14 여러 호스트](#14-여러-호스트) · [15 문제 해결](#15-문제-해결)

## 1. 설치·설정

### .env·작업 파일
- `cp .env.example .env` 후 값 입력. 새 키는 `.env.example`에도. 프로세스 환경변수 우선.
- `python -m uranium`은 시작 시 읽음, 셸 스크립트는 `tools/env.sh`(Windows `tools\env.ps1`). Windows 경로는 작은따옴표.
- `URANIUM_ENV_FILE`(프로세스 환경변수로 지정): `<repo>/.env` 대신 그 파일을 읽음. `python -m uranium`·셸 스크립트 공통, 파일이 없으면 아무것도 안 읽음([001-R9](../spec/2026_10_15_22_24_001-system-architecture.md)).
- 학습 호스트 필수: `URANIUM_SHARED_DIR`, `URANIUM_MAPS_DIR`, `URANIUM_CACHE_DIR`, `URANIUM_PYTHON`(venv python, 작업자·감시가 학습 자식을 띄울 때 씀). Linux ROCm 호스트는 `MIOPEN_USER_DB_PATH`(고정 로컬 폴더)도.
- 작업 로그·생성 파일·일회용 스크립트: `<repo>/local/work/<작업>/`. 호스트별 스크립트: `<repo>/local/scripts/`. 게임 데이터: `<repo>/local/sc_data/`(`openbw/`, `maps/`).

### Git LFS
- `releases/**/model.safetensors`는 Git LFS. 장비마다 한 번 `git lfs install`, 받은 뒤 포인터만 있으면 `git lfs pull`. 가중치를 안 쓰는 장비는 포인터로 둬도 됨.

### Python·PyTorch ([AMB-000-4](../spec/README.md), [001-R8](../spec/2026_10_15_22_24_001-system-architecture.md))
- 학습·추론은 Python 3.14 + PyTorch 2.14(`python/uranium`). `uranium` 패키지 = 순수 Python(setuptools, [062-R6](../spec/2026_12_05_08_06_062-rust-migration-cpp.md)) + C++ 라이브러리(`cpp/`, ctypes `uranium.cpp`).
- C++ 라이브러리: `tools/cpp/build.sh`(Linux GCC) / `tools\cpp\build.ps1`(Windows MSVC, Visual Studio 생성기) → `build/cpp/lib/liburanium_cpp.so` / `uranium_cpp.dll`. 다른 폴더면 `.env` `URANIUM_CPP_LIB_DIR`. C++를 고치면 다시 빌드. zstd는 `cpp/extern/zstd`(버전 `tools/pins.txt`), 호스트 설치 없음.
- Rust 확장 `uranium._core`·Rust 실행 파일(cargo 빌드)은 삭제됨(2026-12-06, [062-R10](../spec/2026_12_05_08_06_062-rust-migration-cpp.md)). 아래에 `uranium._core`·`target/release/*`·`cargo`가 남은 문구는 이관 안 됨으로 읽음.
- 호스트마다 venv → torch(Linux ROCm은 그 GPU용 빌드) → 저장소 루트에서 `-e .` 설치 → C++ 라이브러리 빌드. 명령은 아래 블록.

```powershell
# CUDA 호스트 (Windows PowerShell, uv는 scoop)
git pull --ff-only
uv venv --python 3.14 .venv                                   # 처음 한 번
uv pip install --python .venv\Scripts\python.exe "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu130   # 처음 한 번
uv pip install --python .venv\Scripts\python.exe numpy safetensors pytest   # 처음 한 번
uv pip install --python .venv\Scripts\python.exe -e ".[compile]"   # 의존성이 바뀔 때 ([compile] = triton-windows: CUDA 기본 torch.compile에 필요)
tools\cpp\build.ps1                                            # C++ 라이브러리
```
```bash
# Linux ROCm 호스트: 그 GPU용으로 빌드한 PyTorch가 든 venv에 설치
git pull --ff-only
uv pip install --python <venv>/bin/python -e .
tools/cpp/build.sh
```
- 작업자가 도는 중에는 재설치·빌드 금지. 먼저 멈추고(Ctrl+C / `kill -INT <pid>`) 갱신 → 다시 띄움([8 감시·작업자](#8-감시작업자) "코드 교체").
- 평가·RL용 게임 호스트는 OpenBW·BWAPI·브리지도 같은 커밋으로 다시 빌드하고 hostd 재시작.
- 직접 빌드한 torch 보호: torchvision·torchaudio 등 torch 의존 패키지는 공식 torch를 끌어옴 → 소스 빌드 또는 `--no-deps`(GPU 연산자는 따로 빌드). 설치 뒤 `python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"`로 버전·GPU 아키텍처 확인. `uranium`은 torch에 의존하지 않음, `[compile]`(triton-windows)은 Windows에서만 설치.
- Linux ROCm 호스트 실행 환경: 그 호스트 rocBLAS 경로를 `LD_LIBRARY_PATH`에, `HSA_ENABLE_SDMA=0`.
- Linux ROCm 호스트의 ROCm 패키지 버전이 바뀌면([rocm_10_1](../report/investigation/2026_11_17_16_27_rocm_10_1.md)): 그 GPU용 rocBLAS를 같은 버전 소스로 다시 빌드, torch도 그 ROCm에 맞춰 다시 빌드(같은 소스 커밋·옵션, 한 호스트에서 빌드해 wheel 복사, 절차 리포트 9절). torch를 아직 다시 빌드하지 않은 동안만(다른 MIOpen 버전으로 빌드된 torch) `.env`에 `PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK=1`(pytest는 `.env`를 읽지 않으므로 셸에 export). 직접 쓴 커널 캐시는 torch 빌드 때의 HIP 버전으로 구분돼 torch를 다시 빌드하면 새로 빌드됨. 확인: `-m gpu` 테스트, `bench suite`, `bench bc`.
- 정밀도([032-R8](../spec/2026_10_15_22_24_032-model-architecture.md)): CUDA bf16 혼합, ROCm f32. 커널 선택([041-R15](../spec/2026_10_15_22_24_041-imitation-learning.md)): cuDNN benchmark는 CUDA만, ROCm은 MIOpen find-db(`MIOPEN_USER_DB_PATH`)만(ROCm benchmark는 모양마다 수 초~수 분 탐색).
- Burn: 마지막 커밋 태그 `burn-final`. Burn 체크포인트(`model.bpk`)는 보관만, 읽지 않음([061-R10](../spec/2026_10_15_22_24_061-shared-storage.md)).

### OpenBW·브리지·T1 봇 ([spec 011](../spec/2026_10_15_22_24_011-bridge-openbw.md), [spec 021](../spec/2026_10_15_22_24_021-opponent-pool.md))
- OpenBW/BWAPI: `tools/openbw/build.sh` → `third_party/bwapi/build/bin/BWAPILauncher`. 패치 `third_party/patches/`(0001~0017) 순서대로. `URANIUM_OPENBW_TREE=<폴더>`면 `third_party` 대신 `<폴더>/openbw`·`<폴더>/bwapi`에 받아(없으면 clone) 패치·빌드(`<폴더>/bwapi/build`), 쓰고 있는 빌드는 그대로. OpenBW·BWAPI·T1 봇의 URL·커밋·sha256·패치 이름은 `tools/pins.txt`(`<키> <값>` 줄, 두 셸이 같이 읽음).
- 브리지: `tools/openbw/build_bridge.sh` → `bridge/openbw/build/liburanium_bridge.so`. C++ 하나(`bridge/openbw/src`, 프로토콜·전송은 `cpp/`의 `uranium_proto`를 같이 빌드). 프로토콜 버전 6(고정 레이아웃, [010-R1](../spec/2026_10_15_22_24_010-game-protocol.md)). 에이전트 서버는 `python -m uranium agent`(정책 `t0`·`random`, `--checkpoint`면 `model`). 브리지·에이전트는 모든 PC에서 같은 커밋으로 빌드.
- Windows: `tools\openbw\build.ps1` → `tools\openbw\build_bridge.ps1` → `tools\oss\build_<bot>.ps1`([13 Windows](#13-windows)).
- T1 봇: `tools/oss/build_<bot>.sh`(`ualbertabot`, `steamhammer`, `zzzkbot`, `stardust`, `mcrave`, `iron`) → `<URANIUM_OSS_BOTS_DIR>/<bot>/{module.so, VERSION}`. 상대 ID `<bot>@<버전>`([021-R3](../spec/2026_10_15_22_24_021-opponent-pool.md)).
  - `-DNDEBUG`(원본 Release·Windows 빌드와 같음). 플래그가 바뀌면 오브젝트 재생성(`build/obj/<bot>/.flags`).
  - 원본을 다시 빌드하면 모든 설정 변형 폴더(`<bot><tag>/`)에 새 `module.so` 복사 + 원본과 sha256 일치 확인(변형 = 설정 파일만 다른 원본 복사본).
- T1 설정 변형(spec 021 "T1 설정 변형"): 원본 빌드·배포 뒤 `python3 -I tools/oss/make_variant.py --bot <bot> --variant <tag> --file <설정 파일> (--replace <이전> <이후> | --lines A-B --text <새 줄>)` → `<URANIUM_OSS_BOTS_DIR>/<bot><tag>/`, `VERSION` `<bot><tag>@<원본 버전>-<tag>`.
  - 바이너리 해시 일치 확인, [oss_bot_porting](../report/survey/2026_10_16_00_18_oss_bot_porting.md)에 적을 값(파일·줄·이전 → 이후·sha256) 출력.
  - 게임 호스트마다 같은 인자로(Windows는 venv python). 예시는 스크립트 머리말.

### 게임 데이터·표
- 추출([011-R13](../spec/2026_10_15_22_24_011-bridge-openbw.md)): 추출기(Rust `casc-extract`)는 삭제, 이관 안 됨. 이미 추출한 `local/sc_data/openbw`를 장비 사이 복사해 씀 → `.env` `URANIUM_DATA_DIR`.
- BWAPI 타입 표([013-R1](../spec/2026_10_15_22_24_013-version-mapping.md)): `python tools/bwapi-tables/bwapi_tables.py tables [--bwapi third_party/bwapi/bwapi]`(기본 소스 `URANIUM_BWAPI_SRC`).
- 맵 사전계산(v2): 학습 호스트는 build 산출물을 `URANIUM_MAPS_DIR`에 복사. 없으면 `bc` 시작 검사에서 "map hash(es) ... have no map precompute v2"로 끝나고 작업자가 재시작 반복.
```bash
cp -n <shared>/datasets/replays/build/maps/*.toml <URANIUM_MAPS_DIR>/     # Windows: Copy-Item
```

### 구현 스위치 (AMB-000-4, [032-R19](../spec/2026_10_15_22_24_032-model-architecture.md))
- 같은 수식, 장비별 빠른 쪽. 근거 [pytorch_opt](../report/bench/2026_10_24_07_03_pytorch_opt.md).
- 미지정이면 백엔드 기본값(`python/uranium/device.py` `IMPL_DEFAULTS`). 표의 "학습" = BC 학습 진입점(`bc`·`bench bc`·`bc-profile`)에서만 쓰는 `TRAIN_DEFAULTS`(추론 프로세스는 컴파일이 느려지는 스위치를 켜지 않음). 환경변수·`.env`가 이김.
- 표의 "1단계 학습" = `python -m uranium train`(CUDA)에서만 쓰는 `STAGE1_CUDA_DEFAULTS`(`python/uranium/train.py`). 2단계·관문·추론·ROCm은 그대로. 하나씩 끌 수 있음. 필요한 것을 끄면 딸린 기본값도 꺼짐(직접 켠 값은 그대로 두고 오류): `URANIUM_TRAIN_STATE_FORWARD` 끔 → `URANIUM_TRAIN_KEEP_LINEAR`·`URANIUM_TRAIN_BELIEF_BATCH`, `URANIUM_TRAIN_WGRAD_BATCH`·`URANIUM_TRAIN_WGRAD_SEGMENTS` 둘 다 끔 → `URANIUM_TRAIN_KEEP_LINEAR`, `URANIUM_BELIEF_LOOP=torch`이거나 belief 모양이 표본 커널 밖 → `URANIUM_TRAIN_BELIEF_BATCH`(PyTorch 표본 경로와 묶음의 GPU 시험 전). 안 도는 스위치는 메타 `kernels`에 `off`로 남음. 전부 기준 구현으로 돌리려면(새 run) 표의 1단계 스위치와 `URANIUM_TRAIN_GRAPH`·`URANIUM_TRAIN_PAD_ENTITIES`·`URANIUM_TRAIN_COMPILE`·`URANIUM_FEED_HOST`·`URANIUM_ENTITY_ATTN`을 모두 끄고 `URANIUM_BIN_CE=groups`. `URANIUM_TRAIN_GRAPH=off` 하나로는 나머지가 남고, 돌던 run은 패딩을 바꾸면 재개 거부.
- 적용 값은 체크포인트 메타 `kernels`에 남음(041-R15). 층 모양이 가정과 다르면 그 최적화는 자동으로 라이브러리 경로.
- 1단계 학습(`python -m uranium train`, CUDA): `PYTORCH_CUDA_ALLOC_CONF`가 없으면 `expandable_segments:True`(기본 할당기는 조각화로 16 GB를 넘침, [train_t1024](../report/bench/2026_12_12_11_14_train_t1024.md) 2절)와 `pinned_max_round_threshold_mb:8`(8 MiB 넘는 고정 버퍼를 2의 거듭제곱으로 올려 잡지 않음, 호스트 메모리). 환경변수·`.env`가 이김. gate pass(`diag.gate run`)도 CUDA에서만 같은 기본값. Linux ROCm 호스트는 `expandable_segments` 금지, 켜면 진입점(`device.configure`)이 시작 오류로 거부([060-R9](../spec/2026_10_15_22_24_060-infra.md), [rocm_expandable](../report/investigation/2026_12_13_19_30_rocm_expandable.md)).
  - 본 학습 끝내기([050](../spec/2026_10_15_22_24_050-evaluation.md) 반 바퀴 종료 판정): `[train] total = 0`·`epochs = 2`(바퀴 상한)·`keep_half = true`. 반 바퀴 체크포인트(공용 `checkpoints/<run>/half/stage1-half<k>-ckpt-<U>`)마다 `diag.gate run --ckpt <그 체크포인트> --data half_round --out <O_k>` → 둘째부터 `diag.gate half-round --stage 1 --prev <O_k-1> --cur <O_k>`. 멈출 때: 캐시 `<URANIUM_CACHE_DIR>/checkpoints/<run>/STOP` → 마지막 체크포인트 S → 같은 설정에 `decay_start = S`·`decay_updates = ⌈한 바퀴 update × 0.05⌉`(한 바퀴 = ⌈학습 몫 step ÷ (레인 × T)⌉, `train.epoch_updates`; 둘 다 지문 밖) → STOP 지우고 `--total S + decay_updates`로 재개. 바퀴 상한 앞이면 S ≤ 상한 − decay_updates.
- 뺄 판 고정 목록(1·2단계·`imagine-compare train`): `[data] exclude`(기본 빈 값) = 판 단위 해시 목록 파일, 형식·경로 기준은 `[data] subset`과 같음. 목록 해시는 값이 있을 때만 설정 지문에 들어가고(다른 목록·목록 없이 재개 거부), 남은 판(DAgger 포함)의 맵 사전계산이 하나라도 없으면 시작 거부. 목록이 없어도 새 학습은 같은 검사로 거부(종료 코드 2, 맵 이름·판 수 출력), 목록 없이 시작한 학습의 재개는 맵 이름·판 수를 로그에 남기고 계속, `URANIUM_MAPS_DIR`가 없으면 재개도 거부(031). 관문(`diag.gate run`)도 거부하며, 빠진 판 수를 `--missing-maps <수>`로 정확히 적으면 진행(결과 `missing_maps`에 판 수·맵 이름, 게시된 shard에서 직접 센 수 2027-01-01: 반 바퀴 표본·검증 몫·고정 검증 목록 0, 시험 몫 전체 3). 단계 ② 짧은 비교는 `cells.toml` `[common] exclude`와 모든 칸 설정이 같은 값, 이미 뽑은 부분집합이 있으면 `exclude`를 넣고 다시 뽑기. 지금 목록: 공용 `datasets/replays/build/hashes/map_missing_exclude.txt`(43판, [기록](../report/plan/2026_12_15_03_01_stage2_short_cells_run.md)).
- 2단계 학습([041](../spec/2026_10_15_22_24_041-imitation-learning.md)): `python -m uranium train2 --run <id> --config <toml> (--init <1단계 체크포인트> | --target-from <전체 맵 끝 체크포인트> | --mix-from <대상 맵 끝 체크포인트> | --round-from <교사 섞기 바퀴 끝·직전 라운드 끝 체크포인트>) [--bins <1단계 bins.json>] [--log <jsonl>]`. 설정 `[stage2] world`(세계 모델·belief·복원 가중, 041-R36·R37) 필수, `[data] sources` = 단계 ② BC 출처(교사 출처 포함). `[stage2] teacher_sources`(교사 출처, 사람 BC 단계에서 빠짐)·`teacher_share`(교사 섞기 step 몫, 041-R26)·`mix_epochs`(기본 7, 041-R14)·`mix_lr_scale`(기본 0.1, 041-R3)·`race_share`(사람 몫 안 종족 비율 `cp4`(기본, Checkpoint 4 상대 비)·`natural`·`uniform`, 041-R26 축 ③). 본 실행(`--cell` 없음)은 `world`·`teacher_share`·`race_share`가 설정에 모두 적혀 있어야 시작(지문에 들어가 전체 맵 단계 시작 뒤 못 바꿈, K655). `imagine_rollout`(펼친 상태 상상 머리 손실, 041-R35 ②) `off`(기본) · `cut`(비교 프로그램과 같은 식, 기울기는 상상 머리까지만, 로그 `imagine_rollout`). 이 값·`teacher_sources`·상상 머리 크기도 지문에 들어가므로 전체 맵 단계 시작 전에 정함. `cut`은 구간 16(`URANIUM_TRAIN_GRAPH_SEGMENT`)에서만 비교 프로그램과 같은 값(구간 앞 step의 펼친 상태는 빠짐). `--init`은 `[net.heads] imagine_hidden`만 다르면 상상 머리만 `train.seed`로 새로 시작하고 나머지는 그대로 읽음(로그·메타 `init_from.new_imagine_head`, 체크포인트 optimizer 상태로 1단계에서 학습 안 된 머리임을 확인, 아니면 거부, 032-R28 ③). 전체 맵 단계는 `--init`으로 새 run, 대상 맵 단계는 그 끝 체크포인트에서 `--target-from`으로 다른 run(학습률 × `target_lr_scale`, `target_epochs` 바퀴, 041-R4), 교사 섞기는 대상 맵 끝 체크포인트에서 `--mix-from`으로 다른 run(교사 판 전부 + 사람 판 고정 seed 부분표본, 041-R34). 경계마다 새 AdamW + warmup(`[train] warmup`, 경계부터, 041-R3). 감쇠: 전체 맵 없음, 대상 맵은 한 바퀴 끝에 자동, `decay_start`는 단계 ② 모두 거부. 교사 섞기는 바퀴마다 새 AdamW + 그 바퀴 update 5% warmup + 바퀴 끝까지 cosine(기준값 × `mix_lr_scale` 기본 0.1: 3e-5 → 바퀴 마지막 update 3e-7, 톱니, K525), 어느 바퀴 끝에서 멈춰도 감쇠된 상태. `total`도 이어 세는 절대 update, 다음 단계 체크포인트를 앞 단계 시작에 주거나 앞 run과 같은 `--run`을 주면 거부, 출처는 체크포인트 메타 `target_from`·`mix_from`·`mix`(고른 몫·셈: 대상 맵 사람 판, BC 정답 있는 step, 묶음별 판 수). `train`·`train2` 모두 체크포인트마다 레이블 셈(버림·미룸·무효, 관측이 앞 창이라 버린 미룬 정답 `bc_obs_outside`, 048-R10 ⑧) 한 줄을 `--log`·stderr에. 반 바퀴 지점 체크포인트는 공용 드라이브 `checkpoints/<run>/half/`에 보관(041-R14, 061-R6), 짧은 비교 칸 설정은 `[train] keep_half = false`로 끔.
  - DAgger 라운드([041-R22](../spec/2026_10_15_22_24_041-imitation-learning.md) ④): `--round-from`으로 라운드마다 다른 run. 설정은 교사 섞기 설정 + `[stage2] dagger_shards`(라운드 1..R 자기 판 shard 폴더 누적 목록, 공용 드라이브 기준 상대 또는 절대 경로, 라운드 번호 R = 목록 길이, 직전 라운드 목록 + 새 폴더 하나)·`round_share`(교사 + 누적 DAgger step 몫, 041-R26 축 ②, 기본값 없음 = 필수). 라운드 1은 교사 섞기 바퀴 끝(바퀴 중간 거부), 라운드 R은 라운드 R−1 끝에서. 교사 섞기를 바퀴 끝에서 끝내기(K526): 로그 줄 `epoch_end`(그 바퀴 마지막 update, 교사 섞기·라운드만)를 보고 run 폴더 `STOP`으로 멈추고 `STOP`을 지운 뒤 같은 `--run`·같은 `--mix-from`·`--total <epoch_end>`로 다시 띄우면 그 바퀴 끝까지 돌고 체크포인트 + DONE. 그 체크포인트를 `--round-from`에. 이어 받을 체크포인트 update가 `--total`보다 크면 시작 거부(바퀴 중간 DONE 방지). 교사 열(`teacher.zst`)이나 메타 `teacher`가 없는 DAgger 판(재레이블 안 됨)이 목록에 있으면 라운드 시작 거부(041-R22 ②). 데이터 = 교사 출처 판 전부 + DAgger 목록 train 몫 전부 + 대상 맵 사람 판 고정 seed 부분표본(교사 섞기와 같은 셈), 길이 1바퀴(teacher-t2 승계), 학습률은 교사 섞기 한 바퀴와 같은 톱니(새 AdamW, 5% warmup, 3e-5 → 3e-7). 반 바퀴 보관 없음. 체크포인트 메타 `round`(R·목록·몫·파트 목록 `dagger_parts`(파트 이름·n·색인 sha256))·`round_from`·`mix`(`dagger_steps`·`dagger_games` 포함), 지문 = 기본 지문 + `round`: 다른 목록·몫·파트로 재개하면 거부. 라운드 키는 기본 지문에서 빠져 교사 섞기 체크포인트를 그대로 읽음.
- 상상 머리 크기 비교(041-R35 ②·③): `python -m uranium imagine-compare train --run <id> --config <toml> --init <1단계 체크포인트> [--bins <bins.json>]`(몸통 고정, 머리 6.5M·2.7M·15.0M·펼친 상태 손실 6.5M, 기본 길이 1,000만 step) → `imagine-compare eval --run <id-eval> --config <toml> --from <학습 끝 체크포인트> [--data half_round|val]` → `imagine-compare report --eval <eval 끝 체크포인트> [--out <json>]`(판정 표: 세 머리 중 행동 종류 NLL이 가장 좋은 것이 6.5M보다 잡음 폭 넘게 나으면 그 머리, 아니면 6.5M, 041-R35 ③. 잡음 폭 = eval이 판마다 모은 합으로 머리 − 6.5M 판 단위 짝 부트스트랩 95% 구간(한 판의 두 관점을 함께 뽑음), 두 번째 seed 머리 없음). 설정 `[data] sources` = 사람 BC 출처, `[compare] seed`, 칸 warmup은 `[train] warmup` 대신 ceil(칸 update × 5%)(041-R37, `[compare] warmup`으로 바꾸면 경고). 반 바퀴 보관 안 함.

| 키 | 내용 | CUDA 호스트 | Linux ROCm 호스트 |
|---|---|---|---|
| `URANIUM_LOC_ROWS` | 2단계 학습(`train2`) BC 손실의 위치 헤드를 위치를 쓰는 행만 계산: `off` = 모든 행(기준), `exact` = 쓰는 행만(`URANIUM_TRAIN_GRAPH=off`에서만, 아니면 시작 오류), `pow2` = 행 수를 2의 거듭제곱으로 올림(구간 그래프에서는 BC 행 상한의 1/4 이상, 기본안(미확정)). 1단계에서는 안 쓰임(메타 `off`). 실제 크기 속도·카드 메모리 미측정 | `off` | `off` |
| `URANIUM_LOC_OUT` | 위치 헤드 1×1 출력 | `conv` | `mulsum` |
| `URANIUM_BIAS_GRAD` | 거리 bias gather·표 gradient | `embedding` | `table_t` |
| `URANIUM_CONV_WGRAD` | stem·stride-2·64채널 이하 ResBlock conv 가중치 gradient | `vendor` | `bmm` |
| `URANIUM_LINEAR_WGRAD` | Linear 가중치 gradient(f32만) | `vendor` | `splitk` |
| `URANIUM_BIN_CE` | 세계 모델·belief 구간 CE: `fused` = 칸 수를 몇 개 묶음(최대 8)으로 채워 한 번에, `groups` = 칸 수 종류별 묶음(기준·끄는 설정). T 1,024·레인 4 학습 30 update 95.0 → 51.3 s, 최대 할당 같음([train_t1024](../report/bench/2026_12_12_11_14_train_t1024.md) 3절) | `fused` | `fused` |
| `URANIUM_ENTITY_ATTN` | 엔티티 attention 직접 작성 커널([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `fused` | `fused` |
| `URANIUM_INFER_GRAPH` | 추론 `act`를 CUDA/HIP graph로. `URANIUM_ENTITY_PACK=on`의 3~16행 묶음은 유닛 transformer와 코어만 eager, 지도 CNN·요약·머리는 graph 3개로([infer_speed_opt2](../report/bench/2026_12_28_20_50_infer_speed_opt2.md)) | `on` | `on` |
| `URANIUM_INFER_GRAPH_MAX_BATCH` | graph 최대 배치(넘으면 eager) | 제한 없음 | 제한 없음(추론 서버 메모리 상한 없음, [060-R3](../spec/2026_10_15_22_24_060-infra.md)) |
| `URANIUM_INFER_GRAPH_SHARE` | graph 입출력 버퍼를 모든 모양이 최대 모양 저장소 하나로 공유(같은 값) | `off`(GPU 비트 시험 뒤 켬) | `on`([infer_latency](../report/bench/2026_12_12_02_52_infer_latency.md) 7절) |
| `URANIUM_H2D` | 호스트→GPU 복사를 page-locked에서 비동기로(BC는 collate 스레드에서 준비) | 학습 `pinned` | `sync` |
| `URANIUM_CHANNELS_LAST` | 공간 인코더·위치 헤드 activation·conv 가중치 channels-last | 학습 `on` | `off` |
| `URANIUM_SPATIAL_BF16` | 관측 평면을 호스트에서 bf16으로(bf16 autocast만, 비트 동일) | 학습 `on` | `off`(f32) |
| `URANIUM_STEM_PAD` | stem conv 입력 채널을 8의 배수로 0 채움(같은 수식, cuDNN의 채널 채움 커널 제거). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | `off` |
| `URANIUM_BC_PAD_ENTITIES` | BC 학습 엔티티 패딩 단위(엔티티 상한 512의 약수; 평가·RL·추론은 설정값 그대로; CUDA에서 바꾸면 폭 종류가 늘어 torch.compile graph가 늘 수 있음, [041](../spec/2026_10_15_22_24_041-imitation-learning.md) 구현 메모) | 설정값(64) | 학습 `32` |
| `URANIUM_COMPILE` | BC forward torch.compile(Triton 필요); `reduce-overhead` = CUDA graph 재생 | 학습 `reduce-overhead` | `off` |
| `URANIUM_RL_COMPILE` | RL 학습기 forward·KL 참조 forward torch.compile(값은 `URANIUM_COMPILE`과 같음, Triton 필요). graph 모드(`reduce-overhead`)는 바깥 LSTM 모델의 실게임 RL에서 추론 서버를 오래 멈출 수 있어 권장하지 않음 | `off` | `off` |
| `URANIUM_TRAIN_COMPILE` | 1단계 학습(`train`) torch.compile: 코어 구간 16 step 한 그래프·imagine step·세계 모델 머리, 구간마다 Linear bf16 변환 공유. `off` = 기준 구현. T 1,024·레인 4 30 update(공급 호스트·`fused`와 함께) 54.2 → 27.4 s, 최대 할당 13.60 → 10.32 GiB([train_speed_opt1](../report/bench/2026_12_12_22_15_train_speed_opt1.md)). 첫 update 컴파일 약 +50~100 s(실측 첫 update 78.7 s). 값 `off`·`default`·`max-autotune-no-cudagraphs`(CUDA 그래프 모드는 구간 재계산과 충돌해 시작 거부). 1단계 학습 창 손실 구간 안에서만(RL 학습기·추론 제외) | 학습 `default`(`train` 진입점, 환경변수 없을 때, K485) | 학습 안 함 |
| `URANIUM_TRAIN_COMPILE_PARTS` | 위 compile 부분 고르기(`core,imagine,head` 중) | 셋 다 | - |
| `URANIUM_FEED_HOST` | 1단계 학습·gate pass 공급기 고정 버퍼를 update(창) 끝까지 쥐고 구간 칸만 GPU로 복사(GPU 공급 버퍼 없앰: 학습 1.49 GiB, 관측·손실 비트 동일) | 학습·gate `on`(`train`·`diag.gate run` 진입점, 환경변수 없을 때, K485) | gate `on`(`diag.gate run`, 환경변수 없을 때) |
| `URANIUM_GATE_FAST` | gate pass(`diag.gate run`) 같은 수식 빠른 경로: 모름 행동 세계 모델 머리는 사건 열만 계산, 인코더·EMA 목표 인코더는 행을 엔티티 수 순으로 32행 묶음마다 그 묶음 최대 엔티티 수로 채워 계산, EMA 목표는 구간마다 한 번만(`x`만), 시작점 belief 표본은 32개씩 한 번에(시작점별 난수 그대로), 롤아웃 코어 step은 기억 bank 중 쓰는 행만 제자리 갱신. `URANIUM_CORE_LOOP`·`URANIUM_ENTITY_PACK`·`URANIUM_SPATIAL_FUSE`가 켜져 있으면 관측 구간의 코어·인코더(EMA 목표 포함)도 그 커널로(ROCm 5.34 → 3.36 s/창, [infer_speed_opt2](../report/bench/2026_12_28_20_50_infer_speed_opt2.md)), 유닛 transformer를 이어 붙일 때는 128행 묶음. `off` = 기준 구현. 시간·메모리 [gate_speed](../report/bench/2026_12_13_07_18_gate_speed.md) | `on`(`diag.gate run`, 환경변수 없을 때) | `on`(같음) |
| `URANIUM_TRAIN_GRAPH` | 1단계·2단계 학습 구간 재계산 방식: `off` = torch checkpoint(기준), `manual` = 앞으로 구간 경계 상태만 두고 뒤로 구간 거꾸로 재계산, `on` = `manual`을 개체 수 모양별 CUDA 그래프로 재생(CUDA만, 그 밖은 `manual`). 구간 16·패딩 64 update 약 15.3 s(구간 8·패딩 32 18.1 s, 끔 26.7 s), 최악 모양 학습 프로세스 최대 약 13.6 GiB([train_cuda_graph](../report/bench/2026_12_13_19_05_train_cuda_graph.md)). 첫 그래프 update는 녹화로 수십~수백 s. 2단계(`train2`)도 같은 스위치: `manual`·`on`은 BC 행을 구간마다 정해진 크기(0·레인×구간의 절반·레인×구간·그 위는 레인×구간/8 단위)로 그 구간 첫 실제 BC 행을 가중 0으로 복사해 채움(같은 수식, 032-R19)이라 BC·상상·critic 손실도 그래프 안(실제 데이터 40창: 구간 16 BC 행 35~68, 64 이하 93.6%, 최대 68 → 그래프 모양은 엔티티 폭마다 보통 64·72 두 개), `off`는 채움 없이 정확한 크기(채움 전 기준 경로 그대로), BC 행 없는 구간은 머리를 돌리지 않고 BC 행 없는 창은 머리·상상 머리 기울기 없음(옛 동작). `train2` 진입점도 CUDA 기본 `on`(사용자 결정 2026-12-15)·패딩 `64`(코디네이터 기본안(미확정), 측정 조건과 같게)(단계 ② 최악 모양 메모리 미측정, update 33.4 → 17.6 s, [train_defaults_on](../report/bench/2026_12_15_19_17_train_defaults_on.md) 2절). 기울기 항 점검 update(`grad_terms_every`)는 그래프를 풀고 eager로 돈 뒤 다시 녹화 | 학습 `on`(`train`·`train2` 진입점, 환경변수 없을 때, K515·사용자 결정 2026-12-15) | 학습 안 함 |
| `URANIUM_TRAIN_GRAPH_SEGMENT` | 그래프 `on`일 때 재계산 구간(`16`·`8`, 설정 `segment`가 상한). 같은 수식·같은 분포(드롭아웃·표본 섞기 무작위 실현값은 다름, 설정 바꿔 재개하면 비트 일치 아님)·설정 지문 제외([041-R17](../spec/2026_10_15_22_24_041-imitation-learning.md)). 설정 바꿔 재개는 거부(실행 구간·패딩 검사). 큰 인코더 칸(enc4x512·enc6x512)은 `16`에서 기준(카드 전체 15.1 GiB 이하, K514) 넘음 → 칸 설정 `segment = 8` | `16`(K520) | - |
| `URANIUM_TRAIN_GRAPH_HOST_STATE` | 그래프 `on`일 때 구간 경계 상태를 앞·뒤 사이 pinned 호스트 메모리에 둠(같은 값, GPU 메모리 줄임). `off` = 장치 사본 | `on` | - |
| `URANIUM_TRAIN_PAD_ENTITIES` | 1단계·2단계 학습 구간 개체 수를 단위로 올림(`off`·16·32·64·128·512, 마스크로 같은 수식). 그래프 모양 수 제한(64 → 8개, 32 → 14개) | 학습 `64`(`train`·`train2` 진입점, 환경변수 없을 때, K520·`train2`는 코디네이터 기본안(미확정)) | 학습 안 함 |
| `URANIUM_TRAIN_PREFETCH` | 1단계·2단계 학습: 다음 창의 공급기 읽기·정답 계산(CPU 쪽)을 지금 update GPU 계산 동안 곁 스레드에서(창 내용·순서, 가중치·옵티마이저·위치 비트 동일(체크포인트 메타 known_invalid는 더 들어갈 수 있음), 장치 복사·지도 요약은 다음 update 시작 때). 바퀴 끝·단계 전환은 기존 경로. `off` = 기준. 스위치 바꿔 재개 가능 | `off`(측정: 효과 잡음 수준, train_defaults_on 3절, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2.3절) | 학습 안 함 |
| `URANIUM_TRAIN_EMA_GROUP` | 1단계·2단계 학습·gate pass의 EMA 목표 인코더: 유닛 transformer·묶음 풀만 구간 행을 개체 수 순으로 `16`·`32`행씩 묶어 묶음 최대 개체 수까지 계산, 임베딩·지도 CNN·스칼라·요약은 구간 전체 한 번(패딩 개체 마스크, 같은 수식, 행 묶음이 달라 f32 반올림 차). 개체 수는 호스트 행 정보(동기화 없음). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `32`, 그 밖 `off`(켬 16.309 → 16.023 s, −1.8%, [train_speed_opt2](../report/bench/2026_12_23_10_31_train_speed_opt2.md) 3절) | `off` |
| `URANIUM_TRAIN_WGRAD_BATCH` | 1단계·2단계 학습 코어 순차 루프(GRU·느린 기억 쓰기 `new_token`·읽기·입력 Linear): step마다 dX만 계산하고 구간 끝에 Linear마다 `dW = dYᵀX`·`db = ΣdY` 한 번(같은 수식, 합 순서·반올림 위치만 다름). compile·구간 그래프 안에서 동작. 묶음 버퍼 레인 4·구간 16 약 14~16 MB(bf16). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(16.300 → 15.463 s, −5.1%, [train_speed_opt2](../report/bench/2026_12_23_10_31_train_speed_opt2.md) 3절) | 학습 안 함 |
| `URANIUM_BELIEF_SELECT` | belief 출력층 열 모으기(토큰별 가중치·편향 열, 로짓 열)를 `index_select`로: 역전파가 패딩 열(0번 열 반복)을 정렬·직렬 누적하지 않고 기울기에 더함. 앞 값 같음, 패딩 열 기울기는 0이라 기울기 값도 같음. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(15.158 → 14.829 s, −2.2%, [train_speed_opt2](../report/bench/2026_12_23_10_31_train_speed_opt2.md) 3절) | `off` |
| `URANIUM_BELIEF_LOOP` | belief 표본 생성 토큰 루프 전체를 직접 쓴 커널 `belief_loop`(CUDA·HIP 한 소스, f32, 기울기 없음)로: `fused` = 커널, `torch` = 기준 구현. 난수 호출 순서·횟수 같음. 조건 토큰 1개의 교차 어텐션은 가중치가 항상 1이라 한 번만 계산(같은 수식). 학습 기준 구현은 bf16이라 CUDA에서는 반올림 차로 뽑는 칸이 드물게 다를 수 있음(032-R19 ②). 스위치 바꿔 재개 가능. 지원: 폭 512·head 8(S·M), 토큰 64개·토큰당 값 16개까지, 조건 `cross`·`prepend`. 그 밖은 경고 뒤 기준 구현, 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)). CUDA 기본은 1단계 학습·추론 서버·관문 `fused`, 2단계 학습 `torch`([infer_speed_opt2](../report/bench/2026_12_28_20_50_infer_speed_opt2.md)) | 1단계 학습·추론 서버·관문 `fused`, 2단계 학습 `torch`(학습 최종 조합에서 끄면 +0.15 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | `fused` |
| `URANIUM_SELECT_LOOP` | 행동 하나 추론(`act`)의 유닛 선택 반복 12번 전체를 직접 쓴 커널 `select_loop`(CUDA·HIP 한 소스, f32, 기울기 없음)로: `fused` = 커널, `torch` = 기준 구현. 난수 호출 순서·횟수 같음. bf16(CUDA)에서는 기준 구현이 선택 로짓을 bf16으로 반올림해, 드물게 다른 유닛을 고를 수 있음(032-R19 ②). 학습·gate 경로는 항상 기준 구현. 지원: 선택 key 폭 64, 정규화 없는 선택 GRU, 유닛 2,047개까지. 그 밖은 기준 구현(모델 모양이 다르면 경고), 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)). CUDA 기본은 추론 서버만 `fused`([infer_speed_opt2](../report/bench/2026_12_28_20_50_infer_speed_opt2.md)) | `torch`, 추론 서버 `fused` | `fused` |
| `URANIUM_ENTITY_PACK` | 에이전트 서버 추론과 빠른 관문(`URANIUM_GATE_FAST=on`)의 유닛 transformer를 패딩 빼고 실제 유닛만 이어 붙여 계산(직접 쓴 커널 `attn_pack`, CUDA·HIP 한 소스, 기울기 없음, 같은 수식): `on` / `off` = 패딩 포함 기준 구현. 묶음 3행 이상은 유닛 transformer만 eager(이어 붙인 길이가 매번 다름), 행 수는 그래프와 같이 2의 거듭제곱으로 채움. HIP(레인 32)·f32·폭 384에서는 더 빠른 경로(q·k·v 한 번에 곱, 전치 가중치 사본 약 27 MiB)를 자동으로 씀. 1·2행은 HIP(레인 32)·f32·폭 384일 때 그래프 안에서 폭 전체 크기로 돌고 유닛 수는 GPU에서 셈, 그 밖은 원래 경로. 지원하지 않는 모양은 경고 뒤 기준 구현, 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `off` | `on` |
| `URANIUM_CORE_LOOP` | 행동 하나 추론(`act`)의 코어 한 단계(느린 기억 읽기·입력 층·GRU·새 토큰 쓰기)를 직접 쓴 커널 `core_loop`(CUDA·HIP 한 소스, f32, 기울기 없음)로: `fused` = 커널, `torch` = 기준 구현. 같은 수식. 이번에 토큰을 쓸 행(8관측마다)만 새 토큰 계산(그래프는 읽기까지, 쓰기는 재생 뒤). 빠른 관문(`URANIUM_GATE_FAST=on`)의 관측 구간도 이 커널, 학습과 관문 롤아웃은 항상 기준 구현. 지원: `dreamer` GRU, 기억 1층 이상, head 폭 64·head 수 4의 배수, 토큰 32의 배수·128개까지, 층 입력 256의 배수·출력 32의 배수. 그 밖은 경고 뒤 기준 구현, 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `fused`(act 배치 1 4.71 → 3.40, 16 11.70 → 9.48 ms, [infer_speed_opt](../report/bench/2026_12_23_12_54_infer_speed_opt.md) 14절) | `fused` |
| `URANIUM_SMALL_LINEAR` | 에이전트 서버 추론 모델의 큰 선형층(가중치 131,072개 이상, 출력 32의 배수)을 16행 이하일 때(입력이 256의 배수가 아니고 출력이 512보다 크면 2행 이하) 직접 쓴 커널(`core_loop`의 `dense`, CUDA·HIP 한 소스, 기울기 없음, 같은 수식)로: `fused` = 커널, `torch` = 기준 구현. f32만(bf16은 경고 뒤 기준 구현). 학습·gate 모델은 그대로. 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `torch` | `fused` |
| `URANIUM_SPATIAL_FUSE` | 에이전트 서버 추론 모델의 지도 CNN에서 입력 만들기(유닛 벡터 칸별 평균 + 지도 채널 이어 붙이기)와 group norm + relu, 위치 헤드의 relu + 채널 이어 붙이기와 relu + 마지막 1x1 합성곱을 직접 쓴 커널(`spatial_fuse`, CUDA·HIP 한 소스, 기울기 없음, 같은 수식)로, 나머지 합성곱은 PyTorch 그대로: `fused` = 커널, `torch` = 기준 구현. f32만(bf16·지원하지 않는 모양은 경고 뒤 기준 구현). 빠른 관문(`URANIUM_GATE_FAST=on`)은 관측 인코더의 지도 CNN만 커널로, 학습 모델은 그대로. 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `torch` | `fused` |
| `URANIUM_BYPASS_FUSE` | 에이전트 서버 추론 모델의 유닛 bypass attention(헤드 앞, 상태 하나가 유닛 전부를 읽는 부분)을 직접 쓴 커널(`bypass_fuse`, CUDA·HIP 한 소스, 기울기 없음)로: `fused` = 커널, `torch` = 기준 구현. 같은 수식이지만 곱 순서가 다름(유닛마다 key·value를 만들지 않고 query와 합에 가중치를 곱함), 차이는 f32 반올림. f32만(bf16·지원하지 않는 모양은 경고 뒤 기준 구현). 학습·gate 모델은 그대로. 빌드·로드 실패는 시작 오류([060-R1](../spec/2026_10_15_22_24_060-infra.md)) | `torch` | `fused` |
| `URANIUM_TRAIN_COMPILE_ENCODER` | 1단계·2단계 학습 구간 안 인코더(지도 CNN·유닛 transformer·요약)도 `torch.compile`(`URANIUM_TRAIN_COMPILE` 켬, `URANIUM_TRAIN_PAD_ENTITIES` 켬일 때만, 구간 수동 재계산 경로(그래프 `on`·`manual`)만, 정적 모양: 패딩 개체 수마다 그래프 하나, 엔티티 attention 직접 커널은 custom op 그대로). EMA 목표 인코더·기울기 항 점검·그래프 `off`는 eager. 같은 수식(융합으로 반올림 위치, 드롭아웃 난수 표본만 다름, 분포 같음). 메타 `URANIUM_TRAIN_COMPILE_PARTS`에 `encoder`(패딩 켬일 때만). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(14.825 → 12.879 s, −13.1%, 켠 직후 compile update 최대 예약 14.33 GiB, [train_speed_opt2](../report/bench/2026_12_23_10_31_train_speed_opt2.md) 3·5절) | 학습 안 함 |
| `URANIUM_TRAIN_STATE_FORWARD` | 1단계·2단계 학습 구간 수동 재계산 경로(그래프 `on`·`manual`)의 앞 계산에서 인코더·코어만 돌려 구간 경계 상태만 구함. 손실·머리·belief 표본(`belief_mix`)은 뒤로 갈 때 재계산에서 한 번만, 손실 값도 거기서 모음(구간 앞 순서로 더함). 난수: 그래프는 건너뛴 만큼 생성기 위치를 옮기고(재계산 소비량과 다르면 오류), `manual`은 표본만 앞에서 뽑아 재계산에 씀 → 같은 난수. 유한하지 않은 손실이면 역전파 뒤에 그 update를 건너뜀(가중치·상태는 기준과 같음). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(켬 15.80 → 13.64 s, −13.6%, 최대 예약 12.96 → 11.22 GiB, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_COMPILE_EMA` | 학습 EMA 목표 인코더의 묶음 경로(`URANIUM_TRAIN_EMA_GROUP` 켬)도 `torch.compile`(`URANIUM_TRAIN_COMPILE`·`URANIUM_TRAIN_PAD_ENTITIES` 켬, CUDA일 때만). 정적 모양: 묶음 폭을 32 단위로 올림, 구간 행 수가 묶음 크기로 나누어떨어지지 않으면 마지막 묶음은 모양이 하나 더 생김. 같은 수식(융합·묶음 폭으로 반올림 위치만 다름), 난수 없음. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(켬 13.63 → 13.07 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_BF16_WEIGHTS` | 학습 구간 그래프(`on`)에서 Linear·Conv2d·belief 출력층 가중치의 bf16 사본을 update마다 한 번 만들어 모든 구간이 씀(기준은 구간마다 f32→bf16 변환). 기울기는 bf16 사본에 모아 구간마다 f32에 더함. 구간 안에서 여러 번 쓰는 가중치(행동 임베딩, belief 편향, 개체 수 묶음 켬의 유닛 transformer)는 사본에서 뺌, 구간 안에서 여러 번 쓰는 코어·상상 머리 가중치의 기울기는 bf16으로 더해짐(정밀도 [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 3절). bf16 autocast가 아니면 오류. 사본 메모리 = 학습 파라미터 × 2바이트. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(켬 13.07 → 12.36 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2·3절) | 학습 안 함 |
| `URANIUM_TRAIN_WGRAD_SEGMENTS` | 학습 구간 그래프(`on`)에서 코어(상상 step 포함)·세계 모델 머리 Linear의 입력과 출력 기울기를 버퍼에 모으고 구간 `1`·`2`·`4`·`8`·`16`개마다 `dW = dYᵀX`·`db = ΣdY` 한 번(같은 수식, 합 순서·반올림 위치만 다름). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `4`, 그 밖 `off`(켬 12.36 → 11.49 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_KEEP_LINEAR` | 학습 구간 그래프(`on`)에서 앞 계산의 코어 순차 루프 Linear 출력을 구간마다 GPU에 보관하고 재계산에서 행렬곱 대신 씀(값 비트 같음, 역전파 식 같음). `URANIUM_TRAIN_STATE_FORWARD` 켬과 `URANIUM_TRAIN_WGRAD_BATCH`·`URANIUM_TRAIN_WGRAD_SEGMENTS` 중 하나 켬 필요(아니면 오류). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(최종 조합에서 끄면 +0.47 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_ENTITY_SPLIT` | 학습 구간 재계산 경로 인코더의 유닛 transformer를 개체 수 순으로 나눈 행 묶음 `2`·`4`개로 계산, 묶음마다 최대 개체 수(64 단위)까지만 패딩(같은 수식, 드롭아웃 마스크는 전체 모양으로 먼저 뽑아 같음, 행 묶음이 달라 반올림 위치만 다름). `URANIUM_TRAIN_PAD_ENTITIES` 켬에서 뜻이 있음. 폭 조합마다 그래프 하나. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `2`, 그 밖 `off`(최종 조합에서 끄면 +0.37 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_SPLIT_FLOOR` | `URANIUM_TRAIN_ENTITY_SPLIT`의 좁은 행 묶음 폭을 최소 `192`로 올림(전체 폭이 192보다 클 때만, 전체 폭·계산 경로 그대로). 구간 그래프 모양 수를 줄여 카드 메모리 절약(본 학습 1~6,800에서 26 → 21모양, [근거](../report/experiment/2026_12_23_10_26_stage1_main.md)). 같은 수식·같은 드롭아웃 마스크, 덧댐만 늘어 반올림 위치만 다름. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `192`, 그 밖 `off` | 학습 안 함 |
| `URANIUM_TRAIN_COPY_AHEAD` | 학습 구간 그래프(`on`)에서 다음 구간 입력과 경계 상태의 호스트↔GPU 복사를 지금 그래프가 도는 동안 별도 복사 스트림에서(값 비트 같음, CPU가 한 구간보다 더 앞서가지 않게 기다려 구간 두 개치 안팎 GPU 메모리 추가). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(최종 조합에서 끄면 +0.32 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_ATTN_TC` | 학습 엔티티 attention(`URANIUM_ENTITY_ATTN=fused`, bf16, CUDA sm80+)을 tensor core 커널 `attn_bias_tc`로([060-R1](../spec/2026_10_15_22_24_060-infra.md) 학습 전용). 확률·점수 기울기는 bf16 두 조각(hi+lo)으로 나눠 곱해 fp32 커널과 거의 같은 값. 결정적(원자 연산 없음). 학습 프로세스 안의 bf16 계산(EMA 목표 인코더 포함)에 모두 쓰임. 다른 dtype·추론 전용 프로세스·ROCm은 fp32 커널. 시작 검사에서 정해 메타 `URANIUM_ATTN_TC`에 기록. 스위치 바꿔 재개 가능. `off` = 기준(fp32 커널) | 1단계 학습 `on`, 그 밖 `off`(최종 조합에서 끄면 +0.17 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_BELIEF_TC` | 학습 belief 표본 생성(`URANIUM_BELIEF_LOOP=fused`, CUDA sm80+)의 선형 곱을 bf16 tensor core로. 가중치·선형 입력은 학습 기준 구현(autocast)과 같은 bf16, 누적·편향·정규화·어텐션은 f32. 난수 호출 순서·횟수 같음, 결정적. 반올림 차로 뽑는 칸이 드물게 다를 수 있음(032-R19 ②). 추론 전용 프로세스·ROCm은 f32 곱. 시작 검사에서 정해 메타 `URANIUM_BELIEF_TC`에 기록. 스위치 바꿔 재개 가능. `off` = 기준(f32 곱) | 1단계 학습 `on`, 그 밖 `off`(켬 10.14 → 10.04 s, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 2절) | 학습 안 함 |
| `URANIUM_TRAIN_ASYNC_PUSH` | 학습 세션(1단계·2단계·imagine 비교) 주기 체크포인트 push(공용 드라이브 쓰기·다시 읽기·rename·`LATEST`)를 곁 스레드에서, 학습은 계속(061-R4 ④). 저장·봉인은 학습 스레드. 다음 체크포인트·종료·양보·잠금 해제 전 앞 push 끝 대기, push 오류는 학습 스레드로. push 중 죽으면 061-R11-5 미push 복구. `off` = 기준. 체크포인트당 64.5 s 절약([train_defaults_on](../report/bench/2026_12_15_19_17_train_defaults_on.md) 1절) | `on`(사용자 결정 2026-12-15; 메타 `kernels` 기록은 CUDA 학습 진입점만) | 학습 안 함 |
| `URANIUM_TRAIN_BELIEF_BATCH` | 학습 구간 그래프(`on`)에서 belief 표본을 구간마다가 아니라 구간 `4`·`8`·`16`개 묶음으로 앞 계산 뒤 한 번에(난수·식 같음, 묶음 크기가 달라 반올림 위치만 다름). `URANIUM_TRAIN_STATE_FORWARD` 켬 필요. `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `4`, 그 밖 `off`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_DROP_MASK` | 학습 인코더 드롭아웃 마스크를 직접 쓴 커널 `drop_mask`로: `fused` = 필요한 행·칸만 한 번에(PyTorch와 같은 난수, 마스크 비트 같음), `torch` = 기준 구현. CUDA 학습 전용, ROCm은 `torch` | 1단계 학습 `fused`, 그 밖 `torch`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_FEED_MAP` | 공급기 지도 비트·위치 마스크 펼치기를 직접 쓴 커널 `feed_map`로: `fused` = 커널(비트 같음), `torch` = 기준 구현. CUDA·HIP 한 소스 | 1단계 학습 `fused`, 그 밖 `torch`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | `torch` |
| `URANIUM_TRAIN_MAP_SUMMARY` | 좌우·상하 뒤집은 판의 지도 요약 정답 계산 위치: `host` = C++ 스레드(비트 같음), `device` = 기준(GPU 계산 뒤 되읽기). `URANIUM_FEED_HOST` 또는 `URANIUM_TRAIN_PREFETCH` 켬에서 동작, 아니면 `device` | 1단계 학습 `host`, 그 밖 `device`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_TRAIN_POS_GATHER` | 느린 기억 읽기의 상대 위치 표 색인을 기억 가중치 더하기로 바꿔 역전파의 정렬·누적을 없앰(같은 수식, 합 순서만 다름). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_TRAIN_EMA_SPAN` | `URANIUM_TRAIN_EMA_GROUP`의 행 묶음을 구간 `2`·`4`·`8`개에 걸쳐 개체 수 순으로 정렬(같은 수식, 패딩만 줄어 반올림 위치만 다름). `off` = 기준(구간마다). 스위치 바꿔 재개 가능 | 1단계 학습 `4`, 그 밖 `off`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_TRAIN_TERMS_ONCE` | 기울기 항 점검(`grad_terms_every`)을 앞 계산 한 번 뒤 항마다 구간을 다시 계산해 역전파로, 구간 그래프를 버리지 않음(같은 정의). `off` = 기준(항마다 앞 계산). 스위치 바꿔 재개 가능 | `off`(측정 전) | 학습 안 함 |
| `URANIUM_TRAIN_WRITE_ROWS` | 학습 코어의 느린 기억 쓰기 Linear를 쓰는 레인 행만 계산하는 직접 쓴 커널 `write_rows`로(CUDA 학습 전용, 같은 수식, 안 쓰는 행은 결과에 안 들어감). `URANIUM_TRAIN_WGRAD_BATCH` 켬 필요(구간 그래프 `on`이면 `URANIUM_TRAIN_WGRAD_SEGMENTS` 켬도 됨). `off` = 기준. 스위치 바꿔 재개 가능 | 1단계 학습 `on`, 그 밖 `off`(4차 묶음, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절) | 학습 안 함 |
| `URANIUM_TRAIN_GRAPH_TRIM` | 컴파일한 EMA 목표 인코더가 시작·재개 뒤 처음 보는 모양(행 수 × 개체 폭)을 계산한 묶음 직후 `gc.collect()`. 새 모양이나 새 학습 구간 그래프가 있던 update 끝에 `gc.collect()`와 `torch.cuda.empty_cache()`. 둘 다 없으면 정리·반환 없음. 학습 로그(`--log`)의 `graph_trim`: `graphs`(만든 그래프 수), `spans`(묶음마다 `new` = `part`·`rows`·`width`·첫 계산 시간 `s`(compile 포함), `alloc_before_gib`·`alloc_after_gib`·`gc_s`), update 끝의 `alloc_before_gib`·`alloc_after_gib`·`gc_s`·`reserved_before_gib`·`reserved_after_gib`·`s`. 묶음 직후 몫은 `update_s`에 들어가고 update 끝 몫은 안 들어감. CUDA에서는 매 update `end_alloc_gib`도 기록. 계산식·난수·순서 그대로. `off` = 기준. 스위치 바꿔 재개 가능 | `off`(GPU 확인 통과 아님(12-30), 1단계 본학습은 사용자 결정 K645로 켬, [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 10절) | 학습 안 함 |
| `URANIUM_TRITON_BINARY_ONLY` | `torch.compile` 커널을 올릴 때 Triton 소스·중간 텍스트(source·ttir·ttgir·llir·ptx·amdgcn)를 호스트 메모리에 두지 않고 실행 파일과 메타만 읽음(커널·컴파일 캐시 같음). `off` = 기준. 스위치 바꿔 재개 가능 | `on` | `on` |
| `URANIUM_RL_CHANNELS_LAST` | RL 학습기·KL 참조 모델만 channels-last + stem 채움(추론 서버 모델은 그대로) | `off` | `off` |
| `URANIUM_ADAM`, `URANIUM_COMPILE_DYNAMIC`, `URANIUM_COMPILE_RNG` | 기본값 유지(`COMPILE_DYNAMIC=on`은 재컴파일 못 없앰) | - | - |

- 장비별 기본값 다시 고르기(모델 구조 변경 뒤 등): `python -m uranium bench bc --groups 1 --updates 12`를 스위치 값만 바꿔 비교, 손실 동등성은 `bench loss`(30 update).
- 직접 작성 커널: 첫 사용 때 빌드해 `URANIUM_KERNEL_DIR`(기본 `~/.cache/uranium/kernels`). Windows는 `cl`이 PATH에 없으면 최신 Visual Studio vcvars64를 불러옴. 콘솔 코드 페이지(65001·949)와 무관하게 로드(로드 동안 torch 컴파일러 ABI 검사 끔).
- 커널 시작 검사([060-R1](../spec/2026_10_15_22_24_060-infra.md) ⑤~⑧): GPU 진입점(1단계 학습 `train`·BC·RL·추론 서버·`serve`·SC:R·`bc-eval`·증류·진단·측정·벤치)은 모델을 만든(불러온) 직후 커널을 불러 본다. `URANIUM_ENTITY_ATTN=fused`(백엔드 기본값 포함)인데 빌드·로드가 실패하면 시작 오류(`[kernels] attn_bias: ... did not build or load`). 컴파일러(MSVC·nvcc·hipcc)가 없는 GPU 호스트나 일부러 기준 구현을 쓸 때는 `.env`에 `URANIUM_ENTITY_ATTN=torch`. 1단계 학습(`train`)은 `attn_bias_tc`·`belief_loop`·`drop_mask`·`feed_map`·`write_rows`도 기본으로 빌드하고 실패하면 시작 오류(끄는 값: `URANIUM_ATTN_TC=off`, `URANIUM_BELIEF_LOOP`·`URANIUM_DROP_MASK`·`URANIUM_FEED_MAP`=`torch`, `URANIUM_TRAIN_WRITE_ROWS=off`). Windows CUDA 호스트는 추론 서버가 `core_loop`·`select_loop`, 관문이 `core_loop`·`belief_loop`도 기본으로 빌드하고 실패하면 시작 오류(기준 구현은 `URANIUM_CORE_LOOP`·`URANIUM_SELECT_LOOP`·`URANIUM_BELIEF_LOOP`=`torch`). 커널 스위치를 켠 채 관문이 코어·인코더 커널을 쓰기 전(2026-12-28 이전 코드)에 멈춘 관문 실행은 구현 목록이 달라 재개 거부, 그 코드로 끝까지 돌림. 이 기본값이 없던 때 멈춘 CUDA 관문 실행은 `.env`에 `URANIUM_CORE_LOOP=`·`URANIUM_BELIEF_LOOP=`·`URANIUM_SELECT_LOOP=`(빈 값)를 두고 재개, 끝나면 지움(추론 서버 커널과 1단계 학습의 `belief_loop`·belief 묶음 기본값도 꺼짐. PowerShell 5.1의 `$env:...=''`는 변수를 지워 안 됨). Linux ROCm 호스트는 추론 커널 여섯도 기본 켬: 추론 서버는 `select_loop`·`attn_pack`·`core_loop`·`spatial_fuse`·`bypass_fuse`(`URANIUM_ENTITY_PACK=on`은 `core_loop`도 필요), 관문(`diag.gate run`)은 `belief_loop`도 빌드하고 실패하면 시작 오류(첫 시작은 빌드로 커널마다 약 50초 더 걸림, bc250 어림값). 이때 기준 구현은 일곱 스위치 모두 끔(`URANIUM_BELIEF_LOOP`·`URANIUM_SELECT_LOOP`·`URANIUM_CORE_LOOP`·`URANIUM_SMALL_LINEAR`·`URANIUM_SPATIAL_FUSE`·`URANIUM_BYPASS_FUSE`=`torch`, `URANIUM_ENTITY_PACK=off`). 이 기본값이 없던 때 멈춘 관문 실행은 구현 목록이 달라 재개 거부: 그때 없던 스위치(처음 다섯 이전이면 일곱 모두, 다섯만 있던 때면 `URANIUM_SPATIAL_FUSE`·`URANIUM_BYPASS_FUSE`, 여섯이면 `URANIUM_BYPASS_FUSE`만)를 빈 값(`URANIUM_BELIEF_LOOP=` 식)으로 두면 옛 목록 그대로 재개. 모델 모양이 커널 밖(head 폭 ≠ 32, bias 표 행 > 64)이면 경고 한 줄 뒤 기준 구현. 체크포인트 메타 `kernels`에는 실제 쓴 구현(`URANIUM_ENTITY_ATTN=fused|torch`)을 쓰고, 설정값과 다르면 `requested:URANIUM_ENTITY_ATTN=<설정값>`을 덧붙임. `bench bc` JSON 그룹의 `kernels`도 같은 형식.

### 단계 ① 짧은 비교 ([실행 표](../report/plan/2026_12_13_02_20_stage1_short_compare_run.md))
- 칸 설정 `config/compare/<칸>.toml`, 칸 목록·조건 `config/compare/cells.toml`. `python -m uranium compare check`: 칸 설정 규칙 검사(길이·warmup·감쇠·중간 체크포인트·부분집합·한 칸 한 축).
- 부분집합(한 번): `python -m uranium compare subset --steps <N> --seed <S> --out datasets/replays/build/hashes/compare_subset.txt`(학습 몫, 출처별 step 비례). 학습 설정 `[data] subset`(공용 루트 기준 경로).
- 검증 부분집합(한 번): `... compare subset --share val --steps 4000000 --seed 20261213 --out datasets/replays/build/hashes/compare_val_subset.txt`(검증 몫만, 판 단위, 출력 `data` = `val-list:` 태그). `cells.toml` `common.val_list`가 이 목록.
- 검증: `python -m uranium.diag.gate run --ckpt <ckpt> --val-list <공용 루트>/datasets/replays/build/hashes/compare_val_subset.txt [--latent] [--cond sample] [--starts <R>/starts_val.jsonl] --out <R>/<칸>/gate_end`(`--latent` = x 예측 손실, `--cond sample` = belief 표본 조건 세계 모델 손실, `--starts` = ①-9 표본 품질, 시작점은 `gate starts --val-list`로 같은 목록에서, 파일에 목록 태그 기록·목록이 다르면 `gate run` 거부, 레인 8·T 256 = 기본값이고 칸마다 바꾸지 않음, [gate_speed](../report/bench/2026_12_13_07_18_gate_speed.md) 10절). 판정 도구가 gate 기록(`common.val_list` 목록 태그·조건·update)을 확인, `--data val` 전체·`--list`는 거부. 목록 파일 위치 기준은 공용 루트(`--data-root`로 바꿈).
- 중간 멈춤 `compare mid --base <R>/<기준선>/gate_mid --cell <R>/<칸>/gate_mid [--repro <R>/base_rt/gate_repro <R>/base/gate_repro]`(기준선 = `base`, `ref` 있는 칸은 그 대조 칸 `base_corenorm`), 판정 표 `compare table --root <R>`, 재개 시험 `compare resume`(손실 곡선 평균 차·최대 차와 가중치 상대 차 보고만, 판단은 사용자), 조합 설정 `compare combine --table <json> --out <R>/combo/config.toml`(기준 설정은 표에서: 대조 칸 있으면 `base_corenorm`, 없으면 `base`). 기준 칸은 `base` 하나, seed 재실행 없음. 코어 정규화 칸(`mix50`·`mix25`·`belief_prepend`)은 대조 칸 `base_corenorm`(axis `control`, 같은 gate pass 필요) 대비 판정, `when = "dropped"` 칸은 표에 '뺌'만([032-R37](../spec/2026_10_15_22_24_032-model-architecture.md) ⑥). 판정 문턱 = max(잡음 폭, 재현 차): 잡음 폭 = 같은 검증 판의 판 단위 짝 부트스트랩 95% 구간(050 "잡음 폭"), 재현 차 = 기준 설정·seed 재현 run `base_rt`(`common.repro_update`)와 기준의 같은 update gate pass(`gate_repro`, `--latent`) 값 차, 없으면 부트스트랩만. 명시 정답 손실 판정은 승패 항 뺀 값. 남은 칸은 기울기 항 점검 끔(칸 설정 `grad_terms_every = 0`, 설정 지문 밖).

### 단계 ② 짧은 비교 ([041-R37](../spec/2026_10_15_22_24_041-imitation-learning.md))
- 칸 설정 `config/compare2/<칸>.toml`, 칸 목록·조건 `config/compare2/cells.toml`(종류 `bc` 가중 칸·`mix` 비율 칸·`round` 축 ② 칸). `python -m uranium compare2 check`: 길이·warmup·감쇠 없음·종류별 부분집합·출처·한 칸 한 항목. 가중 칸 판정 전에는 `mix`·`round` 칸이 대기: 가중 칸 승자의 `[stage2] world`를 `cells.toml` `[common] mix_world`와 모든 `mix`·`round` 칸 설정 `[stage2] world`에 적은 뒤 학습(다르면 `check`·`table` 거부). `[net]`·`[train] belief`·`recon`·`belief_mix`는 단계 ① 끝 체크포인트와 같게(`--init`이 확인). `[train] g_grad_cut`·`mem_grad_clip`은 단계 ①과 같은 16·0.001(사용자 결정 K647), 체크포인트와 다르면 시작·재개 때 경고만.
- 목록(한 번, 공용 `datasets/replays/build/hashes/`): `python -m uranium compare2 subset --kind bc --seed <S> --out .../compare2_bc_subset_x43.txt`(사람 BC 출처 학습 몫, 칸 한 번 분량), `--kind mix ... compare2_mix_subset_x43.txt`(`_x43` = 뺄 판 43개 제외 뒤 다시 뽑은 것, 이미 있는 이름이면 거부)(교사 판 전부 + 대상 맵 사람 판, 크기는 모든 `mix` 칸의 종족 묶음이 모자라지 않게 5%씩 늘려 자동, `--steps` 거부, 사람 판을 다 써도 모자라면 오류), `--kind val ... compare2_val_subset.txt`(BC 출처 검증 몫 400만 step, 출력 `data` = `val-list:` 태그).
- 반 바퀴 BC 표본(한 번): `python -m uranium.shard.split half-round --bc [--root <공용 루트>] <폴더…> --sources <BC 출처…>`(출처 목록은 폴더 뒤 맨 끝, 앞에 두면 폴더까지 출처로 읽힘) → `half_round_bc_units.txt`(+ `.json` 기록). 단계 ② 반 바퀴 판정은 `gate run --policy --data half_round_bc` 두 개로 `gate half-round --stage 2`.
- 칸 학습: `python -m uranium train2 --run <id> --config config/compare2/<칸>.toml --init <단계 ① 끝> --cell <종류> --log <R>/<칸>/train.jsonl`(학습률 warmup 뒤 고정, 단계 배율·톱니·바퀴 상한·반 바퀴 보관 없음, `[train] total`에서 끝). 칸 체크포인트는 다른 단계로 이어 가지 않음(`--target-from` 등 거부).
- 검증: 단계 ① 끝 `gate run --ckpt <단계 ① 끝> --val-list <S>/.../compare2_val_subset.txt --out <R>/stage1/gate_end`, 칸 `gate run --ckpt <칸 끝> --policy --val-list ... --out <R>/<칸>/gate_end`(레인·T 모든 pass 같게). 판정 표 `compare2 table --root <R>`(BC 검증 NLL 최저 + 세계 모델·belief 단계 ① 끝 대비 유지, 판 단위 짝 부트스트랩), 조합 설정 `compare2 combine --table <json> --out <R>/combo/config.toml`.

### 호스트 메모리 설정 (`.env`)
- CUDA 호스트(RAM을 평소 작업과 나눠 씀): `URANIUM_BC_MICRO_LANES=2`, `URANIUM_BC_PREFETCH=1`, `URANIUM_BC_PACK_BATCH=1`, `URANIUM_BC_FILE_AHEAD=2`.
- Linux ROCm 호스트(GPU와 RAM 공유): 아래. 결과 값을 바꾸지 않으므로 장비 사이 재개에 영향 없음. 근거 [m6_core_ablation_pt](../report/experiment/2026_10_24_21_29_m6_core_ablation_pt.md) 4절, [pytorch_opt](../report/bench/2026_10_24_07_03_pytorch_opt.md).
```bash
URANIUM_BC_PREFETCH=2                    # 041-R16 미리 읽기 깊이 (데이터 대기 0)
URANIUM_BC_ENTITY_CHUNK=0                # 041-R17 엔티티 재계산 끔 (AMB-041-8, 2026-10-24)
URANIUM_BC_PACK_BATCH=1                  # 041-R18 호스트 batch 압축
URANIUM_MALLOC_MMAP_THRESHOLD=1048576    # 다 쓴 batch 메모리를 OS에 돌려줌 (상주 10 → 6.3 GiB)
URANIUM_MALLOC_ARENA_MAX=2               # glibc arena 수 제한 (긴 run에서 update마다 늘던 메모리를 막음)
URANIUM_BC_MICRO_LANES=1                 # 041-R3 레인 그룹 (AMB-041-7)
URANIUM_BC_FEED_THREADS=2                # 공급 스레드 (이 호스트는 3이면 학습과 CPU를 다툼)
```
- 045 B 구성(`config/bc_m2b_*.toml`) 학습([041-R17](../spec/2026_10_15_22_24_041-imitation-learning.md), [045-R9](../spec/2026_11_20_09_12_045-scaleup-b-patch-lineage.md), 근거 [m2b_measure](../report/bench/2026_11_20_11_23_m2b_measure.md)):
  - Linux ROCm 호스트: 엔티티 재계산 조각 16(`URANIUM_BC_ENTITY_CHUNK=16`, 끄면 최악 모양 12 GiB 초과). 호스트 `.env`가 아니라 줄기 스크립트의 학습 프로세스에서 준다.
  - Windows CUDA 호스트: 재계산 끔 + `URANIUM_COMPILE=default` + 레인 그룹 2(`URANIUM_BC_MICRO_LANES=2`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`(속도 그대로, GPU 전용 11.63 → 9.44 GiB). compile 모드와 할당자 설정은 `.env`가 아니라 줄기 실행 스크립트의 학습 단계에서만 준다. 안 주면 CUDA 학습 기본값 `reduce-overhead`(`python/uranium/device.py`)로 돌아 GPU 메모리가 넘친다.
  - 재계산 + `URANIUM_COMPILE=reduce-overhead` 조합은 쓰지 않는다(조각 8은 첫 update부터 손실 non-finite, 16은 45분 안에 컴파일 안 끝남). 재계산 끔 + `reduce-overhead`는 GPU 메모리가 시스템 메모리로 넘쳐 느려짐.
- 각 키 설명은 [7 BC](#7-bc) "메모리·공급 환경변수".

## 2. 벤치·프로파일

옛 모델 코드 삭제(P3.7)로 `python -m uranium`에 없는 명령 — 기록용, 이관 안 됨. `pytest -m gpu`만 있음.
- 벤치 스위트([060-R2](../spec/2026_10_15_22_24_060-infra.md)): `python -m uranium bench suite [--suite kernels,model,infer] [--filter <regex>] [--precision f32|bf16] [--budget 10] [--out docs/report/bench/<YYYY_MM_DD_HH_mm>_bench_<backend>.md] [--json local/work/bench/<name>.json]`
  - 커널·모델·추론 케이스 forward / forward+backward 중앙값·p95, CPU f32 대비 오차, 최대 GPU 할당.
  - 반복은 표준오차 < 평균 1%까지(워밍업 제외, 케이스당 `--budget`초까지).
  - 모델·추론 케이스 모델([032-R28](../spec/2026_10_15_22_24_032-model-architecture.md) ⑤): 기본은 코드 기본 크기. `--config <BC 설정>` = 그 설정 `[net]`·`[model]`, `--checkpoint <ckpt>` = 그 체크포인트 meta 모델 설정(둘 중 하나, 코어는 케이스 이름대로). 커널 케이스는 그대로.
  - `--served`: 추론 케이스를 추론 서버 act 경로로(GPU면 `URANIUM_INFER_GRAPH`·`URANIUM_INFER_GRAPH_MAX_BATCH` graph). 예: B 구성 추론 지연·메모리 `bench suite --suite infer --config config/bc_m2b_s1.toml --served --out <md> --json <json>`.
- 실데이터 BC update(060-R2, [AMB-041-7](../spec/README.md)): `python -m uranium bench bc (--dataset <rel> | --shards <dir>)... [--config config/bc.toml] [--groups 1,2,4,8] [--updates 20] [--seed 1] [--phases] [--ops 25] [--json <log>]`
  - 그룹 크기마다 같은 초기 가중치·batch로 update 시간, 데이터 대기, 최대 GPU 할당·상주 메모리([060-R3](../spec/2026_10_15_22_24_060-infra.md)), update별 손실. 첫 update는 워밍업(중앙값 제외).
  - 모델은 `--config`의 `[net]`·`[model]`([032-R28](../spec/2026_10_15_22_24_032-model-architecture.md) ⑤, `bc`와 같은 크기 경로). JSON 그룹마다 `params`(파라미터 수).
  - 최악 모양([060-AC7](../spec/2026_10_15_22_24_060-infra.md) ①): `--groups 1`, 설정 사본 `pad_entities = 512`와 함께 환경변수 `URANIUM_BC_PAD_ENTITIES=512`도 준다(Linux ROCm 호스트 학습 기본값 32가 설정의 `pad_entities`를 덮어씀, [m2b_measure](../report/bench/2026_11_20_11_23_m2b_measure.md) 7절).
- 최적화 동등성([AMB-000-4](../spec/README.md)): 기준·후보를 같은 `--seed`·데이터로 `bench bc --updates 100 --json` → `python -m uranium bench loss <기준.json> <후보.json> [--group N] [--window 20]`(구간 평균 손실 상대 차이. 그룹 크기가 다르면 dropout 난수열이 다름).
- BC 구간별·연산별 시간([060-AC4](../spec/2026_10_15_22_24_060-infra.md)): `python -m uranium bc-profile (--dataset <rel> | --shards <dir>)... [--backend cuda|rocm|cpu] [--core gtrxl|lstm] [--batches 3] [--ops 25] [--trace <chrome trace json>]`(모델은 `--config`의 `[net]`·`[model]`). 학습 중에는 `URANIUM_BC_PROFILE=1`로 update마다 구간 시간 로그.
- 장치 비교([032-AC1](../spec/2026_10_15_22_24_032-model-architecture.md)·AC8): `pytest -m gpu tests/python`(CPU f32 대비, CUDA bf16은 잠정 허용치).
- RL learner 벤치: [9 RL](#9-rl).

## 3. 게임 실행

### hostd·스케줄러 ([spec 020](../spec/2026_10_15_22_24_020-env-orchestration.md))
- hostd: `python -m uranium hostd serve`. 설정 키 `.env.example` hostd 절.
- 동시 게임 수([020-R10](../spec/2026_10_15_22_24_020-env-orchestration.md)): 게임 호스트에서 `python -m uranium calibrate [--max N] [--frames 8000] [--fresh]` → `<URANIUM_CACHE_DIR>/hostd_calibration.toml`(`URANIUM_HOSTD_MAX_GAMES` 없을 때 사용). 단계 결과 `<cache>/calibrate/n<N>/step.json`, 다시 실행하면 이어 감.
- 스케줄러: `python -m uranium run --plan <plan> [--out runs/<dir>] [--hosts <file> | --host <addr>]`
  - T0 플레이어: 내장 에이전트 서버(`--agent-listen`, 기본 `URANIUM_AGENT_LISTEN`; 다른 호스트 판이면 `URANIUM_AGENT_PUBLIC_ADDR` 또는 `--agent-public`을 LAN 주소로), 판마다 라우팅 등록([020-R11](../spec/2026_10_15_22_24_020-env-orchestration.md)).
  - 모델 플레이어: 원격 추론 서버 `--agent <bridge 주소> --agent-control <제어 주소>`(그 서버는 `agent --checkpoint <경로> --control <주소>`, 내장 모델 추론은 아직 없음). 판이 끝나면 스케줄러가 제어 포트 `results`로 그 판 session 결과를 받아 run 출력 `results.jsonl`에 씀(승패 판정 [020-R13](../spec/2026_10_15_22_24_020-env-orchestration.md)).
  - 모델 플레이어 샘플링: plan 기본값은 `argmax`. DAgger·관문 plan([041-R38](../spec/2026_10_15_22_24_041-imitation-learning.md), [050-R1](../spec/2026_10_15_22_24_050-evaluation.md): 확률 표본 온도 1)은 모델 쪽에 `sample = "stochastic"`을 명시.
  - 출력: `games.jsonl`(`hostd_id` = 시도 × 10,000,000 + 판 번호), `results.jsonl`, `summary.md`(Wilson 95%, 브리지 미접속 판 따로). 같은 `--out`으로 다시 실행하면 이어 감. 호스트 목록 `URANIUM_HOSTS_FILE`(예시 `config/hosts.example.toml`).
- hostd·스케줄러는 같은 커밋으로 빌드(제어 프로토콜 v4, [020-R11](../spec/2026_10_15_22_24_020-env-orchestration.md)). 원격 추론 서버도 같은 커밋: 스케줄러가 연결 때 제어 op `results`를 한 번 확인하고 없으면 바로 멈춤(옛 서버).
- 멈춘 Python 프로세스(Linux): `kill -USR1 <pid>` → 모든 스레드 스택을 그 프로세스 stderr(작업자·학습 로그)에 쓰고 계속 돔(root 불필요).

### plan 키
- 모델 정책([020-R11](../spec/2026_10_15_22_24_020-env-orchestration.md)): `{ kind = "model", checkpoint = "<URANIUM_SHARED_DIR 기준 경로>", sample = "argmax"|"stochastic" }`. Burn `model.bpk`는 읽지 않음([061-R10](../spec/2026_10_15_22_24_061-shared-storage.md)).
- `save_replay = true` → `<out>/replays/g<id>.rep`([020-R1](../spec/2026_10_15_22_24_020-env-orchestration.md), hostd와 같은 커밋).
- `surrender = "off" | "shadow" | "on"`(기본 `shadow`), `surrender_chat`(기본 `"gg"`, 빈 문자열 = 채팅 없이 퇴장, 79바이트 이하): 모델 GG 항복([031-R12](../spec/2026_10_15_22_24_031-action-space.md), [020-R14](../spec/2026_10_15_22_24_020-env-orchestration.md)).
  - `shadow`: 판정만 기록, summary Model sessions 표에 판정 성립 세션 수·그중 승리 수(오항복).
  - `on`: 판정 성립 시 채팅 1초 뒤 퇴장(패배). win_open 헤드 있는 체크포인트 필요([032-R18](../spec/2026_10_15_22_24_032-model-architecture.md)).
  - 에이전트 서버 단독: `--surrender on --surrender-chat gg`. 테스트 전용 `URANIUM_TEST_SURRENDER_FRAME=<프레임>`: `on`에서 그 프레임 뒤 첫 결정에 무조건 항복.
- `zero_last_failed`: 옛 plan 키(옛 모델 `last_failed` 입력 0 고정, [030-R10](../spec/2026_10_15_22_24_030-observation.md)). 2026-12-05 protocol plan에서 삭제, Python 스케줄러는 읽지 않음.
- 맵 사전계산 형식 `version = 2`(자원 목록 포함, [spec 030](../spec/2026_10_15_22_24_030-observation.md)). 옛 `<hash>.toml`·`<hash>.resources.toml`은 없는 것으로 봄 → 생성기(옛 `uranium-replay mapgen`)는 삭제, 이관 안 됨 → 있는 v2 `<hash>.toml`만 복사해 씀([AMB-031-4](../spec/README.md)).
- 플레이어 이름([020-R16](../spec/2026_10_15_22_24_020-env-orchestration.md)): 리플레이에서 `p<i>-<run 폴더 이름>`(모델), `p<i>-T0-<종족>`, OSS 봇 이름(24바이트 자름). plan 플레이어 `name`으로 바꿈.
- 예시 plan: 스모크 `config/plans/smoke-model.toml`(체크포인트 생성기 `random-checkpoint` 삭제, 모델 plan은 이관 안 됨), [041-AC2](../spec/2026_10_15_22_24_041-imitation-learning.md) `config/plans/bc-vs-t0.toml`.

### 평가 작업 eval-worker ([020-R15](../spec/2026_10_15_22_24_020-env-orchestration.md))
긴 평가를 추론 장비가 빠졌다 합류하며 이어 감.
- 공용 드라이브 `eval/<job>/job.toml`: `stages = ["plans/01-<plan>.toml", ...]`(차례대로), `hosts = "hosts.toml"`(둘 다 job 폴더 기준) + plan 사본·hosts 파일.
- hosts 파일은 모든 작업자가 같이 읽음 → LAN 주소로(127.0.0.1은 작업자마다 다른 PC, 시작 때 경고). 1분마다 다시 읽고 끊긴 호스트도 재확인.
- 장비마다: `python -m uranium eval-worker --job eval/<job> --priority <n> --backend cuda|rocm|cpu [--local-hostd <hosts 파일의 이 PC 주소> [--hostd]] [--agent-listen <주소>] [--agent-public <주소>] [--infer-listen <host:port>] [--infer-public <host>] [--log <파일>]`
  - 에이전트 주소: 브리지가 접속할 주소. 게임 호스트가 다른 PC면 `--agent-listen`·`--agent-public`에 LAN 주소(loopback이면 시작 때 경고).
  - `--hostd`: 이 PC hostd(`python -m uranium hostd serve`, `--local-hostd` 주소)를 별도 콘솔 창으로 띄워(Ctrl+C 안 닿음) 판을 다 마친 뒤 끔.
  - 모델 플레이어: 권한을 쥔 동안 체크포인트 하나만 맡음(060-R5): 결과 없는 판이 남은 단계의 체크포인트 중 job에 먼저 나온 하나를 추론 서버 하위 프로세스(`--infer-listen <host:port>`, 기본 = 에이전트 listen 호스트:7793; 브리지 주소 호스트 `--infer-public`)로 올리고 그 단계와 모델 없는 단계를 돌린 뒤 권한을 놓고 다시 기다림(다음 체크포인트). 한 단계에 체크포인트 둘이면 거부. 추론 서버가 응답하지 않으면 진행 중 판을 마치고 종료 코드 1(다시 실행하면 이어 감). 세션 결과 `results/<host>.infer.jsonl`, 판 기록에 `precision`·`infer_seed`. 020-R22 키(`act_log`·`snapshots`·`branches`) 단계도 돎(기록은 `<job>/<단계>/acts/`·`states/`). 세부 [020-R15](../spec/2026_10_15_22_24_020-env-orchestration.md) ②(코디네이터 결정 K561·K566). 서버 warm-up(배치 2의 거듭제곱, 추론 배치 상한 16(`--batch 16`, warm-up 범위와 같음) × 엔티티 폭 64…512, 큰 모양부터, CPU는 가장 작은 모양 하나, 판 기록 `infer_warmup_s`) 뒤 판 배정. Ctrl+C·양보는 모델을 올리는 중에도 받음.
  - 판 기록 `games/<host>.jsonl`에 `stage`·`host`·`host_games`·`infer_host`·`backend`. plan `host_games`([020-R11](../spec/2026_10_15_22_24_020-env-orchestration.md) plan 키)가 있으면 호스트마다 그 수로 고정. 판은 봇별로 고르게 섞은 고정 순서로 시작하고, plan `bot_host_games`(예 `{ mcrave = 4 }`)가 있으면 호스트마다 그 봇 판 수를 상한 이하로 둠(`uranium run`·`dagger-round`도 같음, 이 둘은 실행 프로그램마다 셈).
  - Linux ROCm 호스트 대기 작업자: ROCm 실행 환경(`LD_LIBRARY_PATH`·`HSA_ENABLE_SDMA=0`)으로 `--backend rocm --priority 2`처럼.
- 판 배정 권한(`locks/eval-<job>.json`, [061-R16](../spec/2026_10_15_22_24_061-shared-storage.md))을 쥔 작업자만 배정·추론, 모델도 그동안만 올림. 더 높은 우선순위가 오면 새 배정을 멈추고 권한을 넘긴 뒤 진행 중 판은 마침(판 도중 추론 장비 안 바뀜).
- 공용 드라이브를 못 읽는 동안은 새 배정만 멈춤.
- Ctrl+C 1회: 진행 중 판 기록 후 종료(그 PC hostd는 `leaving/` 표시로 새 판 안 받음). 2회: 진행 중 판 `StopGame` → 같은 seed로 재실행 예약 후 종료. 3회: 즉시. 다시 실행하면 합류.
- `--hostd` 작업자는 끝날 때 그 hostd의 판(다른 작업자 판 포함)이 0이 될 때까지 기다린 뒤 hostd 끔(Linux hostd 출력 `<log>.hostd`).
- 다시 하는 판: 브리지 미접속([020-R4](../spec/2026_10_15_22_24_020-env-orchestration.md)), hostd 끊김, 강제 정지. 시간 초과·crash는 결과로 남음. hostd 판 번호 `시도 × 10,000,000 + 단계 × 100,000 + 판 번호`. 재시도 시도가 `max_attempts`(`job.toml`, 기본 3, [AMB-020-6](../spec/README.md))에 이르면 결과 없이 끝내고 경고.
- 기록: `games/<host>.jsonl`(판마다 `infer_host`·`backend`)·`results/<host>.jsonl`, 진행 중 `inflight/<host>.json`, 리플레이 `<stage>/replays/g<판 번호>.rep`, 작업자 상태 `workers/<host>.eval.json`(학습 작업자 파일과 별도).
- 쓰다 끊긴 마지막 줄(`run`의 `games.jsonl`·`results.jsonl`, 평가 작업자 파일, build의 `build_log.jsonl`): 이어 쓸 때 `<파일>.torn`으로 옮기고 그 줄만 지움(줄바꿈만 빠진 온전한 줄은 그대로). 표의 `SKIPPED`에는 `<파일>.torn:줄`로 나옴. 판 기록이 지워진 판은 새 시도 번호로 다시 둬 앞 로그 폴더를 덮지 않음(`run`은 시도 번호에 잘린 줄 수를 더함, 평가 작업은 `inflight/<host>.json`의 `earlier`로 앞 번호를 기억). 세션 결과 줄만 잘린 판은 `run`·평가에서 다시 두지 않음(요약 `no session`, 합친 기록 `session lost`, 표는 `unclear`일 수 있음).
- 집계: `python -m uranium eval-status --job eval/<job> [--no-write]` → 단계별 진행 표, `<stage>/games.jsonl`·`results.jsonl`(plan 판 번호, 마지막 시도만)·`summary.md`(추론 backend별 판 수·게임 호스트별 `host_games` 포함) 재작성. 리그전 `tools/ablation/league_table.py --run <job>/<stage> <plan>`.

### 러시·교사 점검 plan (050-R6, [050-R8](../spec/2026_10_15_22_24_050-evaluation.md))
- 조건 통제 러시 점검([050-R6](../spec/2026_10_15_22_24_050-evaluation.md), [020-R20](../spec/2026_10_15_22_24_020-env-orchestration.md)·R21): `python tools/eval/rush_check_plan.py` → `config/plans/rush5_check.toml`(128판, 생성기 시드 목록). 점검 job용 모델 교체 plan: `python tools/eval/rush_check_plan.py --checkpoint <ckpt>/agents/main --name <단계 이름> --out eval/<job>/plans/01-rush.toml`(venv python).
- 정찰 반응형 테란 교사(050-R8, [021-R8](../spec/2026_10_15_22_24_021-opponent-pool.md)): `python -m uranium run --plan <plan> --out runs/<dir>`로(스크립트·OSS 봇만, GPU 불필요, 게임 호스트에 `URANIUM_MAPS_DIR` 사전계산 필요 — 대상 맵에서 없으면 세션 거부)
  - `config/plans/teacher_check.toml`(050-R6과 같은 128판·시드, p0 = T0 `terran_react`, `python tools/eval/rush_check_plan.py --teacher`로 재작성)
  - `config/plans/teacher_macro_check.toml`(운영형 4상대 × 10판), `config/plans/teacher_t0zerg_check.toml`(T0 표준 저그 10판)
  - T0 테란 세션 `results.jsonl` 행에 `scripted`(키: [050 "T0 테란 세션 지표"](../spec/2026_10_15_22_24_050-evaluation.md), 교사 `react`는 021-R8 기록).
  - `summary.md` "T0 Terran sessions" 표: matchup·맵별 막음(`scv_min_1m > 4`)·승·4:00 전 벙커·선제 벙커·①②④′ 발화·4:00까지 확장·8:00 SCV ≥ 16/≥ 14·첫 규칙(상대별 기준 050-R8).
  - 적중·빗나감 조건별 집계: plan 시드 생성기(`uranium._core`) 집계는 이관 안 됨.

### 테란·프로토스전 교사 ([spec 022](../spec/2026_11_14_08_18_022-matchup-teacher.md), [021-R9](../spec/2026_10_15_22_24_021-opponent-pool.md))
- plan `p0 = { kind = "t0", race = "terran", build = "terran_tp" }`(상대 ID `t0-terran-tp`). 로비 상대가 저그면 그 세션은 021-R8 교사(`terran_react`)([022-R2](../spec/2026_11_14_08_18_022-matchup-teacher.md)).
- 맵 사전계산은 021-R8 교사와 같이 읽음. 결과 `scripted.tp`([022-R10](../spec/2026_11_14_08_18_022-matchup-teacher.md): 첫 R 시각·규칙, 리파이너리·팩토리·머신샵·시즈 연구·첫 탱크·앞마당 지시 시각, 첫 웨이브, 끝 가지).
- 022 교사 판 구분은 `t0_build`가 아니라 `scripted.tp` 유무(로비 저그 판은 `t0_build = "terran_tp"`여도 `scripted.react`만).
- 점검([022-R11](../spec/2026_11_14_08_18_022-matchup-teacher.md)·[022-AC2](../spec/2026_11_14_08_18_022-matchup-teacher.md)): `python tools/eval/rush_check_plan.py --teacher-tp` → `config/plans/teacher_tp_check.toml`(교사 대 T0 표준 프로토스·테란 2맵 × 32 = 128판 + T1 UAlbertaBot P·Stardust·UAlbertaBot T·Iron 2맵 × 10 = 80판(기록만), 60분 상한, 리플레이 저장). 실행 `python -m uranium run --plan config/plans/teacher_tp_check.toml --out <폴더>`(T1은 [050-R9](../spec/2026_10_15_22_24_050-evaluation.md) NDEBUG 규칙). 합격 프로토스·테란 각 ≥ 44/64, 한 번에 잼(개발 조정은 다른 seed).
- botgen·보충·재레이블·t1: [4 교사·DAgger·증류 데이터](#4-교사dagger증류-데이터).

### 에이전트 서버·기타
- 에이전트 서버: `python -m uranium agent --listen 127.0.0.1:7600 [--policy t0|random|model] [--results runs/x.jsonl] [--warmup [--warmup-batch n]]`(`--help`). `uranium-agent summarize`는 이관 안 됨(`run`은 `summary.md`를 씀).
- 모델 추론 서버([032-R14·R16](../spec/2026_10_15_22_24_032-model-architecture.md), [060-R5](../spec/2026_10_15_22_24_060-infra.md)): `python -m uranium agent --listen <주소> --checkpoint checkpoints/<run>/ckpt-<step> --control <주소> [--backend auto|cuda|rocm|cpu] [--sample stochastic|argmax] [--capacity 16]`. 체크포인트는 `URANIUM_SHARED_DIR` 기준 상대 경로(공유 드라이브 안 절대 경로도 같음, manifest 필수, 캐시로 pull·검증, 061-R11) 또는 공유 밖 로컬 절대 경로. 라우팅 `name`(정규화한 상대 경로 또는 `<폴더>@<sha256 12자>`)이 다른 체크포인트면 세션 거부. 가중치 교체: 제어 한 줄 `{"op": "load", "checkpoint": "<공유 루트 기준 상대 경로>"}`(절대·`..` 거부, 다음 배치나 다음 세션 시작부터, 크기 같아야 함), 확인 `{"op": "model"}`. 배치 계산 오류는 그 배치 세션만 끊고(기록 `act_error`) 서버는 계속, graph 실패 키는 eager로. CUDA는 bf16, ROCm은 f32, `URANIUM_INFER_GRAPH=on`(기본)이면 배치(2의 거듭제곱)·엔티티 폭(64 단위)별 graph. 세션 기록 `policy_version`(`<체크포인트 폴더>@<sha256 12자>:<샘플링>`, 020-R5)·`policy_versions`·`exec_rejected`·`act_ms`.
- 셀프매치: `tools/openbw/selfmatch.sh`는 삭제됨. 같은 일은 `python -m uranium run --plan <plan>`.
- OpenBW LAN 매칭([011-R16](../spec/2026_10_15_22_24_011-bridge-openbw.md)): Linux `$XDG_RUNTIME_DIR/uranium/` LOCAL 소켓(경로 108바이트 제한), Windows `URANIUM_HOSTD_PORT_BASE`부터 TCP 포트 쌍.
- SC:R 실전(보류, 재개 때 C++ 플러그인 새로 작성, `tools\scr\`·`python -m uranium scr`는 지금 없음 — 아래는 옛 절차 기록, [spec 012](../spec/2026_10_15_22_24_012-bridge-remastered.md), 설치·절차 [scr.md](scr.md)): `tools\scr\build.ps1`(테스트·빌드·모드 폴더 설치) → `python -m uranium scr --checkpoint <ckpt> [--backend cuda] [--sample stochastic] [--listen 127.0.0.1:7700] [--out runs/scr/sessions.jsonl]`(realtime: Act 기한 관측 + 24프레임 [012-R7](../spec/2026_10_15_22_24_012-bridge-remastered.md), `last_failed` 0 [012-R14](../spec/2026_10_15_22_24_012-bridge-remastered.md), 항복 기본 `on` [012-R11](../spec/2026_10_15_22_24_012-bridge-remastered.md)) → `tools\scr\run.ps1`(samase64 해시 확인 후 실행) → 게임 시작은 사람.
- 액션 시나리오([031-AC1](../spec/2026_10_15_22_24_031-action-space.md)): 옛 Rust 시험 `cargo test -p uranium-env --test openbw_actions`는 삭제, 대체 시험 없음(이관 안 됨). 아래는 그 시험이 확인하던 내용
  - 사전계산은 라이브 에이전트 규칙으로 읽음(없으면 CC 자리 규칙이 BWAPI와 다를 수 있음, 옛 `mapgen`은 이관 안 됨).
  - 투혼에서 스크립트 테란 p0가 [034](../spec/2026_10_15_22_24_034-action-table.md)의 101개 action_type을 실제 마스크·executor로 한 번 이상 실행, `CommandFailed` 없음 확인. 허용 거절: 유닛이 선 건물 자리 Unbuildable_Location, 한 Act 여러 지출 명령 자원 부족. 시야 밖 한 번 본 미네랄 Smart_Unit·Gather_Unit([011-R20](../spec/2026_10_15_22_24_011-bridge-openbw.md)), 비무장 유닛 Attack_Pos → Move([AMB-041-1](../spec/README.md))도 확인. p1은 가만히 있는 테란.
  - 다 덮으면 `StopGame`(게임 약 19분, 벽시계 약 1분).
  - hostd가 다른 PC면 `URANIUM_TEST_AGENT_LISTEN=0.0.0.0:0`과 `URANIUM_AGENT_PUBLIC_ADDR`.

## 4. 교사·DAgger·증류 데이터
공통: plan 생성기는 venv python. build 전 브리지·C++ 라이브러리는 같은 커밋([011-R10](../spec/2026_10_15_22_24_011-bridge-openbw.md)). records 이어 하기는 같은 폴더의 `<출처>*.jsonl`을 모두 읽으므로 다시 build하려면 새 records 폴더·새 shard 폴더.

### 교사 데이터 절단·021-R8 교사 botgen
- 절단([040-R21](../spec/2026_10_15_22_24_040-replay-dataset.md)): 옛 `uranium-replay build --until-frame 11520`(8:00 뒤 스텝 안 씀)은 삭제. 새 build(`python -m uranium.shard.build`)에는 이 인자가 없고 시간 상한은 목록 TSV 열([6](#6-리플레이)). 8:00 절단의 새 대응은 확인 안 됨.
- `--time-limit`: 길이가 plan `max_frames` 이상인 판(시간 상한 퇴장)은 [040-R8](../spec/2026_10_15_22_24_040-replay-dataset.md) ③ 디싱크 신호를 보지 않고 판정 불가(`result` 0·`result_source` `none`)(040-R21).
- 교사 botgen([040-R14](../spec/2026_10_15_22_24_040-replay-dataset.md)·[050-R8](../spec/2026_10_15_22_24_050-evaluation.md)): `python tools/eval/rush_check_plan.py --botgen` → `config/plans/teacher_botgen_rush.toml`(러시 4상대 × 2맵 × 200)·`teacher_botgen_macro.toml`(운영형 5상대 × 2맵 × 40, 판 번호 해시 시드).
  1. `python -m uranium run --plan <plan> --out <폴더>`
  2. 리플레이·plan·결과를 `<shared>/datasets/replays/raw/botgen/teacher-<날짜>/<plan>/`로
  3. 목록 `python -m uranium.shard.teacher --out <목록 TSV> --work <로컬> --sources botgen` → `python -m uranium.shard.build --manifest <목록 TSV> --out <로컬> --work <로컬>` → 공용 `<shared>/datasets/replays/shards/botgen/teacher-<날짜>`로(옛 `--records`·`--until-frame 11520`·`--time-limit 14400`는 인자 없음, 대응 확인 안 됨)
  4. `python -m uranium manifest <shared>/datasets/replays/shards/botgen`

### [022](../spec/2026_11_14_08_18_022-matchup-teacher.md) 교사 botgen·보충
- botgen plan([022-R12](../spec/2026_11_14_08_18_022-matchup-teacher.md)·[044-R8](../spec/2026_11_14_08_18_044-self-game-distillation.md), 점검 통과 뒤): `python tools/eval/rush_check_plan.py --botgen-tp` → `config/plans/teacher_botgen_tp.toml`(점검과 같은 상대, T0 2맵 × 150 + T1 2맵 × 25 = 800판, 10분 상한).
- build는 `python -m uranium.shard.teacher`가 만든 목록으로 `python -m uranium.shard.build`(옛 `uranium-replay build <폴더>/replays --src botgen --games <폴더>/games.jsonl --until-frame 14400 --time-limit 14400`의 `--games`·`--until-frame`·`--time-limit`은 인자 없음, 대응 확인 안 됨)
  - `--games`: 교사(plan players[0], hostd 이름 `p0-...`) 시점만 데이터(TvT 상대 테란 시점 제외), 상대 로비 종족은 games.jsonl에서. players[0]가 hostd 이름 `p0-T0-terran-terran_tp`인 022 교사가 아닌 판(plan `name` 덮어쓰기 포함)은 거부. `--games` 없는 botgen build는 022 교사 판을 `filtered`.
  - 교사 + dagger 안 종족 비율(저그 : 프로토스 : 테란 = 50 : 30 : 20)은 학습 혼합이 정함(plan에 없음).
- seed(두 plan, [022-R2](../spec/2026_11_14_08_18_022-matchup-teacher.md) 종족 고정·Random 없음): `splitmix64(1,000,000 + n) >> 32`, 점검 n = 1..208, botgen 1,001..1,800. 서로·`--out-dir` 아래 모든 plan(`protocol/` 포함)·botgen·점검 seed·아직 안 만든 DAgger·증류 라운드 블록(1..10, 증류 보충)·교사 라운드 t1 블록·022 botgen 보충 블록·교사 개발 seed 77,001..77,264와 겹치면 생성기 멈춤.
- 보충(044-R8·022-R12): t1 `mix-fractions --teacher-races`가 프로토스·테란을 `short`로 내면(교사 + dagger 안 30%·20%에 ± 3%p 아래) 저그를 줄이지 않고 모자란 종족 상대 022 botgen 판만 더 둠.
  - `python tools/eval/rush_check_plan.py --botgen-tp --extra-p N --extra-t M --part K` → `config/plans/teacher_botgen_tp_x<K>.toml`(plan 이름 `teacher-botgen-tp-x<K>`, 프로토스 N판·테란 M판, 종족마다 022-R12 구성 비율대로 × N / 400·× M / 400). N·M은 16의 배수, 한 part N + M ≤ 992. 값은 `teacher_races.extra_botgen_tp`, part 나눔은 `after_top_up.parts`.
  - seed: 같은 키의 판 번호 10,000 + (K − 1) × 1,000 + i(K = 1..10, 보충마다 새 K), 같은 겹침 검사, 이미 있는 보충 plan은 다른 seed로 덮어쓰지 않음.
  - build는 botgen plan과 같이(`--src botgen --games … --until-frame 14400 --time-limit 14400`) 같은 `botgen/teacher-tp-<날짜>` 출처로. `filtered` 비율만큼 더 둠.

### Iron 판 생성 ([spec 047](../spec/2026_11_29_15_10_047-iron-teacher-data.md) R6·R12)
- plan: `python tools/eval/iron_botgen_plan.py plan` → `config/plans/iron_botgen.toml`(Iron 대 공개 봇 11칸 × 2맵 × 20 = 440판, `max_frames` 86,400, `wall_timeout_s` 7,200).
- 상태: `python tools/eval/iron_botgen_plan.py status --runs <지금까지 모든 run 폴더> [--cut <끊고 안 이을 run>]`. 종료 코드 2 = 무효 > 25%(멈추고 보고), 3 = 시도 40번(또는 예약 seed 80개)을 다 써 모자란 칸(보고). `summary.md`가 없는 run은 진행 상황만.
- 보충: `python tools/eval/iron_botgen_plan.py topup --runs … --part K` → `config/plans/iron_botgen_extra<K>.toml`(plan 이름 `iron-botgen-extra<K>`, 무효 판 수만큼 같은 칸·맵 새 seed). 종료 코드는 `status`와 같음. 3이어도 plan이 쓰였으면 그 plan을 실행하고, 모자란 칸은 보고.
- 유효 = `Finished` + 리플레이 + 리플레이 머리 프레임 ≤ `max_frames`(넘으면 무효, 못 읽으면 `status`·`topup`이 경로와 오류를 내고 종료 코드 1(리플레이 머리는 Python `uranium.replay`가 읽음), build는 `filtered` `longer than --time-limit`, [047-R6](../spec/2026_11_29_15_10_047-iron-teacher-data.md) ③). `Stopped`·hostd 끊김·끝난 run의 기록 없는 판은 시도가 아니고 다시 둠. `Rejected`(hostd가 받기 거부)와 그 밖의 기록된 판은 무효.
- build `--src iron`: 규칙 옵션 `--iron-dedupe off|d1` 필수(`off` = 명령 전부, 옛 변환; `d1` = 반복 명령 제거, `--out`에 `iron_d1…` 폴더·`--records` 이름 `iron_d1…`, 옛 트리 거부; [040-R26](../spec/2026_10_15_22_24_040-replay-dataset.md) ⑥, [047-R18](../spec/2026_11_29_15_10_047-iron-teacher-data.md)). records 재개는 같은 규칙 줄만 셈. game_id별 마지막 줄 `outcome`이 `Finished`(대소문자 구분)가 아니면 `filtered` `games.jsonl outcome is not Finished`, 줄이 없으면 `no games.jsonl line`. 쓰다 잘린 마지막 줄은 건너뜀(`status`와 같음), 마지막이 아닌 깨진 줄은 오류([047-R6](../spec/2026_11_29_15_10_047-iron-teacher-data.md) ④).
- seed: `splitmix64(12,000,000 + n) >> 32`, 칸·맵마다 80개(n 1..1,760), 다른 plan·예약 블록과 겹치면 생성기 멈춤.
- 절차: run마다 새 출력 폴더(`python -m uranium run --plan <plan> --out <새 폴더>`) → 본 plan 끝 → `status` → 2면 멈춤, 아니면 `topup` → 보충 plan 실행 → `status`부터 반복.
- 대량 생성([047-R15](../spec/2026_11_29_15_10_047-iron-teacher-data.md)):
  - plan: `python tools/eval/iron_botgen_plan.py mass-plan` → `config/plans/iron_mass_p01.toml`~`p10.toml`(7칸 × 2맵 × 43 = 602판씩, 칸·맵이 한 판씩 돌아가며, 늘 전체 602판, 다시 쓰지 않음). seed는 `splitmix64(13,000,000 + n) >> 32`, 칸·맵마다 1,720개, 건너뛰는 n은 고정(4865, 16972, 20701).
  - 실행용 plan: `python tools/eval/iron_botgen_plan.py mass-plan --part K --runs <원본 run 폴더들> [--cut …] --out <추적하지 않는 파일>` → 멈춘 칸·맵을 뺀 그 부분 plan(멈춘 칸이 없으면 추적 파일과 같은 내용). 그 파일로 `python -m uranium run --plan <그 파일> --out <새 run 폴더>`.
  - 상태: `python tools/eval/iron_botgen_plan.py mass-status --runs <원본 run 폴더 전부> [--cut …]`. 종료 코드 2 = 끝난 run의 전체 무효 > 25%, 3 = 모자란 칸. `CELL STOP` 줄 = 칸·맵 멈춤(어느 run이 끝난 때 그 칸·맵 누적 시도 40판 이상에서 무효 > 25%였거나, 돈 부분 plan에 그 칸·맵이 빠짐; 한 번 멈추면 풀리지 않음, 종료 코드는 그대로). `REJECTED` 줄 = 칸·맵별로 hostd가 격리(같은 설정 `Aborted` 3번 연속)로 거부해 돌리지 않은 판 수(`Rejected`, `configuration quarantined …`): 시도·무효·시도 상한에 들지 않고 모자란 판으로만 셈, 종료 코드 그대로.
  - 보충: `python tools/eval/iron_botgen_plan.py mass-topup --runs <원본 run 폴더 전부> --part K [--cut …]` → `config/plans/iron_mass_extra<K>.toml`. 부분 1~10이 모두 `--runs`에 있고 끝나야 함, 멈춘 칸·맵은 뺌, 칸·맵당 시도 860번·seed 1,720개, seed는 칸·맵의 1,720개 중 번호가 큰 쪽부터(뒤에 부분 plan을 더해도 기존 seed 그대로).
  - 원본 복사는 `--runs` glob(`raw/iron/<시작 날짜>/*/*`)에 걸리지 않는 점으로 시작하는 임시 폴더(예: `.<run 폴더 이름>.partial`, bash `*`는 점으로 시작하는 이름을 건너뜀)로 수정 시각을 보존해 복사(`cp -a`·`rsync -a`)하고, sha256 대조 뒤 run 폴더 이름으로 바꿈(`summary.md`가 리플레이보다 먼저 보이지 않게), `summary.md`까지(없으면 안 끝난 run). 실패한 복사의 임시 폴더가 남으면 지우지 말고 원인을 본 뒤 처리.
  - 어느 plan으로 돌리나: 끝난 run이 아직 하나도 없을 때 나란히 시작하는 부분(처음의 1·2)만 추적 파일 `config/plans/iron_mass_p<k>.toml`로, 그 밖에는 `mass-plan --part K --runs …`로 만든 실행용 plan으로 돌림(`--part` 2 이상은 `--runs` 필수, 이미 `--runs`에 있는 부분은 거부; 끊긴 부분을 처음부터 다시 돌리려면 끊긴 폴더를 `--runs`에서 뺌).
- 60분 상한([047-R6](../spec/2026_11_29_15_10_047-iron-teacher-data.md) ③): 패치 0017(BWAPI)이 든 런처가 필요. 런처는 `URANIUM_MAX_FRAMES` 프레임에서 AI의 그 프레임 `onFrame` 뒤 `leaveGame`(변수 없음·0·리플레이 재생·이미 끝난 판은 아무것도 안 함).
  - hostd는 플레이어가 모두 공개 봇인 판의 두 런처와 브리지 런처에만 `URANIUM_MAX_FRAMES`(plan `max_frames`)를 줌. 브리지 판의 공개 봇 런처에서는 지워 shim 판 동작이 그대로([047-AC8](../spec/2026_11_29_15_10_047-iron-teacher-data.md)).
  - 패치 0017이 든 BWAPI는 [020-R17](../spec/2026_10_15_22_24_020-env-orchestration.md)대로 런처에 나눠 주는 hostd와 함께 쓴다. 옛 hostd는 브리지 판의 공개 봇 런처에도 변수를 줘서 두 런처가 같은 프레임에 나간다.
  - 지금 쓰는 빌드를 건드리지 않으려면(운영상 선택): `URANIUM_OPENBW_TREE=<repo>/local/work/<작업>/tp tools/openbw/build.sh`(Windows `$env:URANIUM_OPENBW_TREE=...; tools\openbw\build.ps1`) → Iron 판 전용 hostd를 다른 `URANIUM_HOSTD_LISTEN`·`URANIUM_HOSTD_PORT_BASE`·`URANIUM_HOSTD_WORK_DIR`과 `URANIUM_BWAPI_DIR=<그 폴더>/bwapi/build`로 띄움(`URANIUM_ENV_FILE`). run도 그 hostd만 적은 `URANIUM_HOSTS_FILE`과 다른 `URANIUM_AGENT_LISTEN`으로.
  - Linux 빌드도 [047-AC8](../spec/2026_11_29_15_10_047-iron-teacher-data.md) 확인 끝(2026-12-01 `IRN-L` 통과) → Linux 주 사본도 0017로 빌드해도 됨.
  - build는 `--time-limit 86400`(작은 값으로 확인할 때는 plan `max_frames`와 같은 값) → 상한에서 끝난 판 `result` 0·`result_source` `none`.

### DAgger ([041-R22](../spec/2026_10_15_22_24_041-imitation-learning.md), 출처 `dagger`)
- 라운드 plan 초안 `config/plans/dagger_round.toml`(900판, [리포트](../report/bench/2026_12_12_16_35_dagger_concurrency.md)): 라운드 R은 `seed_base = 41,000,000 + 1,000 × R`(초안 R = 1 → seed 41,001,001~41,001,900, `plan-check --purpose dagger`), `checkpoint` = 직전 라운드 체크포인트. 이 두 값은 라운드 도구가 라운드마다 바꿔 넣음, 나머지 키는 그대로. **새 라운드 seed 기준은 이 `seed_base` 방식 하나**.
- 관문 시점 체크포인트 보관([061-R6](../spec/2026_10_15_22_24_061-shared-storage.md)): `python -m uranium keep-gate --run <run> --step <step> --name <이름>` → 공용 `checkpoints/<run>/gate/<이름>/`, 그 경로를 출력. 단계 끝·교사 섞기 끝·라운드 끝마다 다음 단계와 판 생성 전에 돌림.
  - 학습 잠금 불필요(학습 중에도 됨). 끊기면 같은 명령으로 이어서 복사(끝난 파일은 해시 확인 뒤 건너뜀). 도중에는 `<이름>.tmp-…`이고 전부 맞아야 최종 이름.
  - 이미 있으면 해시를 확인하고 같은 체크포인트일 때만 성공(종료 코드 0, 원본이 정리된 뒤에는 보관본 해시와 step만 대조). 다르거나, 보관본이 없는데 원본이 정리됐으면 종료 코드 2.
- 라운드 도구 `python -m uranium dagger-round`([041-R22](../spec/2026_10_15_22_24_041-imitation-learning.md) ①, [041-R40](../spec/2026_10_15_22_24_041-imitation-learning.md), [020-R23](../spec/2026_10_15_22_24_020-env-orchestration.md)):
  - `plan --round R --checkpoint <ckpt> [--parts 2] [--dir <폴더>]`: 라운드 plan(R 1~5, 판마다 모델 p0 stochastic·붕괴 항복·리플레이·`host_games` 확인) + seed 검사(`plan-check --purpose dagger`와 같은 표) + 몫 plan(판 번호를 번갈아 나눈 `seeds` 목록, 몫마다 추론 장비 하나). 같은 폴더에 다른 R·체크포인트·몫 수면 거부.
  - `--checkpoint`는 공용 드라이브 `checkpoints/<run>/`의 `half/`·`gate/`·`promoted/` 아래 경로만 줌(평가 job plan의 `checkpoint`, `gate-job --checkpoint`도 같음, 코드가 막지는 않음). 자동으로 생기는 것은 `half/`뿐, `gate/`는 위 `keep-gate`로 만듦. 다른 경로면 `plan`·`play` 시작 때 경고만. `ckpt-<step>`은 기본으로 최신 5개만 남아([061-R6](../spec/2026_10_15_22_24_061-shared-storage.md)) 도중에 정리되면 로컬 사본이 있어도 추론 서버가 안 떠 재개 불가.
  - `play` (`plan` 인자 + `--host <이 장비 hostd> [--part k ...] [--backend rocm]`): 몫 하나씩 공용 드라이브 잠금 `locks/dagger-r<R>-p<k>.json`(heartbeat, [061-R5](../spec/2026_10_15_22_24_061-shared-storage.md))을 쥐고 이 장비 추론 서버(`--infer-listen` 127.0.0.1:7791, `--infer-control` 127.0.0.1:7792, 용량 `host_games`)를 잠금 전에 띄움(모델 적재 중엔 잠금 없음) → `run`으로 둠. 판 단위 재개는 `run` 그대로(같은 몫 폴더). 판 도중 세션이 끊긴 판과 리플레이가 없거나 빈 정상 종료 판은 빼 두고 다음 몫으로 넘어감, 라운드 `summary.md`에 판 번호·시도 수, 종료 코드 1, 다음 `play`가 같은 seed로 다시 둠(3번까지, 처음과 3번이 모두 끊기면 빼고 완료, 뺀 판 번호·이유·수는 `summary.md`; 중단된 판·hostd 끊김·추론 서버가 죽어 끊긴 시도(`agent_gone`, 판이 `Aborted`·`Timeout`으로 끝난 것 포함, 이때 `play`는 종료 코드 130이고 다시 돌리면 이어 둠)는 세지 않음. 같은 맵·상대 판이 연달아 3번 비정상 종료하면 hostd가 그 설정을 막으므로(020-R4, `play` 로그에 `Rejected by hostd … quarantined`) hostd를 다시 띄움. 합치기는 모든 판이 들어갔거나 이유와 함께 빠졌는지 확인하고, 아니면 `DONE` 없이 판 번호와 함께 오류(종료 코드 2)). 벽시계 상한을 넘은 판은 다시 두지 않음: 우리 세션이 안 끝났으면 뺄 판으로 셈, 우리 세션은 끝났고 공개 봇만 안 끝났으면 이유만 적음. 뺄 판이 라운드 판 수의 1%(버림, 적어도 1판)를 넘으면 `DONE` 없이 오류(종료 코드 2), 원인을 고치고 `play`를 다시 돌리면 그 판들(`redo.json`)만 한 번씩 더 둠(다른 장비가 아직 더 두는 중이면 종료 코드 1), 한도 안으로 줄면 남은 판을 빼고 `DONE`(기본안, 미확정). 몫이 끝나면 `DONE`, 모든 몫의 모든 판에 기록이 있으면 합침(한 번에 한 장비, 잠금 `locks/dagger-r<R>-merge.json`, 30분 넘게 못 얻으면 종료 코드 2, 나중에 `merge`). 이미 띄운 추론 서버는 `--agent`·`--agent-control`.
  - **게임 호스트 판 로그 보관**: hostd는 같은 판 번호의 폴더(`URANIUM_HOSTD_WORK_DIR` 아래 `g<번호>`, 런처·봇 로그)를 지우고 새로 씀. 판 번호는 몫마다 1부터라 라운드끼리도, 한 라운드의 몫끼리도 겹침.
    - `play`는 `--part`를 하나만 주고, 돌리기 전마다(같은 몫을 다시 돌릴 때도, 강제로 죽은 시도는 번호를 다시 씀) 그 장비의 `g*` 폴더를 새 폴더로 옮김. 남은 몫이 있으면 잘 끝난 `play`도 종료 코드 1. 300판 평가는 job을 시작하기 전마다 판을 둔 모든 장비에서 옮김.
    - 도는 판이 없을 때만(`pgrep -x BWAPILauncher`가 비어 있음): `(cd <URANIUM_HOSTD_WORK_DIR> && d=<저장소>/local/work/hostd_logs/<라운드_p몫 또는 job>/$(date +%Y%m%d_%H%M%S) && mkdir -p $d && mv -n g[0-9]* $d/ && ls)`. 끝에 `g*`가 남아 있으면 시작하지 않음.
  - 두 대: 추론 장비 1 `--part 1`, 추론 장비 2 `--part 2`. 다른 몫은 판 로그를 옮긴 뒤 `play`를 다시 돌림. 다른 장비가 쥔 몫은 heartbeat를 10분 지켜보고 그대로면 넘겨받아 이어 둠(바뀌면 건너뜀, `--no-wait`는 바로 건너뜀). `--take-over`는 `--part` 첫 몫에만 바로 넘겨받기(다른 몫은 위 규칙).
  - 판 시작 전·판 기록 쓰기 직전마다 잠금 소유자(장비·pid·잠금 시작 시각)를 대조 → 다른 소유자를 읽으면 새 판을 받지 않고 진행 중 판을 멈추며 그 판 기록·session·summary·`DONE`을 쓰지 않고 끝남(종료 코드 3). 잠금을 못 읽으면 쓰기를 붙잡고 재시도(기록 버리지 않음), 10분(`stale_after`) 넘게 못 읽으면 같은 종료 코드 3(다른 장비가 넘겨받을 수 있음).
  - 실제 라운드 전 점검: 공용 드라이브 `dagger/` 폴더(맨 위가 쓰기 막혀 있으면 미리 만듦), 두 대 hostd 최대 판 ≥ `host_games`, 체크포인트 manifest.
  - 메모리 감시: `play` 중 2초마다 `<폴더>/memory/<장비>.tsv`(MemAvailable·GPU 남은 메모리(nvidia-smi 있을 때)·VRAM·GTT 사용·추론 서버 RSS), 4,096 MiB 아래면 경고(1분에 한 번), 끝에 최솟값. 따로 `dagger-round monitor --out <tsv> [--pid <추론 서버>]`.
  - `merge`·`status --round R [--dir]`: 몫 기록 → 라운드 `games.jsonl`(라운드 판 번호, `part`·`part_game_id`)·`results.jsonl`·`replays/g<판>.rep`(몫 쪽 이름은 `part_replay`, 다시 둔 판은 `g<n>-a<시도>.rep`)·`summary.md`(장비별 메모리 표), 모든 판이 최종 기록이 있거나 3번 다시 두고 빠졌고(한도 안) seed 집합이 같으면 `DONE`, 한도를 넘은 동안 `merge`는 늘 종료 코드 2. 그 전에는 몫 `DONE`이 있어도 끊기거나 리플레이 없거나 판 기록(`round.json` `decision_records`가 있는 라운드)을 못 쓴 판을 다음 `play`가 다시 둠.
  - 폴더 기본값 `<URANIUM_SHARED_DIR>/dagger/r<R>/`([061](../spec/2026_10_15_22_24_061-shared-storage.md) 구조). 공용 드라이브 맨 위가 쓰기 막혀 있으면 `dagger/`를 한 번 만들어 둠.
- 자기 판 shard `python -m uranium.shard.dagger`([041-R22](../spec/2026_10_15_22_24_041-imitation-learning.md) ②, [048](../spec/2026_12_05_08_06_048-six-frame-shard.md) Interfaces, 라운드 `DONE` 뒤, CPU 장비, 단계마다 공용 잠금 `locks/dagger-r<R>-{list,relabel,shard-p<i>}.json`):
  - `list --round R`: Finished·리플레이 있는 판의 모델 관점(players[0]) → `dagger/r<R>/shard_list.tsv`(출처 `dagger`, 시간 상한 = plan `max_frames`, 교사 = 상대 종족, plan 열 = 라운드 `plan.toml`), 판마다 고른/뺀 이유 `shard_list.jsonl`. 다시 돌려도 같은 목록(다르면 거부).
  - `relabel --round R --work <로컬> [--jobs N]`: 목록 재레이블 → `dagger/r<R>/relabel/`(`uranium.shard.relabel`과 같음, 판 단위 재개, 로컬 `<work>/r<R>_relabel`). 제외 규칙([048](../spec/2026_12_05_08_06_048-six-frame-shard.md) Interfaces, 사용자 확인 2026-12-15): 그 판만 빼는(`filtered`, 사유 기록 후 계속) 것은 리플레이 고유 결함(읽기 실패·플레이어 슬롯 불일치)뿐, 그 밖 오류는 멈춤, 같은 사유 제외 연속 3번이면 멈춤·그 판들 기록 안 함·원인 수정 뒤 재개. 1대1 아님·테란 관점 아님·교사 선택 실패·맵 제외·자동화 의심도 리플레이 고유 결함으로 봄(코디네이터 해석 K560). 세부(코디네이터 지시): 같은 사유 셈에는 `filtered` 전부(리플레이 결함·1대1 아님·테란 관점 아님·교사 선택 실패 등), `written`이면 셈 비움; `--jobs` 2 이상이면 연속은 판이 끝난 순서 기준; 시간 초과·파일 오류는 3번 뒤 멈춤; 장비 설정 오류(교사 시작·맵 사전계산·맵 거부·C++·브리지 설정)는 바로 멈춤; 첫 판 전 C++ 라이브러리 확인(안 되면 판 시작 안 함).
  - `build --round R --work <로컬> [--part i/n] [--check-rate x]`: 재레이블이 목록 전부 끝난 뒤 `shard.build --teacher dagger/r<R>/relabel --stop-on-error --publish dagger/r<R>/shard/part_<i>`(로컬 `<work>/r<R>_p<i>of<n>` build → 게시, 관점 단위 재개, 이미 게시면 건너뜀). 재레이블이 모두 끝났는지 확인한 뒤 첫 build가 `shard/parts.json`(n·목록 sha256)을 배타 생성, 다른 n·목록이거나 잘린 파일이면 거부. 재레이블 `filtered` 관점은 build 기록 `filtered`(`relabel filtered: …`).
  - 로컬 폴더마다 `dagger_round.json`(라운드 폴더·목록 sha256·단계), 다른 라운드·목록 잔여물이나 표시 없는 잔여물이면 거부.
  - 잠금을 잃으면 relabel은 판 사이, build는 다음 관점 전·게시 전 멈춤.
  - 학습 설정 `[stage2] dagger_shards`에 `dagger/r<R>/shard`(`parts.json`의 n개 `part_<i>`가 모두 게시돼 있어야 함) 또는 나누지 않은 shard 폴더 하나.
  - `shard.build --teacher <재레이블 출력>`: 교사 종류 열이 있는 줄에 그 관점 `teacher.zst`(done.jsonl sha256·관점 슬롯·교사 종류 대조)를 붙여 색인 형식 2로 씀, 메타 `relabel`(교사 열·재레이블 메타 sha256, `kept`, `repeats_dropped`). `--teacher`가 있으면 교사 종류 없는 `dagger` 줄은 오류, 재레이블 `teacher.json` `versions` 중 형식·재레이블 소스 태그가 이 build와 다르면 시작 거부(브리지·C++ 파일 태그는 기록만, 다른 장비 build 허용). `--stop-on-error`: 리플레이 고유 결함만 `filtered`, 시간 초과·파일 오류 3번 뒤나 그 밖의 오류는 그 줄 `error` 뒤 멈춤, `desync`는 첫 발생에 그 줄 기록 없이 멈춤(코디네이터 해석 K560), 다시 재생한 줄이 같은 사유로 연속 3번 `filtered`면 기록 없이 멈춤.
  - 종료 코드: `relabel` 0 = 목록 전부 끝남, 1 = 남은 판 있음(`--limit`), 2 = 멈춤(판 오류·연속 멈춤·C++ 없음·인자·목록 오류), 3 = 잠금 잃음. `build` 0 = 게시됨·이미 게시, 1 = 멈춤(줄 오류·`desync`·연속 멈춤) 또는 게시 실패, 2 = 시작 전 거부(재레이블 안 끝남·`parts.json` 불일치·C++ 없음·인자·버전 대조) 또는 도중 줄 단위가 아닌 예외(작업·게시 폴더 쓰기 `OSError` 등, 메시지에 재개 방법), 3 = 잠금 잃음.
  - 멈췄을 때: 오류 메시지의 원인(C++ 라이브러리·브리지·OpenBW 빌드·맵 사전계산·교사·리플레이)을 확인해 고친 뒤 같은 명령을 다시 실행 → 기록 안 된 첫 판부터 이어 감(인자·목록 오류 메시지에는 재개 안내 없음). 연속 멈춤이면 build 기록·`launcher.log`에서 그 판들을 먼저 봄. 잠금 잃음은 다른 장비가 가져간 것이므로 그 장비 진행을 확인.
- 옛 라운드 판 생성 plan(기록용: Checkpoint 1·모델 2 경로 옛 라운드 방식, `--dagger` 인자는 삭제됨, 아래 600 폭 seed는 새 라운드에 쓰지 않음): `python tools/eval/rush_check_plan.py --dagger --round R [--half] [--checkpoint <ckpt>]` → `config/plans/dagger_r<R>.toml`(기본 모델 `checkpoints/bc-mix-e10/ckpt-1053` stochastic, 10분 상한, 리플레이 저장).
  - 기본 러시 4상대 × 2맵 × 40 + 운영형 5상대 × 2맵 × 28 = 600판, `--half` × 20·× 14 = 300판.
  - seed 판 번호는 라운드마다 600 폭: 라운드 R은 n = (R − 1) × 600 + 1부터(2라운드 `--half` 601..900). 다른 plan(`--out-dir` 안 전부)과 겹침 검사.
- 기억 기록 `--memory-log`(모델 2 경로 [041-R29](../spec/2026_10_15_22_24_041-imitation-learning.md) ④, [041-R28](../spec/2026_10_15_22_24_041-imitation-learning.md) ①): plan에 `memory_log = true`. 기억에 기록하는 결정마다 (라이브 관측 프레임, action, delay bucket, 선택 유닛 id)를 `memory/g<id>.jsonl`(평가 job은 `<stage>/memory/`, `replays/g<id>.rep` 옆, 다시 둔 판은 덮어씀)에. 끝 줄(결정 수·마지막 프레임·자기 플레이어 id)은 `GameEnd` 때만(오류·끊김이면 없음 → 재레이블 incomplete). 기본 꺼짐, `save_replay` 필요, 판마다 모델 플레이어 하나.
- 재레이블: 옛 `uranium-replay build --src dagger --relabel terran_react --records … --until-frame 11520 --time-limit 14400`은 삭제. 새 build에 `--relabel`·`--records` 인자가 없어 이관 안 됨(영역 ②). 아래 설명은 옛 동작 기록.
  - 레이블 = 테란 시점 관측에 그림자로 돌린 [021-R8](../spec/2026_10_15_22_24_021-opponent-pool.md) 교사 명령(라이브 프레임 L의 재생 프레임 L − 2를 먹이고 명령은 L + 2). 모델 명령은 디싱크 검사만. 5분 미만 판도 씀. records에 `relabel`.
- 기억 붙이기 `--memory-log <판 생성 폴더>/memory`(041-R28, 재레이블 없는 build에도 가능 → 분기 줄기): 스텝마다 [040-R22](../spec/2026_10_15_22_24_040-replay-dataset.md) `memory_action`(shard schema 7).
  - 스텝 i 관측(재생 프레임 obs_i) = 라이브 live_i = obs_i + 2(게임 시작 1은 1). live_{i−1} ≤ L < live_i인 모델 결정이 순서대로(그 관측에서 내린 결정은 다음 스텝).
  - 판 전체 비움: 기록 없음, 끝 줄 없음, 끝 줄 플레이어가 이 시점 아님(`other_player`), 끝 프레임이 리플레이 길이와 8프레임 넘게 다름, 선택 유닛이 재생 프레임(L − 2) 자기 유닛 아닌 결정 > 1%. records `memory`: `status` ok·missing·incomplete·other_player·unit_mismatch, `reason`, `decisions`·`checked`·`mismatched`.
  - 리플레이 파일 이름으로 기록을 찾음 → 같은 이름 리플레이가 둘이면 거부: plan(stage) 폴더 하나씩 build.
  - records에 남은 시점은 상태와 무관하게 끝난 것으로 봄 → 고쳐 다시 build하면 새 records·shard 폴더.
- ignored 테스트(옛 `cargo test -p uranium-replay --lib relabel_*`: 재레이블 결정성·교사 레이블 일치율): 삭제, 이관 안 됨.
- 모델 2 경로 라운드(041-R29 ④):
  - plan `python tools/eval/rush_check_plan.py --dagger --round R [--half] --memory-log --checkpoint <ckpt> --out config/plans/dagger_m2_r<R>.toml`. seed는 Checkpoint 1 경로 같은 라운드와 같음(겹침 검사에서 같은 라운드 `dagger_r<R>.toml`만 뺌 → 이 파일이 생긴 뒤 `dagger_r<R>.toml`을 다시 만들려면 `--out-dir`을 따로).
  - 판 생성 job의 `<stage>/{replays,memory}`를 `<shared>/datasets/replays/raw/dagger_m2/r<R>/`로 복사.
  - 재레이블 `--out <shared>/datasets/replays/shards/dagger_m2/r<R> --records <shared>/datasets/replays/records/dagger_m2/dagger_r<R>.jsonl --memory-log <raw>/memory`(records 폴더를 따로 둬 Checkpoint 1 records와 분리) → `python -m uranium manifest <shared>/datasets/replays/shards/dagger_m2`.
  - 학습 설정 `config/bc_m2_dagger_r<R>.toml`(`chain_start_sources = ["botgen"]`, `keep_sources = ["botgen", "dagger"]`: shard 출처 태그는 `dagger`). 몫 이관 안 됨 `mix-fractions --teacher-share <몫>`(r1 실현 몫 0.5954).
  - `mix-fractions`는 교사(+ dagger) 몫을 `--teacher-share`(없으면 0.5) ± 3%로 판정(출력 `s2_mix.teacher_share_target`; `bc-epoch`의 `s2_mix`는 늘 0.5 기준).
  - 데이터: 사람 4출처 + `botgen` + `dagger_m2`만(`replays/shards/dagger` 제외).

### 그림자 재레이블 terran_tp ([022-R9](../spec/2026_11_14_08_18_022-matchup-teacher.md), 041-R22)
- 삭제된 `uranium-replay build <모델 판 폴더> --src dagger --relabel terran_tp --games <판 생성 폴더>/games.jsonl ...`(`--games` 필수, 나머지는 `terran_react` 재레이블과 같음, shard `dagger_m2/t<R>`).
- 모델(players[0]) 시점만(TvT 상대 시점 제외). 상대 로비 종족은 리플레이 헤더가 아니라 games.jsonl.
- 재생 없이 `filtered`(이유 `lobby Zerg opponent ...`·`lobby Random opponent ...`·`no games.jsonl line ...` 등): 저그([022-AC3](../spec/2026_11_14_08_18_022-matchup-teacher.md))·Random(022-R2, 저그로 나온 판 포함), games.jsonl 줄 없음, 로비·헤더 종족 다름, players[0] 이름(`p0-...`·`uranium-p0`)이 정확히 하나가 아님, players[0] 로비 종족이 테란 아님.
- 게임 id는 파일 이름(`g<id>.rep`, `g<id>-s<seed>-p0.rep`)에서 → 같은 id 두 파일이면 시작 안 함(plan(stage) 폴더 하나씩).
- ignored 테스트(옛 `relabel_of_a_tp_teacher`, 일치율 ≥ 95%, 022-AC3): 삭제, 이관 안 됨.

### 자기 판 증류 ([spec 044](../spec/2026_11_14_08_18_044-self-game-distillation.md), [041-R31](../spec/2026_10_15_22_24_041-imitation-learning.md))
- 판 생성 plan([044-R1](../spec/2026_11_14_08_18_044-self-game-distillation.md)): `python tools/eval/rush_check_plan.py --distill --round R [--half] --checkpoint <ckpt>` → `config/plans/distill_m2_d<R>.toml`(plan 이름 `distill-m2-d<R>`). 기본 체크포인트 없음(d1 = 041-R29 ④ 선택 S, d2 = d1 모델).
  - 모델 stochastic 대 T0 표준 프로토스 2맵 × 120 + T0 표준 테란 2맵 × 60 + T1 UAlbertaBot P·Stardust·UAlbertaBot T·Iron 각 2맵 × 30 = 600판, `--half`(d2) 블록마다 절반 = 300판.
  - 종족 고정, 10분 상한, 리플레이 저장, `memory_log` 늘 켬(`--memory-log`는 받아도 같음). T1은 [050-R9](../spec/2026_10_15_22_24_050-evaluation.md) T1 규칙(NDEBUG 해시, 상대 크래시 판 무효).
  - seed `splitmix64(80,000 + n) >> 32`, 라운드마다 600 폭(d2 `--half` n = 601..900). botgen·점검·dagger seed, `--out-dir` 아래 하위 폴더까지 모든 plan(`config/plans/protocol/` 050-R9 템플릿, 특히 `t0_tp`)과 겹치면 멈춤.
- 결정 스텝 build([044-R2](../spec/2026_11_14_08_18_044-self-game-distillation.md), [040-R24](../spec/2026_10_15_22_24_040-replay-dataset.md)): 삭제된 `uranium-replay build <raw>/replays --src distill --memory-log <raw>/memory --until-frame 14400 --time-limit 14400 --out <shared>/datasets/replays/distill_pre/d<R> --records <records 폴더>/distill_d<R>.jsonl`
  - 스텝 = 게임 시작 관측 + 기록된 모델 결정마다 하나(재생 프레임 L − 2, NoOp 포함). 리플레이 명령은 040-R8 검사만. 라이브 1·3 결정은 둘 다 재생 1이라 한 스텝(보통 스텝 수 = 결정 수 − 1).
  - 레이블 칸 모두 `unknown`([044-R3](../spec/2026_11_14_08_18_044-self-game-distillation.md) 레이블러가 채움). 스텝 i `memory_action` = [obs_{i−1}, obs_i)의 결정(자기 결정은 다음 스텝 기억).
  - 041-R28 ④·⑤ 실패 시점(기록 없음·불완전·다른 플레이어(TvT 상대)·유닛 불일치)은 `filtered`(사유 `decision_log <status> …`).
  - 거부: `--memory-log`·BC shard 폴더 밖 `--out`·`--time-limit`·이름이 `distill`로 시작하는 records 중 하나라도 없음. `stage` B, APM·5분 기준 없음. records `memory.decision_steps` = 결정 프레임 스텝 수, `coverage`는 리플레이(모델) 명령 기준.
  - 레이블러와의 약속: 스텝 식별자 (`meta.replay_sha256`, `meta.perspective_slot`, `raw_frame.frame`), 판 안 프레임은 겹치지 않고 증가(첫 스텝 1, 라이브 = 프레임 + 2, 프레임 1은 라이브 1). 레이블러는 `action_label` 전체(delay 포함)만 바꾸고 `action_label.frame == raw_frame.frame` 유지, `raw_frame`·`privileged`·`memory_action`·`meta`(`src` = `distill`, `stage` = B, 결과) 그대로. 모든 스텝에 `memory_action` 있음.
  - d1 같은 큰 배치 전 표본 build 확인([044-R12](../spec/2026_11_14_08_18_044-self-game-distillation.md)): 옛 `cargo test -p uranium-replay --lib distill_shard_matches_its_logs`는 삭제, 이관 안 됨.
- 정책 레이블(044-R3, 040-R24): 삭제된 `python -m uranium distill-label --checkpoint <shared>/checkpoints/m2-s2e2/ckpt-11387 --mode sample --label-seed <s> --in <shared>/datasets/replays/distill_pre/d<R> --out <shared>/datasets/replays/shards/distill_m2/d<R> --records <records 폴더>/label_d<R>.jsonl [--config config/bc_m2.toml] [--backend cuda]` → `python -m uranium manifest <shared>/datasets/replays/shards/distill_m2`
  - 입력은 BC 로더(`uranium._core`)와 같음([030](../spec/2026_10_15_22_24_030-observation.md) feature·[034](../spec/2026_10_15_22_24_034-action-table.md) 마스크, 관측 전 `memory_action`으로 기억 기록·레이블은 기억에 안 씀, 맵 사전계산, `last_failed` 0). z·대칭·종족 가림·체인 시작 관측 없음, 시점 첫 스텝부터 core 상태 이음.
  - `--mode sample`: 스텝마다 분포에서 하나(온도 1, 헤드 순서·마스크는 라이브와 같음). 잡음은 (시점 seed, 스텝 프레임, 헤드 표집 순번, 열) 정수 해시(`uranium.distill.noise`, `label_policy.noise` = `rowhash-1`), 시점 seed는 `_core.distill_game_seed`(SHA-256 `044-R3/<replay_sha256>/<perspective_slot>/<label seed>`).
  - 레인 수·`micro_lanes`·`pad_entities`·`seq_len`과 무관하게 같은 레이블(CPU 비트 동일; GPU는 같은 배치 모양일 때만).
  - `--mode argmax`는 도구 옵션: BC shard 폴더 안 `--out` 거부.
  - 헤드 값 → [040](../spec/2026_10_15_22_24_040-replay-dataset.md) 레이블(delay = 버킷 하한, 선택 = 고른 순서 유닛 id, 대상 유닛 id, 위치 = 셀의 타일). 이어서 [040-R19](../spec/2026_10_15_22_24_040-replay-dataset.md) 무효 20% 필터(build와 같은 함수). 입력 파일마다 같은 상대 경로로 [040-R17](../spec/2026_10_15_22_24_040-replay-dataset.md) 검증 복사(`URANIUM_SHARD_STAGING_DIR`), records 줄 덧붙임.
  - records: 시점마다 한 줄(`status` written·filtered, 040-R19 수, `label_policy`: 체크포인트 경로·sha256, 방식, 레이블·시점 seed, 장치·정밀도, git 커밋, 무효 수, 설정·지문). 요약은 표준 출력과 `<records 이름>.summary.json`.
  - records 이름이 `distill`로 시작하면 거부. 모양이 build records와 달라(`status`) `dataset-stats`에 넣지 않음.
  - 새 records면 `--out`에 shard가 없어야 함. 기존 records를 주면 이어 함([044-R5](../spec/2026_11_14_08_18_044-self-game-distillation.md) ③ 보충, 멈춘 run): records에 있는 입력 파일은 건너뛰고 같은 체크포인트·방식·레이블 seed로(다르면 오류). 배치 모양·장치는 달라도 됨. 출력 파일이 이미 있는데 records 줄이 없으면 지우고 다시.
  - 입력 shard 머리(schema·feature·action·레이블러 버전)가 지금 build와 다르면 거부, 범위 밖 헤드 값은 오류. 보충 뒤 manifest 재생성.
- 학습 몫(044-R5): 설정 `config/bc_m2_distill_d<R>.toml`(`data.seed` d1 = 15·d2 = 16, `keep_sources = ["botgen", "dagger"]`, 증류 출처 `distill`은 `[data.subsample.fraction_by_source] distill`). 세기:
  이관 안 됨 `mix-fractions --config config/bc_m2_distill_d<R>.toml --share teacher=0.45,distill=0.2 --dataset-group replays/shards/stardata,replays/shards/community,replays/shards/scr_ladder,replays/shards/personal --dataset-group replays/shards/botgen,replays/shards/dagger_m2,replays/shards/distill_m2`
  - 교사 + dagger 전부(epoch = 교사 스텝 / 0.45), 증류는 epoch 20%에 가장 가까운 게임 수(모자라면 전부 = 1.0), 사람은 나머지 35%를 [041-R26](../spec/2026_10_15_22_24_041-imitation-learning.md) 종족 비율로.
  - 실패(0 아닌 코드): 세 몫(각 ± 3%p, `s2_mix.teacher_ok`·`s2_mix.sources.distill.ok`·`s2_mix.human.ok`)이나 사람 종족 비율(`race_ok`) 중 하나(증류 부족 포함).
  - 출력 `fractions`(사람 `fraction`·`fraction_by_race`), `source_fractions.fraction_by_source`, `s2.updates`·`s2_warmup`을 설정에 옮김. 자리 표시(0) 설정은 로더가 거부 → 세기는 `fraction_by_race`·`fraction_by_source` 두 표를 뺀 사본으로(증류 실행 스크립트 몫).
  - `--share` 없이 `fraction_by_source` 있는 설정은 거부. `bc-epoch`의 `s2_mix`는 교사 0.5 기준이라 증류 설정에서 `teacher_ok = false`(판정은 `mix-fractions --share`).
- 증류 부족 보충(044-R5 ③): 교사 + dagger를 줄이거나 작은 몫을 받지 않고 같은 라운드 증류 판을 더 둠.
  - `mix-fractions --share`가 ± 3%p 아래로 실패한 출처마다 `source_fractions.short.<출처>`(`missing_steps`, `steps_per_game`, `selected_share`, `extra_games` = 올림(모자란 스텝 ÷ 판당 스텝 ÷ 선택 몫)) + stderr 안내. 목표 아래지만 범위 안이면 `below_target`(참고, 보충 안 함). build `filtered` 비율만큼 더.
  - `python tools/eval/rush_check_plan.py --distill --round R --extra N --part K --checkpoint <그 라운드 모델>`(N은 20의 배수로 올림, 044-R1 구성 비율, `config/plans/distill_m2_d<R>_x<K>.toml`, seed 게임 번호 100,000 + (R − 1) × 10,000 + (K − 1) × 1,000 + i, 라운드 판(n 1..6,000)·다른 plan과 겹침 검사).
  - 같은 라운드 `raw/distill/d<R>/`·`distill_pre/d<R>`·`shards/distill_m2/d<R>`로 build·레이블 → 몫 다시 셈.

### 교사 라운드 t1 (044-R8)
- 증류 라운드 뒤(d1 뒤, d2를 했으면 d2 뒤) 한 번, [044-R6](../spec/2026_11_14_08_18_044-self-game-distillation.md) 규칙으로 판정.
- 자기 판 plan(022-R12): `python tools/eval/rush_check_plan.py --teacher-round --checkpoint <그 라운드 모델>` → `config/plans/dagger_m2_t1.toml`(plan 이름 `dagger-m2-t1`, `--round`·`--half` 없음).
  - T0 표준 프로토스 2맵 × 60 + T0 표준 테란 2맵 × 30 + T1 UAlbertaBot P·Stardust·UAlbertaBot T·Iron 2맵 × 15 = 300판. 종족 고정, 10분 상한, 리플레이 저장, `memory_log` 늘 켬, `zero_last_failed = false`, 기본 체크포인트 없음.
  - seed `splitmix64(3,000,000 + n) >> 32`, n = 1..300(블록 1..600 예약). 모든 plan·botgen·점검·DAgger·증류 블록·증류 보충·022 botgen 보충·교사 개발 seed와 겹치면 멈춤(`--teacher-tp`·`--botgen-tp`도 이 블록을 피함).
  - build: 그림자 재레이블(`--games <판 생성 폴더>/games.jsonl`, `--memory-log <판 생성 폴더>/memory`, `--until-frame 14400 --time-limit 14400`) → `dagger_m2/t1`.
- 몫: 증류 없음(교사 + dagger 65 / 사람 35). 이관 안 됨 `mix-fractions --config <t1 설정> --teacher-share 0.65 --teacher-races Z=0.5,P=0.3,T=0.2`. 데이터 사람 4출처 + `botgen`(021-R8·022 교사) + `dagger_m2`(r1·r2·r3·t1), `distill_m2` 제외(`--teacher-races`를 `--share` 없이 쓰면 증류 게임 있는 데이터 거부).
  - `--teacher-races`(022-R12, [AMB-022-7](../spec/README.md); 세 종족·합 1, `--share`와 병용 가능): 교사 + dagger 게임을 줄이지 않고 그 안 종족별 몫 판정(`s2_mix.teacher_races`, 각 ± 3%p).
  - 출력 `teacher_races`: 종족별·출처별 스텝, `anchor`(몫 대비 스텝 최다 종족)와 기준 목표 스텝, 실패 종족 `short.<종족>`(모자란 스텝, 판당 스텝·선택 몫, 판 수 추정; 범위 안 미달은 `below_target`), 프로토스·테란 부족 시 `extra_botgen_tp`(종족별 보충 판 수, 16의 배수 올림, 다른 종족 보충 뒤 범위 밖으로 밀리는 종족 포함). stderr 안내(`--botgen-tp --extra-p N --extra-t M`) + 0 아닌 코드.
  - 보충은 위 `--botgen-tp --extra-p N --extra-t M --part K` → build → 다시 셈. `teacher_races.after_top_up` = 보충 뒤 예상 스텝·몫·판정, `--part` 나눔(한 번 992판까지).
  - `teacher_races.warnings`·stderr `WARNING`(보충해도 ± 3%p 불가, 992판 초과, 저그 부족(프로토스·테란 보충으로 못 올림)): 그대로 두지 말고 보고.
- 학습 설정 `config/bc_m2_teacher_t1.toml`(자리 표시: 시작 = 마지막 증류 라운드의 마지막 체크포인트, `data.seed` 16(d2를 했으면 17), 몫·`[steps]`은 위 세기로, 이전 증류 데이터 제외).
- 판정 `python tools/eval/distill_verdict.py --round t1 ...`(`pass`·`stop`, S = r2 `m2-dagger-r2/ckpt-1408`의 job), 측정 지점 `t1`(run `m2-teacher-t1`). 통과하면 t1이 D(RL 출발점), 지점 `D` = run `m2-teacher-t1`.

## 5. 분기 게임·경로 측정

`branch_plan.py`·`branch_collect.py`·`explore_plan.py`·`per_action*.py`·`diag`, 모델 plan 단계는 삭제(P3.7)돼 없음 — 줄기·분기·탐색 판 절차는 기록용, 이관 안 됨. `eval-worker`·`eval-status`·`protocol.py`·`tables.py`는 있음.

### 단계 ② 지는 상황 분기 `python -m uranium branch` ([051-R17](../spec/2026_11_12_12_39_051-branch-games.md), R18)
- job 폴더(`--job`, 상대 경로는 공용 드라이브 기준) = 평가 작업 폴더([020-R15](../spec/2026_10_15_22_24_020-env-orchestration.md)): `job.json`(체크포인트·상대·칸당 줄기·반복), `job.toml`(단계 목록, plan 단계가 덧붙임), `hosts.toml`(`init --hosts`, 없으면 `URANIUM_HOSTS_FILE` 복사), 단계 폴더 `trunk-s<k>`·`branch-s<k>`(각 `plan.toml`·`info.json`, 합친 판 기록·리플레이·`acts/`·`states/`), 평가 작업 원장 `games/`·`results/`·`inflight/`·`logs/`(추론 서버 로그).
- 순서: `init --checkpoint <ckpt> --hosts <hosts.toml> [--sample]` → `trunk-plan` → `python -m uranium eval-worker --job <job> --backend <b> --priority <n> [--infer-listen <host:port>] [--infer-public <host>]` → `points`(모자라면 `trunk-plan` → `eval-worker` 다시) → `branch-plan [--verify-first n]` → `eval-worker` → `collect`(`points.jsonl`·`branches.jsonl`·`summary.md`). `points`·`collect`·`status`는 먼저 `eval-status`와 같은 합친 기록을 다시 씀.
- `--sample`: 줄기 n = 991·992 두 판, 반복 1([051-AC9](../spec/2026_11_12_12_39_051-branch-games.md)).
- `eval-worker` 모델 추론: 권한을 쥔 동안 체크포인트 하나의 추론 서버 하위 프로세스(`--infer-listen` 기본 = 에이전트 listen 호스트:7793), 그 체크포인트 판이 끝나면 내리고 권한을 놓음(다음 체크포인트는 다음 권한). 포트가 겹치면 `--infer-listen`으로 다른 주소. 모델을 못 올리면 그 단계 판 없이 종료 코드 1([020-R15](../spec/2026_10_15_22_24_020-env-orchestration.md) ②), 올린 뒤 warm-up 시간은 판 기록 `infer_warmup_s`. 다른 PC hostd를 쓰면 `--infer-public`에 이 PC LAN 주소.
- 기록: `acts/g<판>-a<시도>-p<players 인덱스>.jsonl`, `states/g<판>-a<시도>-o<관측>.state`(판·시도는 plan 판 번호·평가 작업 시도 번호).
- C++ 라이브러리 ABI 3(`ur_fnv1a64` 추가): 이 커밋부터 모든 장비 `tools/cpp/build.sh`(Windows `build.ps1`) 다시 빌드, 옛 빌드는 로드 때 "ABI version 2, expected 3"로 거부.

### 분기 게임 줄기 판 build ([051-R13](../spec/2026_11_12_12_39_051-branch-games.md) ④)
- 삭제된 `uranium-replay build <job>/<단계>/replays --src branch --out <shared>/eval/branch-<날짜>/shards/trunks --records <shared>/eval/branch-<날짜>/build/branch_build.jsonl --memory-log <job>/<단계>/acts --time-limit 11568`(재레이블 없음, 레이블은 리플레이 명령 그대로)
- 거부: `--time-limit` 없음(줄기 plan `max_frames` = H + 48, 줄기는 모두 시간 상한으로 끝나 없으면 [040-R8](../spec/2026_10_15_22_24_040-replay-dataset.md) 디싱크 검사가 시점을 버릴 수 있음), records 이름이 `branch`로 시작하지 않음(이어 하기 검사), records 폴더가 `branches.jsonl`·`points.jsonl`이 있는 [051-R12](../spec/2026_11_12_12_39_051-branch-games.md) 출력 폴더. records는 자기 폴더(`build/`, 미리 만듦).
- 스텝 기억을 라이브 세션 것으로 채우고, 기록된 결정마다(NoOp 포함) 재생 프레임 L − 2에 관측·기억 전용 스텝(`unknown` 레이블, BC 가중치 0, delay는 다음 스텝까지·마지막은 판 끝까지, records `memory.decision_steps`)을 더해 결정 시점 덤프 행 보장([041-R28](../spec/2026_10_15_22_24_041-imitation-learning.md)).
- BC 학습 데이터 아님: 재레이블 없는 `--memory-log`는 `--src branch`만, BC shard 폴더(`<shared>/datasets/replays/shards`) 밖 `--out` 필수(APM·5분 기준 없음).
- 기록 파일: `g<id>.jsonl`이 있으면 그것, 없으면 [051-R2](../spec/2026_11_12_12_39_051-branch-games.md) 행동 기록 `g<id>-p<players 인덱스>.jsonl`(T0 세션 기록은 건너뜀), 시점 BWAPI 플레이어 = 끝 줄 플레이어인 기록. 정렬·판 단위 전부 아니면 없음·유닛 확인·records `memory`는 DAgger 재레이블과 같음. 기록이 다른 플레이어 것인 관점(테란전 상대)은 쓰지 않음(records `filtered`, 053-R5).
- 분석: `python -m uranium diag plan-branch --dir <shared>/eval/branch-<날짜> [--dump <줄기 plan-dump> --s0 <plan-s0 폴더>] [--q-head <머리>]` → `<dir>/analysis/plan-branch.md`·`analysis.json`(짝 효과·줄기 bootstrap·split-half, M3u·M2c, 무효·거절·missed·희석; `--help`).
  - `--q-head`: M3u 채점 머리. 기본 = 예측기에 `held_8m` 머리가 있으면 그것, 없으면 `scv8`(S0b)([051-R13](../spec/2026_11_12_12_39_051-branch-games.md) ②). `--m3u-outcome`(비교할 분기 측정 결과, 기본 `held_8m`)과 다름. 분기 결과 `held_8m`은 기록된 `metrics.held_8m` 대신 `metrics.scv_8m`과 `end`(결과·끝 프레임)로 다시 셈(050-R6 ③, 8:00 전 승 = 1; 옛 세션 코드는 `scv_8m ≥ 8`만 봄).

### 분기 게임 B1 실행 순서 ([spec 051](../spec/2026_11_12_12_39_051-branch-games.md))
- B1 체크포인트 `m2-gn-t1e2/ckpt-2844`([051-R1](../spec/2026_11_12_12_39_051-branch-games.md) ②, 사용자 결정 2026-11-17, `config/branch_b1.toml`). 누출 수정 최종 가중치 F가 다르면 S0b·줄기 덤프를 F로 다시(게임은 그대로).
- 기호: `<S>` = `URANIUM_SHARED_DIR`, `<D>` = 실행 날짜, `<T>` = `eval/branch-b1-<D>/trunks`(줄기 job, 공용 드라이브 기준), `<O>` = `<S>/eval/branch-b1-<D>`(분기 job = 051-R12 출력 폴더).
- 줄기·분기 판을 두는 모든 PC는 같은 커밋의 hostd·에이전트·C++ 라이브러리.
- 경로 측정([050-R9](../spec/2026_10_15_22_24_050-evaluation.md)) 게임과 hostd 자리·추론 GPU 공유 금지([051-R14](../spec/2026_11_12_12_39_051-branch-games.md)): 측정 전에 분기 작업자를 Ctrl+C 한 번으로 멈추고, 끝나면 같은 명령으로 재시작(남은 판부터).
1. 줄기 plan(아무 PC, venv python): `python tools/eval/branch_plan.py trunk --config config/branch_b1.toml --out <S>/<T>/plans/01-trunk.toml`(맵마다 첫 목표 적중 10·빗나감 10, stage `branch-b1-trunk`). `<S>/<T>/job.toml`: `stages = ["plans/01-trunk.toml"]`, `hosts = "hosts.toml"`, hosts는 경로 측정과 겹치지 않는 게임 호스트(`[[host]] addr = "<LAN 주소>:<포트>"`, `max_games`).
2. 줄기 판(추론 PC): `python -m uranium eval-worker --job <T> --priority <n> [--backend cuda|rocm]`(게임 호스트마다 hostd, 그 PC hostd를 띄우면 `--local-hostd`·`--hostd`) → `python -m uranium eval-status --job <T>`(병합 `games.jsonl`·`results.jsonl`). 40판 GPU 약 0.5시간.
3. 시점·분기 plan(아무 PC): `python tools/eval/branch_plan.py branches --trunk-job <T> --stage branch-b1-trunk --config config/branch_b1.toml --out <O> --hosts hosts.toml --replacements <S>/<T>/plans/02-trunk-r.toml`
   - `--trunk-job`·`branch_collect.py --job`은 있으면 그대로, 없으면 공용 드라이브 기준.
   - 출력 `<O>/points.jsonl`·`plans/branches_plan.jsonl`·`plans/<이름>.toml`·`branch_plan.json`(쓴 줄기·뺀 이유·칸)·`job.toml`, hosts는 `<O>/hosts.toml`에 따로.
   - 첫 시점이 2:45 뒤라 두 규칙이 같은 결정에 걸리면 둘째 시점은 첫 시점 + 30초 이상 첫 결정으로(`b1-p2`의 `after_rule = "b1-p1"`, `after_s = 30`).
   - 둘째 시점이 4:00 전에 없거나(`rule did not fire`) 다른 검사에 걸린 줄기는 교체, (맵, 조건) 칸이 모자라면 교체 plan 작성 → `<T>/job.toml` `stages`에 덧붙여 2번 재실행(남은 판만) → 3번을 모든 줄기 stage(`--stage branch-b1-trunk --stage branch-b1-trunk-r ...`)와 새 `--replacements <S>/<T>/plans/03-trunk-r2.toml`로 재실행(교체 stage 이름 `-r`, `-r2`, … 자동). 칸이 다 차면 교체 plan 없음.
4. 분기 판(추론 PC): `python -m uranium eval-worker --job eval/branch-b1-<D> --priority <n> [--backend ...]` → `python -m uranium eval-status --job eval/branch-b1-<D>` → `python tools/eval/branch_collect.py --job eval/branch-b1-<D>`(`<O>/branches.jsonl`, `branch_collect.json`: 무효 사유별·대안별 수·빠진 판). plan 경로는 공용 드라이브 기준이라 작업자마다 `URANIUM_SHARED_DIR` 필요. 1,280판 4~6시간(경로 측정 틈에 나눠).
5. 줄기 shard(Linux CPU 호스트, 저장소 루트, `URANIUM_MAPS_DIR=<S>/datasets/replays/build/maps`, `mkdir -p <O>/build`): 줄기 stage마다 같은 `--out`·records로 삭제된 `uranium-replay build <S>/<T>/<stage>/replays --src branch --out <O>/shards/trunks --records <O>/build/branch_build.jsonl --memory-log <S>/<T>/<stage>/acts --time-limit 11568 --jobs 4`. shard는 출처 폴더 아래 한 단계(`<O>/shards/trunks/shard_*.bin.zst`)여야 덤프가 `--shards <O>/shards`로 읽음(`<O>/shards`에 바로 쓰면 [040-R13](../spec/2026_10_15_22_24_040-replay-dataset.md) 깊이 검사로 거부).
6. 덤프(CPU로 충분): `python -m uranium diag plan-dump --checkpoint <S>/checkpoints/m2-gn-t1e2/ckpt-2844 --shards <O>/shards --splits train,val,test --config config/bc.toml --backend cpu --out <O>/dump`. 기본 `--splits val,test`는 줄기 대부분을 뺌(manifest 없는 줄기 shard는 모두 `train`) → 셋 다 줌. 줄기 4판 CPU 약 2분 반.
7. 분석: `python -m uranium diag plan-branch --dir <O> --dump <O>/dump --s0 <S>/eval/jepa-plan-feas-<날짜>/s0b`(`--s0` = S0b 예측기 A `models/A_k8.pt`·`A_k32.pt`가 있는 `plan-s0` 출력 폴더, B1 체크포인트 `m2-gn-t1e2/ckpt-2844`로 다시 학습한 것 — 아래 "둘째 실행 S0b" 끝. 11-12 S0b(`m2-s1/ckpt-39096`)는 sha256이 달라 쓰지 않음) → `<O>/analysis/plan-branch.md`·`analysis.json`, 리포트 `docs/report/experiment/<YYYY_MM_DD_HH_mm>_branch_b1.md`([051-AC7](../spec/2026_11_12_12_39_051-branch-games.md)).
- [051-AC6](../spec/2026_11_12_12_39_051-branch-games.md) 작은 확인(Linux CPU 호스트 하나, CPU 추론): 1번에 `--hit 1 --miss 0`(맵마다 1판), 3번에 `--hit 1 --miss 0 --alts none,force_bunker --repeats 1 --verify-state`, 작업자 `--backend cpu --local-hostd <주소> --hostd`(모델 단계는 모델 추론 이관 뒤).
  - `--verify-state`는 plan 판 모두에 앞부분 추론을 켬 → B1 본 plan에는 주지 않음(시험은 판 1~2개 stage 따로).
  - 여러 판이 한 배치면 앞부분 추론 배치 구성이 줄기와 달라 `state_check`가 비트 일치 안 할 수 있음(3판 동시 최대 차이 1e-6~1e-5, 혼자 `--max-batch 1`이면 일치).
  - 8:00 판 하나 약 1분(3판 동시, 앞부분 추론 포함 1~1.5분). 확인 기록 `<S>/eval/branch-ac6-20261113/`.

### 분기 게임 B2 ([051-R16](../spec/2026_11_12_12_39_051-branch-games.md))
- 설정 `config/branch_b2.toml`: F `m2-teacher-t2/ckpt-3258`, 12:00(`max_frames` 17,328), 줄기 100(T0 저그 표준 25·`zerg_rush` 25·프로토스 30·테란 20, 맵 반반), 시점 3개(3:00~8:00 열린 운영 행동 ≥ 3, `after_gap` 60초), 대안 `none`·`top1`~`top3`(줄기 `policy_top`의 운영 행동 순위 강제), 반복 2.
- B1 순서와 같고 다른 점만:
  - B1 1번(줄기 plan): `python tools/eval/branch_plan.py trunk --config config/branch_b2.toml --out <S>/<T>/plans/01-trunk.toml [--games N --first n]`. seed는 B2 블록(키 9,000,000, 줄기·교체 n = 1..990), 표본은 `--games 2 --first 991`. `--hit`·`--miss`·`--exclude-job`은 B1 전용.
  - B1 3번(시점·분기 plan): `branch_plan.py branches --config config/branch_b2.toml --stage branch-b2-trunk ... [--games N]`(표본은 줄기와 같은 `--games`). 칸은 (맵, 상대), 교체 plan은 블록 앞에서부터 줄기 job이 쓰지 않은 seed. 순위 대안은 시점마다 규칙이 다르고(`branches_plan.jsonl` `alt.rules`), 열린 운영 행동이 모자라면 빠짐(`branch_plan.json` `dropped`).
  - B1 4번: `branch_collect.py`가 `labels`(053-R2)·`ops`(052, `inc_10m`)·`own_horizon`(12:00 내 상태)을 더함.
  - B1 5번: 줄기 build `--time-limit 17328`.
  - B1 6번: 덤프 체크포인트는 F `m2-teacher-t2/ckpt-3258`.
  - B1 7번: 짝 효과만이면 `--outcomes held_8m,held_s,labels.alive_10m,labels.win,ops.inc_10m,end.before_horizon --own-samples t60,t120,t240,horizon`. M3u·M2c의 강제 행동은 시점마다 그 분기 규칙의 행동.

### 탐색 판 ([spec 054](../spec/2026_11_18_08_58_054-exploration-games.md))
- plan(venv python): `python tools/eval/explore_plan.py --checkpoint <F> --zero-last-failed <true|false> --surrender <off|shadow|on> [--games 1000 --first 1 --name explore-pilot --out <파일>]`. 두 설정은 F의 050 평가 plan 값([054-R1](../spec/2026_11_18_08_58_054-exploration-games.md)), 기본값 없음.
- 상대 몫·맵 반반은 판 수에 맞춰 최대 나머지로 반올림(160의 배수면 정확). 시드는 탐색 블록(키 7,000,000, 게임 번호 1~10,100), 다음 plan은 `--first`를 앞 plan 뒤로.
- plan `[explore]`([020-R22](../spec/2026_10_15_22_24_020-env-orchestration.md) ⑤)이 있으면 `players[0]` 모델 세션이 판 시드로 시점 3개를 정하고 행동 기록 줄 `explore`, 끝 줄 `explore`(`taus`·`missed`), 세션 결과 `explore`를 남긴다. 실행은 평가 작업(`python -m uranium eval-worker --job <job>`), 경로 측정과 hostd 자리·추론 GPU 공유 금지([054-R7](../spec/2026_11_18_08_58_054-exploration-games.md)).

### 경로 측정·결정 단위 측정
- 경로 측정 프로토콜(050-R9, [measurement_protocol](measurement_protocol.md)): Checkpoint 1 job 재집계 `python tools/eval/protocol.py tables --lineage ck1 --point <지점>`, 새 평가 job `python tools/eval/protocol.py job --lineage <ck1|m2> --point <지점> --checkpoint <ckpt> --metrics <지표,...> --job <이름>`, 결과 표 `python tools/eval/tables.py <job>... [--json <파일>]`(러시·운영형·T1·승률; 명령 스트림 `python -m uranium cmddump`), 교사 보관분 행동별 채점(`per_action.py`·`per_action_table.py`는 삭제, 이관 안 됨). 호스트 목록 git 미추적 `tools/eval/hosts.toml`(예시 `hosts.example.toml`).
- 결정 단위 측정(G0, 분석 전용):
  - 저장된 레이블·관측 덤프 생성기(옛 `uranium-replay granularity <shard 폴더…>`): 삭제, 이관 안 됨. 기존 `.jsonl.gz`만 아래 표로.
  - 리플레이 자체 명령 덤프(옛 `granularity --replays`): 같음, 이관 안 됨.
  - 표: `python tools/eval/granularity.py --human … --teacher <dump> <plan> --model <dump> <plan> <job 폴더> <stage 번호> --out <md> --json <json>`(2:30~4:30 지연 분포·12기 포화율·같은 프레임 연타·SCV 미세 조작·명령 빈도, venv python, plan 판은 시드 조건으로 이른/늦은).
  - 결과·12기 포화·사람 러시 규칙·막음 구분: [model2](../report/plan/2026_11_09_22_18_model2.md) 3절. 지연 = 다음 명령 레이블까지 프레임, 연타 = 앞 레이블 뒤 2프레임 이내, 명령 빈도 = 창 안 1,000프레임당 레이블.
  - SCV 미세 조작: 본진 근처 적 병력이 있는 5초 구간마다 전투 명령(move·attack·smart·repair·hold·stop·patrol, 중립 유닛 우클릭은 채취) 받은 SCV 수, 벙커 완성 → 첫 탑승(Load_Unit·마린 벙커 우클릭), 첫 피격 → 첫 수리(Repair_Unit·SCV 벙커 우클릭, 창 안 없으면 censored).
  - plan 판: "이른" = 상대 첫 목표가 우리 본진인 seed 조건([050-R6](../spec/2026_10_15_22_24_050-evaluation.md)). 리플레이 이름 `g<n>`으로 seed(`seeds[n − 1]`, matchup 순)에 맞춤. `--opponents` 기본 `t0 zerg_rush,ualbertabot12poollings`(빈 값 = 전부).

## 6. 리플레이
옛 `uranium-replay`([spec 040](../spec/2026_10_15_22_24_040-replay-dataset.md), Rust 삭제)의 하위 명령 대응:
- `inspect`·`convert`·`check-screp`·`ophist`·`play`·`mapgen`·`roundtrip`: 이관 안 됨(CLI 없음). 헤더·명령 읽기는 라이브러리 `uranium.replay`(`header`·`cmd`·`container`·`chk`).
- `shard-stats <dir>`: 이관 안 됨.
- `python -m uranium cmddump <rep>...`: 리플레이마다 명령 스트림 JSON 한 줄(`tools/eval/tables.py`용).
  - 형식 `{"rep", "frames", "players": [{"id", "race"}], "cmds": [[frame, player, opcode, payload hex]]}`.
- `python -m uranium opsdump <rep>... --shards <048 shard 폴더> --cache <폴더> [--perspective <slot>] [--until-frame 14400] [--stride 8] [--field-check]`([052-R7](../spec/2026_11_13_17_19_052-ops-metrics.md)): 048 shard에서 우리 시점(세션 행 `slot`, 없으면 테란 플레이어마다)에서 8프레임마다 [052](../spec/2026_11_13_17_19_052-ops-metrics.md) `ops`·`rush_combat` 집계.
  - 시점마다 JSON 한 줄 `{"rep", "perspective", "frames", "ops", "rush_combat"}`, 실패면 둘 다 null + `error`. 10:00과 러시 전투 창 끝 중 늦은 쪽에서 끊음.
  - `--field-check`([052-AC2](../spec/2026_11_13_17_19_052-ops-metrics.md) 리허설): `field_check` = `depleted`(창 안 우리 SCV가 반납한 필드의 초기량 − 마지막 잔량 합), `fields`, `unknown_fields`, `scvs`(창 안 마지막 관측 SCV 수), `scvs_max`, `carrying`(마지막 관측 미네랄 운반 중), `lost_cargo`(운반 중 죽은 SCV마다 8). 기준 |`depleted` − 8 × `carrying` − `lost_cargo` − `mined`| ≤ 8 × `scvs_max`.
- `granularity` 덤프 생성기(옛 `uranium-replay granularity`)는 이관 안 됨. 기존 `.jsonl.gz`만 `tools/eval/granularity.py`가 읽음([5](#경로-측정결정-단위-측정)).
- `dataset-stats`: 이관 안 됨.
- `python -m uranium.shard.build --manifest <목록 TSV> --out <로컬 폴더> --work <로컬 폴더> [--root <기준>] [--check-rate N] [--part i/n] [--limit N] [--content-keys <표>] [--retry-skipped] [--publish <공용 경로>] [--allow-errors]`(048): 목록의 시점마다 재생 → 레이블 → shard 묶음. 옛 `--src`·`--records`·`--jobs`·`--parts`·`--ladder-records`·`--until-frame`·`--time-limit`·`--relabel`·`--memory-log`는 인자에 없음(`src`·시간 상한은 목록 열). 아래 세부는 옛 build 기록이라 새 build와 다를 수 있음.
  - 기본 출력 `<URANIUM_SHARED_DIR>/datasets/replays/shards/<src>`, 원본 `datasets/replays/raw/<src>/`([040-R13](../spec/2026_10_15_22_24_040-replay-dataset.md)), 맵 사전계산은 `URANIUM_MAPS_DIR`에 씀.
  - 쓰기([040-R17](../spec/2026_10_15_22_24_040-replay-dataset.md)): `URANIUM_SHARD_STAGING_DIR`(로컬) → 공용 경로 `<이름>.tmp` 복사·fsync → 캐시 없이 다시 읽은 SHA-256 일치 → rename. 불일치 3회 재시도, 실패하면 오류로 멈추고 로컬 사본 남김.
  - 승패 `result`([040-R8](../spec/2026_10_15_22_24_040-replay-dataset.md)): 브리지 승자 → 첫 LEAVE 이탈자 패배 → 기록 승자(`--ladder-records`, `--src scr_ladder`이면 기본 `datasets/replays/ladder/collect.jsonl`) → 판정 불가(0).
  - 재개: records 폴더에서 이름이 `<src>`로 시작하는 `.jsonl`을 모두 읽어 건너뜀. 표본·시험 records는 하위 폴더에.
  - 중복(040-R20): 같은 SHA-256 파일은 출처 전체 정렬 목록(`--part` 분할 전) 첫 파일만, 나머지 `duplicate file in this source (040-R20): same file as global index <n>`. 파트마다 출처 전체 크기 목록을 읽음. 일부 파트만 돌리면 원본이 안 돌린 파트에 있는 리플레이는 빠짐.
  - `config/map_exclude.toml` 맵(디싱크 10% 초과, [040-R16](../spec/2026_10_15_22_24_040-replay-dataset.md))은 재생 전 제외. 대상 맵은 넣을 수 없음.
  - 브리지와 C++ 라이브러리는 같은 커밋([011-R10](../spec/2026_10_15_22_24_011-bridge-openbw.md)).
- 자동화 의심 계정 명단([040-R28](../spec/2026_10_15_22_24_040-replay-dataset.md), 사람 출처 build 전 필수, 래더 수집 정지 뒤 한 번): `python -m uranium.shard.automation [--root <shared>] [--jobs N] [--sources <출처>...] [--limit N]` → `datasets/replays/build/hashes/automation_accounts.txt`·`automation_scanned.txt`, 근거 `datasets/replays/build/automation/`. 다시 돌리면 이미 훑은 파일(크기·수정 시각 같음)은 건너뜀. `--sources`는 이번에 훑을 출처만 고름: 명단은 늘 사람 출처 전부로 만들고, 안 훑은 파일이 남으면 쓰지 않음.
- 같은 판 판정 표([040-R20](../spec/2026_10_15_22_24_040-replay-dataset.md), 전체 build 전 한 장비에서 한 번): `python -m uranium.shard.build --manifest <전체 manifest> --out <로컬> --work <로컬> --limit 0 --content-keys <로컬 표>` → 공용 드라이브에 복사, 파트마다 그 표를 로컬로 받아 같은 `--content-keys`로(없으면 파트마다 manifest 전 파일을 다시 읽음).
- 교사·DAgger·증류·분기 build 옵션: [4](#4-교사dagger증류-데이터), [5](#5-분기-게임경로-측정).

## 7. BC

옛 모델 코드 삭제(P3.7)로 `python -m uranium`에 없는 명령 — 기록용, 이관 안 됨.
학습기·공급은 삭제(옛 `python -m uranium bc` + Rust 공급·실행 루프, [AMB-000-4](../spec/README.md)). 결과·경위: [m6_bc_eval](../report/experiment/2026_10_29_15_37_m6_bc_eval.md), [bc_ablation](../report/experiment/2026_10_29_15_37_bc_ablation.md), [m6_core_ablation](../report/experiment/2026_10_18_18_43_m6_core_ablation.md).

### bc 명령
`python -m uranium bc (--dataset <rel> | --shards <dir>)... (--out <ckpt> | --run <id> [--take-over]) [--backend cuda|rocm|cpu] [--core lstm|gtrxl] [--s2 | --stage s2] [--resume <ckpt> | --init <ckpt|run>] [--steps N]`
- 체크포인트([061-R10](../spec/2026_10_15_22_24_061-shared-storage.md)): `model.safetensors`(f32, 정책 버전 = 이 파일 SHA-256), `optim-main.safetensors`, `meta.json`, `train_state.json`, `run_ident.json`, `config/`.
- `--core` 기본 `gtrxl`([032-R17](../spec/2026_10_15_22_24_032-model-architecture.md); `bc`·`bc-profile`·`random-checkpoint`, 큐 `core`). LSTM 체크포인트는 `--core lstm`(코어가 다르면 읽을 때 오류).
- `--dataset replays/shards/<src>`는 manifest 검증, `--shards`는 안 함. 하위 폴더까지 읽음([041-R9](../spec/2026_10_15_22_24_041-imitation-learning.md)).
- `URANIUM_SHARED_LOCAL=1`([061-R12](../spec/2026_10_15_22_24_061-shared-storage.md)): `--dataset`을 캐시로 받지 않고 공용 경로에서 manifest 검증 후 바로 읽음(`uranium-train` `--dataset`도 같음).
- 폴더 배치([041-R13](../spec/2026_10_15_22_24_041-imitation-learning.md)): 출처 폴더(`<파트>/shard_*`) 또는 출처들의 상위 폴더(`<출처>/<파트>/shard_*`)만. 다른 깊이(출처 바로 아래 shard, 더 깊음, 혼합)는 파일 이름과 함께 오류. 파일 순서 키 `<출처>/<파트>/<파일>` → `--dataset`/`--shards`, 적은 순서, 출처별/상위 폴더, 저장 위치·대소문자와 무관하게 게임 순서·첫 배치·지문 같음. 같은 출처·파일 두 번(대소문자·링크만 다른 경로 포함)은 실패.
- `--run`([061](../spec/2026_10_15_22_24_061-shared-storage.md) run, `checkpoints/<id>/`): 잠금·heartbeat·push, 시작 시 `LATEST`에서 재개(데이터 위치 포함). 저장은 `checkpoint_every` update 또는 `checkpoint_minutes`마다, Ctrl+C는 저장 후 종료.
- 다른 PC 잠금(유효·만료 모두)이면 종료 코드 75. `--take-over`는 상대 PC가 멈춘 것을 확인한 뒤에만: 즉시 인수·경고, 상대가 살아 있으면 다음 heartbeat에서 push 없이 멈춤([061-R5](../spec/2026_10_15_22_24_061-shared-storage.md)).
- 단계: 기본 S1(전 소스 train 분할), `--s2`·`--stage s2` = 대상 맵 train 분할([041-R12](../spec/2026_10_15_22_24_041-imitation-learning.md)·R13). S2는 `--init`으로 가중치만([041-R4](../spec/2026_10_15_22_24_041-imitation-learning.md)). `--init <run>`은 `DONE`이 있어야 하고 `DONE`이 가리키는 마지막 체크포인트([061-R13](../spec/2026_10_15_22_24_061-shared-storage.md)). 길이 `config/bc.toml` `[steps]`([041-R14](../spec/2026_10_15_22_24_041-imitation-learning.md)).
- 같은 run을 큐 밖에서 `python -m uranium bc --run`으로 직접 돌리지 않음([8](#8-감시작업자)).
- 로그 `no_result_games` = 시작한 게임 중 판정 불가(`result_source = none`)로 value 가중치 0인 수([041-R7](../spec/2026_10_15_22_24_041-imitation-learning.md)).
- 하이퍼파라미터 `config/bc.toml`(GPU 메모리: `micro_lanes`, `pad_entities`, `grad_checkpointing`), 코어 비교 `config/bc_core_ablation.toml`, 보상 `config/reward.toml`. `grad_clip` = 전 파라미터 한 벡터 전역 L2 norm, 레인 그룹 gradient 합친 뒤 optimizer step 전 한 번([041-R3](../spec/2026_10_15_22_24_041-imitation-learning.md), RL `config/rl.toml`도 같음).

### 일부 게임만·혼합 몫 ([041-R21](../spec/2026_10_15_22_24_041-imitation-learning.md), [041-R26](../spec/2026_10_15_22_24_041-imitation-learning.md))
- 설정 `[data.subsample]`(`fraction` = 남길 몫, `keep_sources` = 통째로 두는 출처): 단계 선택 뒤 게임마다 `replay_sha256`·`data.seed` 해시로 고름. `bc`·`bc-epoch`·`feed-digest`가 같은 게임 → `[steps]`는 이관 안 됨 `bc-epoch --config <설정>` 값.
- `[data.subsample.fraction_by_race]` `T`·`P`·`Z` = 그 상대 종족 사람 게임 몫(없으면 `fraction`).
- `bc-epoch` 출력 `by_source`(단계별 출처·상대 종족별 게임·스텝). `[data.subsample]`이 있으면 `s2_mix`: 교사(`keep_sources`) 몫 50 ± 3%(`teacher_ok`), 사람 몫 안 종족 비율 대 S2 사람 데이터 비율 ± 3%p(`race_ok`).
- 이관 안 됨 `mix-fractions --config <혼합 설정> [--teacher-share 0.5]`: 설정의 `data.seed`·`keep_sources`로 두 조건을 맞추는 `fraction_by_race` 계산 + 그 값으로 센 S2 epoch(`[steps] s2`·warmup·`s2_mix`). seed마다 다시 셈(예 `config/bc_m2_mix_e1.toml`). 조건 불충족이면 0 아닌 코드.
  - 데이터: `--dataset`·`--shards`, `--dataset-group replays/shards/a,replays/shards/b`(manifest로 받거나 확인한 묶음), `--group a,b,c`(그대로 읽는 shard 폴더 묶음, 묶음마다 훑기 캐시 따로 → 사람 4출처와 교사를 나누면 교사 shard가 바뀌어도 사람 캐시 재사용, `bc-epoch`도 같음).
  - `--share`·`--teacher-races`: [4](#4-교사dagger증류-데이터).
- 체인 시작 관측([041-R30](../spec/2026_10_15_22_24_041-imitation-learning.md)): `[data] chain_start_sources = ["botgen"]`(허용 `botgen`·`dagger`) → 그 출처의 체인 스텝(프레임 ≤ 앞 스텝 + 1이고 앞 레이블이 NoOp 아님)은 체인 시작 스텝 RawFrame으로 관측(그 events 비우고, 체인 스텝 자신의 events는 다음 체인 아닌 스텝에). 레이블·delay·스텝 수·`[steps]` 그대로, 키가 있을 때만 설정 지문에(경로 2 `config/bc_m2_mix_e1.toml`).
  - 채점은 설정 키와 무관: `bc-eval --chain-start-sources botgen`. `tools/eval/per_action.py`는 기본 두 방식(기존 필드 = 현재 관측: Checkpoint 1 경로 연장 규칙 입력, 경로 2는 기록만; `chain_start` 블록: 경로 2 연장 규칙 입력, 041-R30 ⑤), `--chain-start none`이면 현재 관측만.
- 교사 경로 빈 파인튜닝: `python -m uranium bc --run bc-ft-empty-s1 --s2 --init <shared>/checkpoints/bc-s2e2-pt/ckpt-11387 --config config/bc_ft_empty.toml --dataset replays/shards/stardata --dataset replays/shards/community --dataset replays/shards/scr_ladder --dataset replays/shards/personal --backend rocm`(교사 파인튜닝은 `config/bc_ft_teacher.toml` + 교사 shard `--dataset`).

### 메모리·공급 환경변수
모두 batch 내용·순서를 바꾸지 않음 → 값이 다른 호스트끼리 같은 run 이어 하기 가능. 시작 줄 `{"prefetch": N, ...}`, `entity_chunk`·`pack_batch`·`micro_lanes`로 확인. 호스트별 값은 [1](#호스트-메모리-설정-env).
- `URANIUM_BC_PREFETCH`([041-R16](../spec/2026_10_15_22_24_041-imitation-learning.md), 기본 2): batch 하나 약 4 GB, 깊이 + 2개까지 메모리. Linux ROCm 호스트도 `URANIUM_MALLOC_MMAP_THRESHOLD=1048576`과 함께 2(최대 상주 약 10 → 6.3 GiB, 데이터 대기 0). `0` = 데이터 스레드 없이 batch 1개(대기 약 4~6초/update). 다음 레인 그룹 collate는 늘 작업 스레드에서 미리.
- `URANIUM_BC_FILE_AHEAD`([041-R16](../spec/2026_10_15_22_24_041-imitation-learning.md)·R32, 기본 0 = 끔, CUDA 호스트 2, Linux ROCm 호스트는 두지 않음(끔)): 다음 shard 파일의 압축 바이트만 읽기 스레드가 미리 읽어 두는 파일 수(디코드 안 함, 게임은 창 단위로 풀어 읽음). 켜면 압축 파일(하나당 수십 MB)이 그 수만큼 더 메모리에 있음. 시작 줄 `file_ahead`로 확인.
- 창 단위 로더 비교([041-R32·AC9](../spec/2026_10_15_22_24_041-imitation-learning.md)): 옛 `cargo test -p uranium-data --test window_loader`(Rust 로더 대 기준 구현 비트 비교)는 삭제, 이관 안 됨.
- `URANIUM_BC_ENTITY_CHUNK`([041-R17](../spec/2026_10_15_22_24_041-imitation-learning.md), 기본 0 = 끔, `torch.utils.checkpoint`), `URANIUM_BC_PACK_BATCH`([041-R18](../spec/2026_10_15_22_24_041-imitation-learning.md), 기본 0): Linux ROCm 호스트 `0`·`1`([AMB-041-8](../spec/README.md): 재계산 끄면 약 15% 빠름, 최악 모양 GPU 5.7 GiB; 16이면 1.8 GiB). 재계산 dropout 난수 열만 다름.
- `URANIUM_BC_MICRO_LANES`(041-R3, [AMB-041-7](../spec/README.md)): 한 번에 forward·backward하는 레인 수(없으면 설정 `micro_lanes`). CUDA 호스트 2, Linux ROCm 호스트 1. dropout 난수 묶음만 다름.
- `URANIUM_BC_FEED_THREADS`(기본 3): 레인별 feature 추출·레인 그룹 압축 해제 스레드. 늘리면 학습 스레드와 CPU를 다퉈 느려짐.
- `URANIUM_BC_PROFILE=1`: 구간별 시간 출력.

### 시작 검사·재개
- `--dataset` pull·검증은 파일마다 `[pull]`/`[verify]` 진행 줄을 stderr에(감시 30분 멈춤 판정 대비).
- 맵 사전계산: `URANIUM_MAPS_DIR` 필수(기본 없음). 시작 때(잠금 전) 고른 게임의 맵 해시마다 현재 버전 `<map_hash>.toml` 확인, 없으면 빠진 해시·게임 수 나열 후 실패. 로더도 오류. `bc-eval`·`label-check`도 같음. 라이브 에이전트는 투혼·서킷브레이커 사전계산이 없으면 세션 거부, 그 외 맵은 경고 후 채널 0([spec 031](../spec/2026_10_15_22_24_031-action-space.md)).
- shard 훑기 캐시: `<URANIUM_CACHE_DIR>/scans/scan-<지문>.json`(게임별 meta·스텝 수·privileged 없는 스텝 수). 지문 = 파일별 manifest SHA-256(없으면 크기·수정 시각). `bc`·`bc-eval`·`label-check`·`split-stats`·`bc-epoch` 공용.
- `--shards` 폴더(상위 폴더면 그 아래 출처 폴더)에 `manifest.json`이 있으면 캐시·데이터 지문이 manifest를 따름(검증은 안 함). **shard를 다시 만들고 manifest를 두면 다른 데이터로 재개가 허용될 수 있음** → 반드시 `manifest <dir>`로 재생성하거나 옛 `manifest.json` 삭제. manifest 없는 사본은 크기 기준 지문이라 `--dataset`으로 시작한 run을 이어 받지 못함.
- 재개 검사: `train_state.json` `extra.run`에 stage(`S1`/`S2`/`AblationA`), 설정 지문(결과 영향 설정 화이트리스트 `ResultSettings`, `[steps]` 반영; 실행 방식은 `EXECUTION_ONLY`; 새 필드는 둘 중 하나로 분류해야 테스트 통과), 데이터 지문. 하나라도 다르면 잠금 풀고 거부(우회 없음, 새 run 또는 `--init`).
- 보존([061-R6](../spec/2026_10_15_22_24_061-shared-storage.md)): `keep_checkpoints`(없으면 5, 0 = 전부; `config/bc_core_ablation.toml`은 0). 삭제 실패는 경고만.
- 압축 보관([061-R17](../spec/2026_10_15_22_24_061-shared-storage.md)): 묶기 `<venv python> tools/archive/archive_shared.py pack --shared <shared> --plan <json>`, 단위 찾기 `<shared>/archive/INDEX.json`, 풀기 `<venv python> tools/archive/archive_shared.py restore --shared <shared> --unit <단위> [--only <경로>]`(manifest 대조, 기존 파일 덮어쓰지 않음).
- 디스크([061-R8](../spec/2026_10_15_22_24_061-shared-storage.md)): 시작·저장마다 공용 드라이브·로컬 캐시(로컬 `--out`이면 그 폴더) 물리 디스크 80% 이상이면 경고(학습 계속).

### 평가·데이터 확인
- `python -m uranium bc-eval (--dataset <rel> | --shards <dir>)... --checkpoint <ckpt|run> [--split test|val] [--games N --seed 1] [--backend cuda|rocm|cpu] [--out <json>]`: [041](../spec/2026_10_15_22_24_041-imitation-learning.md) 지표, 서렌더 재현 [041-AC4](../spec/2026_10_15_22_24_041-imitation-learning.md) 포함, `--out`이면 파일에도.
  - `--games N`: 분할 전체를 고정 seed(`--seed`, 기본 1)로 섞어 앞 N게임(체크포인트·코어 무관 같은 게임, 032-R17 ②).
  - 단위: `delay_mae_frames` = 프레임(bucket 값), `delay_mae_buckets` = bucket 번호, `nll.<head>` = 그 헤드를 쓰는 스텝(`nll_steps.<head>`)만의 평균. 출력 `units`에 설명.
  - 엔티티 재계산 없이 돌므로 메모리 큰 CUDA 호스트에서. 예: `python -m uranium bc-eval $DATA --checkpoint <shared>/checkpoints/bc-s2-pt --split test`.
  - `--per-game`([047-R10](../spec/2026_11_29_15_10_047-iron-teacher-data.md) ⑤): 보고에 `per_game`(판 시점마다 한 행, 키 `replay_sha256`·`perspective_slot`, `steps`·`action_top1_count`·`nll_sum.<head>`·`nll_steps.<head>`)과 `per_game_unit`을 더함. 행을 모두 더하면 스텝 평균 지표와 같음. 없으면 출력은 그대로. 판 평균·칸별 표는 이 행과 records·`games.jsonl`로 따로 셈.
- `python -m uranium bc-profile`: [2](#2-벤치프로파일).
- T0 대전: `python -m uranium run --plan config/plans/bc-vs-t0.toml`(plan 체크포인트 경로를 새 run으로). 다른 호스트 게임을 쓰면 에이전트 PC `.env` `URANIUM_AGENT_LISTEN`/`URANIUM_AGENT_PUBLIC_ADDR`를 LAN 주소로(기본 127.0.0.1이면 다른 호스트 판이 모델 없이 0초에 끝남). GTrXL은 큰 장면 추론이 무거우므로 `wall_timeout_s` 넉넉히(코어 비교 7,200초).
- 옛 `uranium-train` 하위 명령(삭제): `manifest`만 `python -m uranium manifest`로 이관, 나머지는 이관 안 됨. 설명(`--dataset`/`--shards`):
  - `bc-epoch`: 1 epoch update 수(게임 시작 NoOp 스텝 포함).
  - `split-stats`: `splits`(소스·맵 그룹·분할별 게임 수), `sources`(소스별 `privileged` 없는 게임·스텝 수·비율, `result_source`별 게임 수 [040-R8](../spec/2026_10_15_22_24_040-replay-dataset.md)).
  - `eval-games --split <train|val|test> --games <n> [--seed 1] [--target-maps]`: `bc-eval --split <s> --games <n> --seed <k>`가 채점하는 게임, 게임마다 JSON 한 줄(키 `map_family`·`matchup`·`perspective_slot`·`replay_sha256`·`split`·`src`, 이름순). `--target-maps` = 그 분할의 대상 맵 게임만 같은 방식으로 섞음. 훑기 캐시만 읽음(스텝 안 읽음).
  - `feed-digest [--stage s1|s2] [--batches 3] [--group 1] [--pack]`: 첫 BC batch 레인 그룹별 SHA-256, batch마다 JSON 한 줄. `python -m uranium feed-digest --shards <dir>`(같은 인자)와 같아야 함(Rust·Python 공급 일치, [AMB-000-4](../spec/README.md)).
  - `label-check [--games N]`([034-AC3](../spec/2026_10_15_22_24_034-action-table.md)): `target_causes`(대상 없음·위치 거절 원인: 이전 목격 여부·경과 프레임, 건물 종류별 막는 조건, 실제로 지어졌는지), `per_game`(게임별 무효 수).
  - `python -m uranium manifest <dir> [--verify] [--jobs N] [--work <로컬>]`([061-R7](../spec/2026_10_15_22_24_061-shared-storage.md)): shard 파일의 sha256·크기 `manifest.json`을 쓰거나 `--verify`로 대조. 작성 전 격자·사이 관측·명령·사건·메타 전수 검사. 실패 파일 모두 출력, manifest 미작성. `--jobs` 기본 min(CPU 수, 4), 1 이상. 같은 `--work`(기본 `local/work/manifest`)로 파일과 의존 열의 SHA-256 대조 후 디코드 검사 결과 재사용([040-R17](../spec/2026_10_15_22_24_040-replay-dataset.md)).

### 큐 운영 ([060-R8](../spec/2026_10_15_22_24_060-infra.md))
- Linux ROCm 호스트: 작업자 24시간(우선순위 1). CUDA 호스트: 쉬는 동안만 사용자가 켬(우선순위 10). PC를 써야 하면 **Ctrl+C** → `ckpt-N Pushed` 출력 후 종료까지 대기(약 30초).
- Linux ROCm 호스트가 여럿이면 `--priority`를 서로 다르게, CUDA 호스트 10보다 낮게(예: 2와 1; CUDA 호스트 > 첫째 > 둘째).
- 작업자는 비어 있는 첫 run을 끝날 때까지 쥠. 빈 run이 없을 때만 자기보다 우선순위 낮은 작업자의 run을 양보받음([061-R14](../spec/2026_10_15_22_24_061-shared-storage.md)). 멈춘 호스트의 run은 다른 작업자가 비어 있을 때 마지막 체크포인트부터(수동 인계 불필요).
- 큐 순서대로 잡히므로 특정 run을 잡을 호스트의 작업자를 먼저 켬(아래 예시: CUDA 호스트를 먼저 켜야 S1을 CUDA가 잡음. 이후 S1 → S2, 끝나면 Linux 쪽 ablation을 양보받아 마무리).
- 큐 파일 예(`<shared>/queue/bc.toml`, 코어 GTrXL, 구조 변형은 `config/bc.toml` `[model]`, [032](../spec/2026_10_15_22_24_032-model-architecture.md) §2.7):
```toml
[defaults]
datasets = ["replays/shards/stardata", "replays/shards/community", "replays/shards/scr_ladder", "replays/shards/personal"]
config = "config/bc.toml"

[[run]]
id = "bc-s1-pt"
core = "gtrxl"
stage = "s1"

[[run]]
id = "bc-s2-pt"
core = "gtrxl"
stage = "s2"
init_run = "bc-s1-pt"     # bc-s1-pt에 DONE이 생긴 뒤에만 잡힌다

[[run]]
id = "bc-ablation-a-pt"   # 비교용: 대상 맵만으로 처음부터 (041-AC1·AC3)
core = "gtrxl"
stage = "ablation-a"
```
- 작업자 실행(자식 `URANIUM_PYTHON -m uranium bc --run ...`):
```bash
# Linux ROCm 호스트: 터미널을 닫아도 계속 돌게 (포그라운드 터미널에서 돌리지 않는다)
setsid nohup <venv python> -m uranium worker --queue <shared>/queue/bc.toml \
  --backend rocm --priority 1 --log runs/worker.log > runs/worker.out 2>&1 &
# 멈출 때: kill -INT <worker pid>
```
```powershell
# CUDA 호스트: 쉬는 동안 실행, 쓸 때 Ctrl+C
<venv python> -m uranium worker --queue <shared>/queue/bc.toml --backend cuda --priority 10 --log runs/worker.log
```
- 진행 확인: `<shared>/workers/<host>.json`(1분마다), `python -m uranium devices --run bc-s1-pt`(장비별 update 수·비율), `<shared>/checkpoints/<run>/`(1시간마다, 끝나면 `DONE`).
- 속도(모두 켬 모델, 32레인 × T64, 데이터 대기 포함): Linux ROCm 호스트 약 12~13 s/update, CUDA 호스트 약 1.3 s/update([pytorch_opt](../report/bench/2026_10_24_07_03_pytorch_opt.md) 6절).

## 8. 감시·작업자
([060-R6](../spec/2026_10_15_22_24_060-infra.md), [061-R13](../spec/2026_10_15_22_24_061-shared-storage.md)~R15)
- `supervise`·`worker`의 자식 `bc`·`rl`이 삭제돼 지금 돌릴 학습 자식은 없음(명령 자체는 `python -m uranium supervise`·`worker --help`로 있음).

### supervise
`python -m uranium supervise [--hang-minutes 30 --max-restarts 5 --window-minutes 60 --delay-seconds 60 --progress-file <file> --fatal-pattern <regex>... --log <file>] -- <bc|rl 인자>`
- 자식 `URANIUM_PYTHON -m uranium <bc|rl 인자>`(`.env`에 없으면 시작 안 함). 비정상 종료·멈춤이면 같은 run 재시작.
- 재시작 안 함: 종료 코드 0·130·75(잠금 못 얻음: 다른 호스트 잠금, 획득 경쟁 패배, 양보 예약)·76(양보). 재시작: 70(장치 치명 오류, 저장 없음, [042-R20](../spec/2026_10_15_22_24_042-rl-training.md)).
- 멈춤 판정([AMB-042-20](../spec/README.md)): `--progress-file`이 있으면 그 파일 변경만 진행(stderr 줄 아님), 없으면 stderr 줄. RL은 `--progress-file <logs>/train.csv` + `--hang-minutes` **60** 권장(train.csv 갱신 간격 최대 약 26분 관찰).
- `--fatal-pattern <regex>`(여러 번): 자식 stderr 줄이 맞으면 죽이고 비정상 종료처럼 재시작(횟수 제한 그대로). 예: `--fatal-pattern "illegal memory access" --fatal-pattern "Sticky error"`.
- Linux: 자식은 별도 프로세스 그룹 + `PR_SET_PDEATHSIG`(SIGINT). 포그라운드 Ctrl+C는 감시가 한 번만 전달 → 저장 후 종료. 감시가 강제 종료돼도 자식은 SIGINT로 저장·push·잠금 해제(그 뒤 stderr 로그는 남지 않음).
- Windows 강제 종료: 자식은 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Job Object 안(일시 정지로 시작 → Job 할당 → 재개). 감시가 강제 종료되면 자식 트리도 바로 끝남(저장·push 없음, 잠금은 남아 같은 호스트 재시작이 넘겨받음, [060](../spec/2026_10_15_22_24_060-infra.md) 위험 절).
- `bc`·`rl`의 Ctrl+C 처리는 pull·모델 로드보다 먼저 설치 → 시작 중 Ctrl+C도 잠금이 있으면 해제(pull은 다음에 이어 받음).
- Windows: 같은 콘솔이라 Ctrl+C가 자식에게 직접. 감시·자식은 물려받은 "Ctrl+C 무시" 설정을 시작 때 지움([042-R10](../spec/2026_10_15_22_24_042-rl-training.md)).

### worker
`python -m uranium worker --queue <shared>/queue/<이름>.toml --backend <cuda|rocm|cpu> --priority <n> [--poll-seconds 60] [--log <file>]`(자식 `URANIUM_PYTHON -m uranium bc --run ...`)
- 큐: `[defaults] datasets=[...] config="..."`, `[[run]] id, config, core, stage(s1|s2|ablation-a), init_run, datasets, steps`. 예시는 [7](#큐-운영-060-r8).
- `checkpoints/<id>/DONE` 없는 run을 순서대로. `init_run`이 있으면 그 run에 `DONE`이 생긴 뒤에만(061-R13).
- 양보([061-R14](../spec/2026_10_15_22_24_061-shared-storage.md)): 빈 run이 없으면 우선순위 낮은 작업자의 run에 `locks/<id>.yield`. 다른 run을 잡거나 작업자가 끝나면 자기 요청 삭제. 직접 실행한 `bc --run`에는 안 씀.
  - 만료: 같은 요청 내용을 자기 단조 시계로 30분 관측하면 삭제(mtime 무관). 작업자가 하나도 없고 요청 host가 사라졌으면 `locks/<id>.yield`를 직접 삭제.
- 다른 호스트 잠금 자동 인수([061-R5](../spec/2026_10_15_22_24_061-shared-storage.md)): 같은 heartbeat 내용을 자기 단조 시계로 10분 연속 관측했을 때만(학습 중에는 관측 안 함, 돌아온 뒤 다시 10분). 관측 간격 > 5분이면 끊긴 것 → `--poll-seconds` < 300(넘으면 시작 거부).
- 같은 호스트에서 큐의 run을 수동(`bc --run`)으로 돌리지 않음(같은 host 잠금은 작업자가 자기 것으로 보고 다시 잡음).
- 강제 종료(kill -9, 전원 차단) 뒤 `workers/<host>.json`이 `run=X`로 남음 → 그 host에서 X를 수동 실행하면 양보 요청을 받을 수 있음. 수동 실행 전 상태 파일 삭제 또는 작업자 재기동.
- 공용 드라이브 접근 실패: "모름"으로 보고 종료하지 않고 `--poll-seconds`마다 재확인. run 단위(잠금·`DONE`·양보 요청을 못 읽은 run만 건너뜀, 큐·`checkpoints/` 자체가 안 되면 아무것도 안 잡음). 그동안 자식 실패는 재시작 횟수에 안 넣음(061-R13).
- 상태 `workers/<host>.json` 1분마다(학습 중에도). 장비 구간 `runs/<id>/devices.jsonl`, 집계 `python -m uranium devices --run <id>`([061-R15](../spec/2026_10_15_22_24_061-shared-storage.md)).
- Windows CUDA 호스트(우선순위 10): 사용자가 직접 실행, Ctrl+C로 멈춤(저장·push·잠금 해제 약 30초). 자동 시작 없음.
- Linux ROCm 호스트(ROCm f32, 우선순위 1): `tools/worker/uranium-worker.service`(systemd user, `KillSignal=SIGINT`, `TimeoutStopSec=900`, `<shared>/queue/bc.toml` 사용) 또는 `setsid nohup ... &`, 멈출 때 `kill -INT <pid>`. learner로 정하지 않은 호스트에서는 띄우지 않음.
- 코드 교체: 작업자를 먼저 멈추고(Ctrl+C, 서비스는 `systemctl --user stop uranium-worker`) 빌드·설치(`uv pip install -e .`) 뒤 띄움. 도는 중에 바꾸면 옛·새 코드가 섞임.

## 9. RL

옛 모델 코드 삭제(P3.7)로 `python -m uranium`에 없는 명령 — 기록용, 이관 안 됨.
([spec 042](../spec/2026_10_15_22_24_042-rl-training.md))

### rl 명령
`python -m uranium rl --run <id> --bc <BC ckpt> [--init <RL ckpt>] --logs <dir> [--config config/rl.toml] [--algo vtrace|ppo] [--backend cuda|rocm|cpu] [--z-table <jsonl>] [--ac1-race terran|protoss|zerg] [--max-agent-steps N] [--max-updates N] [--max-minutes N] [--checkpoint-minutes 30] [--max-batch 32] [--max-wait-ms 5] [--take-over]`
- 삭제됨(옛: 학습기·추론 PyTorch, 리그·배정·세그먼트 큐·체크포인트·잠금 Rust `uranium-league`, 한 프로세스)([AMB-000-4](../spec/README.md)). 종료 코드 75 = 다른 호스트 잠금([061-R5](../spec/2026_10_15_22_24_061-shared-storage.md)).
- 체크포인트 `agents/<agent>/`의 `model.safetensors`·`optim-main.safetensors`·`meta.json`, 잠금 [spec 061](../spec/2026_10_15_22_24_061-shared-storage.md), 게임 호스트 `URANIUM_HOSTS_FILE`. 로그 `train.csv`·`games.csv`(042-R2). Burn RL 체크포인트 안 읽음.
- `--init`([AMB-042-13](../spec/README.md)): Main만 RL 체크포인트 폴더(`<shared>/checkpoints/<run>/ckpt-<step>`, 그 안 `agents/main`) 또는 그 `agents/main`에서 가중치만(옵티마이저 새로, update 0). `--bc`는 KL 참조, Exploiter 둘은 BC에서 시작·리셋. 모델 설정이 `--bc`와 다르면 시작 오류. run에 LATEST가 있으면(재시작·`supervise` 재실행 포함) `--init` 무시. 출발 출처는 `meta.json` `train.start`(`from`·`path`·`abs_path`, `--init`이면 `update`·`step`), 재개해도 유지.
- [042-AC1](../spec/2026_10_15_22_24_042-rl-training.md)·[033-AC2](../spec/2026_10_15_22_24_033-reward.md): `--max-agent-steps 10000000`(run 누적, 도달하면 정상 종료, [042-R12](../spec/2026_10_15_22_24_042-rl-training.md)).
- `--logs`가 상대 경로면 현재 폴더 기준 절대 경로(추론 서버 모델 폴더 `<logs>/infer/<agent>`).
- 모델 크기·구조는 `--bc` 체크포인트 meta를 따름. RL 설정에 `[net]`이 있으면 시작 오류([032-R28](../spec/2026_10_15_22_24_032-model-architecture.md) ⑤, `bench rl`도). 패치 경로 모델([032-R29](../spec/2026_10_15_22_24_032-model-architecture.md))에 `[monitor] spatial_every`도 시작 오류, `URANIUM_RL_CHANNELS_LAST`는 무시.
- learner 레인 그룹: `.env` `URANIUM_RL_MICRO_LANES`(0 = 전체, 없으면 `config/rl.toml` `micro_lanes`). gradient 합산 순서만 다름([032-R19](../spec/2026_10_15_22_24_032-model-architecture.md)).
- 리플레이: `[replays] sample_every`(기본 100) 배수 게임과 승자 불일치 게임만 `runs/<run>/replays/`([042-R11](../spec/2026_10_15_22_24_042-rl-training.md)).
- 시작·체크포인트마다 디스크 80% 경고([061-R8](../spec/2026_10_15_22_24_061-shared-storage.md)), `runs/*/replays/` 합계 100GB 초과 경고(지우지 않음, [060-R7](../spec/2026_10_15_22_24_060-infra.md)). 보존 `keep_checkpoints`(없으면 5, 0 = 전부).
- 정지 감지([042-R20](../spec/2026_10_15_22_24_042-rl-training.md), [AMB-042-20](../spec/README.md)): `[actors] dead_learner_minutes`(기본 15, 0 = 끔). `Finished` 판 20판 이상인데 그 시간 동안 update 없음, 또는 끝난 판 10판 연속 학습 세션 결정 0 → 체크포인트 없이 오류 종료(supervise가 LATEST에서 재시작). CUDA·HIP 치명 오류(illegal memory access 등)는 한 줄 남기고 저장 없이 코드 70.
- z 테이블: 이관 안 됨 `z-table`([033-R8](../spec/2026_10_15_22_24_033-reward.md)).
- 운영 절차(재개·끊김 복구·결과): [checkpoint1_rl](../report/release/2026_11_08_13_35_checkpoint1_rl.md), [m6_ac1](../report/experiment/2026_11_02_23_37_m6_ac1.md).

### 설정 블록 (`config/rl*.toml`)
- 러시 사다리·붕괴 항복([AMB-042-15](../spec/README.md)): `[curriculum] c1_ladder`·`ladder_pick = "f_var"`, `[[ladder]]`(`kind = "t0"`+`build` 또는 `kind = "t1"`+`name`, `race`), `[concede] enabled`([042-R14](../spec/2026_10_15_22_24_042-rl-training.md), 학습 게임만). `games.csv` 마지막 열 `end_reason`(`Concede` = 붕괴 항복). 열이 다른 옛 `games.csv`는 `games-<unix>.csv`로 옮기고 새로. 예 `config/rl_rush1.toml`.
- 사다리 그룹·정찰 보상([AMB-042-16](../spec/README.md)): `[curriculum] ladder_groups = { rush = 0.5, macro = 0.5 }` + `[[ladder]] group`(그룹을 몫대로 먼저, 그 안에서 f_var), `[league] win_rate_decay`, `[reward] pseudo = "scout"`(build·units 채널이 r_scout·r_survive, [033-R11](../spec/2026_10_15_22_24_033-reward.md), `[reward.scout]`·`[reward.survive]`).
  - `"scout"`에 `--z-table`을 주거나 다른 모드 체크포인트를 재개하면 시작 오류. 그룹 이름은 영문·숫자·`_`·`-`만.
  - `games.csv` `end_reason` 뒤 열: [042 "정찰·대응 지표"](../spec/2026_10_15_22_24_042-rl-training.md#정찰대응-지표-2026-11-03-amb-042-16). 같은 지표가 모든 모델 세션 기록(`results.jsonl`·`sessions.jsonl`) `model`에도. 예 `config/rl_rush2.toml`(운영형 그룹 목록은 자리표시).
- 신호 밀도·KL([AMB-042-17](../spec/README.md)):
  - `[league] model_game_max_s`: 모델 상대 RL 판 게임 초 상한(0 = 60분, 0 또는 60~3600, 도달하면 `TimeLimitDraw` 무승부 r_win 0, [042-R15](../spec/2026_10_15_22_24_042-rl-training.md)).
  - `ladder_pick = "band"` 또는 그룹별 표(`{ rush = "band", macro = "f_var" }`, 없는 그룹은 f_var) + `[curriculum.band]` `center`·`width`·`exclude_below`.
  - `[kl]` `init`·`floor`·`half_life_updates`(update는 run 안에서 0부터, 재개는 이어 감), `[kl.head_scale]`(헤드별 배수, 기본 1.0), `[loss] td_lambda`, `[sil]`(자기 모방·막은 판 재학습, [042-R16](../spec/2026_10_15_22_24_042-rl-training.md), 기본 꺼짐, 켜는 것은 사용자 결정).
  - `train.csv` `queue_wait_s` 뒤 열: [042-R2 "진단 로그"](../spec/2026_10_15_22_24_042-rl-training.md). 예 `config/rl_rush3.toml`.
- 러시 미니게임([AMB-042-18](../spec/README.md)): `[league.rush_judge]` `groups`(사다리 그룹 이름, 기본 `[]` = 꺼짐, `ladder_groups`에 있어야 함)·`at_s`(기본 480, 60~3600)·`min_scv`(기본 8, ≥ 1).
  - 그 그룹 RL 학습 판만 `min(86400, at_s × 24)` 프레임에 끝남(모델 상대 판·평가 게임 제외). 그때 `TimeLimitDraw`면 마지막 관측 자기 SCV ≥ `min_scv` → 승, 아니면 패(관측·세션 보고 없으면 결과 없음, [042-R17](../spec/2026_10_15_22_24_042-rl-training.md)). 그 전에 끝난 판은 원래 결과.
  - `[sil] wins_only = true`: 자기 모방이 승 판만(기본 false). `games.csv` 판정 판 `end_reason = RushJudge`, 끝 열 `judge_scv`. 예 `config/rl_rush4.toml`.
- 종족별 참조 KL([044-R9](../spec/2026_11_14_08_18_044-self-game-distillation.md), [042-R22](../spec/2026_10_15_22_24_042-rl-training.md) ①): `[kl.reference]` `zerg`·`terran`·`protoss`·`random` = 참조 체크포인트 폴더(`--bc`와 같은 모델 폴더).
  - 상대 경로는 `URANIUM_SHARED_DIR` 기준(`[league] anchor`와 같음). `--bc`는 작업 폴더 기준이라 다름.
  - 판의 참조 = 학습 세션 시작 `GameInfo` 상대 로비 종족(로비 Random은 Random·Unknown → `random`), 판 안 고정. 키 없는 종족은 `--bc`.
  - 같은 가중치·설정 키는 모델 공유(`--bc`와 같으면 `--bc` 그대로, 비트 동일), 다른 참조는 한 번만 올려 세 learner 공유. 모델 설정이 `--bc`와 다르면 시작 오류. 참조가 둘 이상이면 참조별 레인 그룹, 그룹마다 참조 forward 한 번. Exploiter 리셋은 `--bc`.
  - `train.csv` 끝(공간 통계 뒤) `kl_ref_zerg`·`kl_ref_terran`·`kl_ref_protoss`·`kl_ref_random`(그 종족 레인 step당 KL 평균, 없으면 빈 값). 이 빌드로 재개하면 이전 `train.csv`를 `train-<unix>.csv`로 두고 새 파일.
  - 체크포인트 `meta.json` `train.kl_reference`에 종족별 참조(`path`·`abs_path`·가중치 `sha256`). 예: `config/rl.toml` `[kl.head_scale]` 뒤 주석.

### learner 벤치 (032-R19)
`python -m uranium bench rl (--checkpoint <BC ckpt> | --model-config <BC 설정> [--core gtrxl|lstm] [--model-seed 0]) [--config config/rl.toml] [--algo vtrace|ppo] [--backend cuda|rocm|cpu] [--learner new,reference] [--groups 1,2,4] [--off pinned,spatial_bf16] [--trim] [--updates 10] [--lanes 32] [--entities 64:192] [--templates 8] [--seed 1] [--phases] [--ops 25] [--trace <json>] [--isolate] [--references 1] [--json <log>] [--out <md>]`
- 게임 없이 고정 합성 세그먼트(레인 템플릿을 망이 샘플한 라벨로)로 `Learner.update`: update 시간·최대 GPU 할당(learner만)·상주 메모리, update별 손실·KL·gradient norm. 첫 update 워밍업 제외.
- `--model-config`: 체크포인트 대신 그 BC 설정 `[net]`·`[model]` 크기·구조의 무작위 초기화 모델(`--model-seed`, dropout 0). 학습한 체크포인트가 아직 없는 구성용. RL 설정 `[aux]`가 모델 aux 모듈과 맞아야 하고, 패치 경로면 `[monitor]` 없는 설정. 045 B 구성은 [060-AC7](../spec/2026_10_15_22_24_060-infra.md) ②를 재지 않음.
- `--learner reference` = 최적화 전 learner(`uranium.rl.reference`). `--off` = 새 learner 준비 단계 하나씩 끄기; `--off pinned`는 page-locked 준비와 CUDA 비동기 read-back을 함께 끔. `--trim` = [032](../spec/2026_10_15_22_24_032-model-architecture.md) §2.7 엔티티 패딩 자르기(learner 기본 끔: 허용 오차 안에서만 같고 속도 이득 없음).
- `--entities lo:hi` = 템플릿 엔티티 수 범위. [060-R3](../spec/2026_10_15_22_24_060-infra.md) 최악 모양 `--groups 1 --entities 512:512`(N_MAX 512).
- 상주 메모리는 프로세스 누적 최대 → run별은 `--isolate`(learner × 그룹마다 자식 프로세스).
- `--references K`(044-R9, [060-AC7](../spec/2026_10_15_22_24_060-infra.md) ②): 서로 다른 KL 참조 K개(1~4), 레인 로비 종족을 zerg·terran·protoss·random 순으로(새 learner만). 경로 2 수정 RL([044-R11](../spec/2026_11_14_08_18_044-self-game-distillation.md)) 최악 모양: Linux ROCm 호스트에서 `--checkpoint <m2-s2e2 ckpt> --config config/rl_m2.toml --groups 1 --entities 512:512 --isolate --references 2`(참조 S와 `m2-s2e2`). 늘어나는 메모리는 참조 모델 하나분(f32 약 0.1 GiB)이어야 함.
- `--phases`는 표시마다 동기화 → 단계 분해용, 속도 비교에 쓰지 않음.
- 동등성: `python -m uranium bench rl-parity <a.json> [<b.json>] --base-run reference:1 --cand-run new:2`(항목별 최대 절대·상대 차이).

## 10. 단서 진단

옛 모델 코드 삭제(P3.7)로 `python -m uranium`에 없는 명령 — 기록용, 이관 안 됨.
근거 [jepa_survey](../report/survey/2026_11_08_19_26_jepa_survey.md) 7·10절. 읽기 전용: teacher forcing만, 정답은 privileged 열에서 오프라인, 모델 입력은 자기 시야. 데이터 경로는 인자로만(`--dataset` 공용 드라이브 기준, `--shards` 폴더).
- 덤프: `python -m uranium diag dump --checkpoint <ckpt|run|none> (--dataset <rel> | --shards <dir>)... --out <dir> [--splits val,test] [--games N] [--backend cuda|rocm|cpu] [--lanes-per-group 8] [--row-until 8640] [--act-until 5760] [--act-every 1] [--read-until F] [--core-points none|gate|full] [--cf [--cf-starts T:1280,2080;P:1720,3030;Z:1800,3240]]`
  - 모델은 trunk + 행동 종류 헤드만(`forward_seq`의 `dists["action"]`). 판마다 순환 상태를 이어 한 번.
  - 행 특징·정답은 `--row-until`(기본 6:00) 전, 모델 pass·활성값은 `--act-until`(기본 4:00) 전, 활성값은 적 기준 건물 토큰이 있는 행만. `--read-until` = 그 프레임까지만 읽음(`--row-until`·`--act-until` 이상, 행 같고 parts 안 순서만 다름).
  - 기준 건물: 테란 배럭, 프로토스 게이트웨이, 저그 스포닝 풀. 적 종족은 첫 행 privileged 일꾼·본진 수로.
  - 지점: 토큰, e_pool, sp_pool, c, h_t, GTrXL 하위(`gate`: x_in, 층마다 a·g1·f·out; `full`은 core_in, a_pre, f_pre도). 패치 경로 모델([032-R29](../spec/2026_10_15_22_24_032-model-architecture.md))은 sp_pool 없음(manifest `stages`에서도 빠짐, [045-R6](../spec/2026_11_20_09_12_045-scaleup-b-patch-lineage.md) ⑤).
  - `--cf`: 판 전체 반사실 pass 6개(이른·늦은 착공, 최대 관측 수 ±1 스칼라만, ±1 스칼라+토큰), 각자 순환 상태. 미완성 건물 명령 id는 종족별 관측값(`UNFINISHED_ORDER`), 실제 분포는 manifest `focus_orders`. `--act-until` 뒤 시작 chunk 확률은 비움(`intervene`은 그보다 늦은 창 거부).
  - 출력 `rows_pNNN.npz`, `acts_pNNN.npz`, `games.json`, `manifest.json`(체크포인트 sha256, 공용 드라이브 경로는 `<shared>/...`).
- 회귀: `python -m uranium diag probes <dump> [--races T,P,Z] [--stages token,e_pool,sp_pool,c,x_in,L1.g1,L1.out,h,hc] [--gain resid|joint] [--boot 500] [--cap 0] [--no-mlp]`
  - 종족별. 정답: HP 비율, 착공 시각, 러시·운영 분류, 적 최대 관측 수, 3:00 전 기준 건물 2개.
  - 지점마다 ridge·MLP(64), 판 단위 5겹 CV, 판 bootstrap 구간, 정답 섞기 대조군, 방해 변수 기준선.
  - `resid`(기본): 방해 변수 ridge 잔차에 지점 ridge(벌점 따로). `joint`: [지점, 방해 변수] 한 ridge(`python/uranium/diag/probe.py`).
- 반사실 개입: `python -m uranium diag intervene <dump(--cf)> [--window 2160,5760]`: 1:30~4:00 마스크 가능 step에서 판마다 P(벙커 ≥ 1), 마린 기대 주문 수, 두 번째 배럭 P. 이른 − 늦은, +1 − −1 평균과 판 bootstrap 구간.
- 죽은 채널([032-R25](../spec/2026_10_15_22_24_032-model-architecture.md)): `python -m uranium diag spatial --checkpoint <ckpt> [--checkpoint <ckpt> ...] (--dataset|--shards)... --out <json> [--split val] [--batches 2] [--skip-batches 2] [--precision auto|f32] [--const-threshold 1e-4]`(패치 경로 체크포인트는 대상이 없어 시작 오류)
  - 공간 단계(stem·stride-2 conv·ResBlock 안팎·bottleneck·s8), 엔티티 FFN, 헤드 ResMlp, 코어 FFN마다 `pos`(0보다 큰 비율)·`dead`(한 번도 안 켜진 채널 수). `S8` 채널·`s_pool` 차원 중 묶음 안 sd가 문턱([AMB-041-14](../spec/README.md)) 아래인 수 `const`와 정밀도(bf16 autocast 반올림 잡음 1e-4 근처 가능).
  - 학습기 연동([041-R25](../spec/2026_10_15_22_24_041-imitation-learning.md)·[042-R21](../spec/2026_10_15_22_24_042-rl-training.md)): `python/uranium/model/monitor.py` `relu_stats(points="spatial")`·`packed`(열 순서 `SPEC_COLUMNS`). 계약(update 전 s0, 상태 저장 없음, no_grad·eval, RNG 미사용, [032-AC15](../spec/2026_10_15_22_24_032-model-architecture.md))은 그 파일 머리말.
- 코어 분해: `python -m uranium diag core-split <dump> --checkpoint <ckpt>`: 미완성 기준 건물 행 지점별 HP R², GRU 게이트마다 (1−z)·x·z·h~ 분산 비율과 R², 변수별 x_in→h_t 잔존 비율.
- 요약: `python -m uranium diag summary --point <경로 지점> [--probes <json>] [--intervene <json>] [--spatial <json>] [--core-split <json>] --out <json>`(스키마 `uranium.diag.summary/1`, `python/uranium/diag/cue/summary.py`).
- 경로 측정([050-R9](../spec/2026_10_15_22_24_050-evaluation.md))의 `cue_diag`(교사 보관분 + 사람 TvT·TvP)·`dead_channels`(학습 로그 `sp_*`, `tools/eval/spatial_logs.py`; 패치 경로 체크포인트면 `spatial_logs`가 `not_measurable`로 측정 안 함, [032-R25](../spec/2026_10_15_22_24_032-model-architecture.md). `check-diag`·`diag_table`은 아직 이 결과를 모름)는 `python tools/eval/protocol.py diag ... [--run]`이 고정 설정으로 만듦. 확인 `check-diag`, 표 `tools/eval/diag_table.py`([measurement_protocol](measurement_protocol.md) 4). `diag spatial`은 프로토콜 밖([AMB-050-5](../spec/README.md)).
- 설정: 기본 = 10.1 저그 진단(활성값 4:00까지, 판당 상한 없음). 테란·프로토스 사람 리플레이(10.2.3)는 `dump --act-until 8640 --act-every 4`, `probes --cap 60 --boot 300`.
- 재현 기준값(Checkpoint 1, 교사 보관분 433판, Linux ROCm f32): 미완성 풀 HP R² 토큰 0.991·e_pool 0.868·h_t 0.227, s8 양수 0%·128/128, `const` S8 128/128·`s_pool` 256/256.

## 11. 계획 JEPA S0

옛 모델 코드 삭제(P3.7)로 `python -m uranium`에 없는 명령 — 기록용, 이관 안 됨.
측정 도구([jepa_planning](../report/plan/2026_11_11_14_56_jepa_planning.md) 6절). 모델·spec·계획 모듈은 바꾸지 않음. 덤프(GPU 1회) → 예측기 학습·표(CPU). 코드: `python/uranium/diag/planning/dump.py`(덤프), `pred.py`(데이터·예측기), `stats.py`(판 bootstrap·AUC·R²·Spearman), `s0.py`(학습·표·판정), `labels.py`(053 결과 정답).

### plan-dump
`python -m uranium diag plan-dump --checkpoint <ckpt> (--dataset <rel> | --shards <dir>)... --out <dir> [--splits val,test] [--games N] [--seed 1] [--backend cuda|rocm|cpu] [--lanes-per-group 8] [--row-until 14400] [--read-until F] [--gk 8,32] [--classes <json>] [--skip-views <json>]`
- `diag dump`와 같은 경로(trunk + 행동 종류 헤드, `action_seq`), 같은 forward에서 JEPA 정답 y = LN([e_pool, s_pool])·g_k(h')·win_open도([032-R24](../spec/2026_10_15_22_24_032-model-architecture.md) 학습 전용 출력 읽기만). 패치 경로 체크포인트(s_pool 없음)는 시작 오류([045](../spec/2026_11_20_09_12_045-scaleup-b-patch-lineage.md) 범위 밖).
- `--row-until`(기본 10:00) 전 모든 실제 step이 한 행: h', y, privileged(정답용), 내 상태 34열(SCV·병력·건물 종류별 완성+생산 중, 서플라이(BWAPI 반 단위: 마린 = 2), 병력 합, 자기 시야 스칼라에서), 레이블 행동 종류·지연 bucket·가중치, 행동 종류 log-prob, type_mask, win_open, g_8·g_32, 프레임, 판 안 결정 번호.
- `games.json`: 결과, 8:00 SCV ≥ 8, 빌드 분류(privileged 규칙, `--classes` 값도), 리플레이 sha256, 자기 시작 슬롯(`scalar_cat[2]`, sha256과 함께 관점), 맵 계열, 상대 종족.
- 행은 레인 그룹마다 `rows/<필드>.bin`(호스트 메모리 일정). 행당 약 5.2 KB(g_k 포함), `--gk ''`면 약 3.2 KB. `--read-until` 기본 = `--row-until`.
- `--skip-views <관점 표>`(`--drop`과 같은 JSON): `bot` 목록 스트림은 행 안 씀(`games.json` `skipped`). 레인 그룹이 모두 그런 스트림이면 forward도 건너뜀(나머지 행은 전체 덤프와 같음). 모델 판을 모델 명령으로 다시 build해 테란전 봇 관점이 길어질 때 씀.

### plan-s0
`python -m uranium diag plan-s0 --src <이름>:<human|teacher|model>:<train|eval|split>=<덤프> ... --out <dir> [--stage all|train|report] [--ks 8,32] [--steps 3000] [--batch 512] [--lr 1e-3] [--seed 0] [--threads N] [--eval-frac 0.2] [--split-seed 1] [--boot 1000] [--drop <src>=<json>] [--keep-bot-perspective] [--maps 0,1] [--m3b-races Z] [--m3b-window 2880,5040] [--m3b-macro macro] [--tag <이름>] [--th-s-ratio 2 --th-r-min 0.2 --th-r-noise 0.1 --th-m2b 0.9 --th-m2a 0.5 --th-m3a 0.01 --th-own-k 8] [--v1 | --chains drop|keep --chain-kinds teacher,model --own-input on|off --own-target delta|level --s-partner other-game|same-game --k-unit dec|frame]`
- 설계(`planning/pred.py`의 `Design`, jepa_planning 6.8): 기본 = 체인 행 빼기(교사·모델 판), 모든 예측기에 o_t 입력, ô 정답 = o_{t+k} − o_t, S 대조 상대 = 같은 출처 다른 판, k 단위 = 결정. `--v1` = 첫 실행 설계·판정표(다른 설계 플래그·`--th-own-k`와 함께면 거부). 설계는 모델 파일 지문에 들어가 다른 설계로 `--stage report`면 거부.
- 체인 행: 같은 판 앞 결정(dec − 1)이 1프레임 이내 명령(NoOp 아닌 레이블, 무효 포함)인 행. 교사·모델 판에서만 기본 제외(사람은 제외 안 함). 제외 행도 t+k 정답·H 오라클 행동으로는 남음. 수는 `[data] chained rows` 줄.
- `--k-unit frame`: k = 프레임, t+k = k프레임 이상 뒤 첫 행, H 오라클 = 그 사이 결정 행동 비율, g_k 기준선 없음. 결정 k의 프레임 간격은 출처마다 다름(사람 k = 8 약 82프레임, 교사·모델 약 143프레임).
- 역할: `train` 모든 판 학습, `eval` 모든 판 평가, `split` 고정 seed 판 단위 분할(평가 20%, 한 리플레이 두 관점은 같은 쪽). 분할은 (`--split-seed`, `--src` 이름 crc32) → 이름을 바꾸면 분할도 바뀜. 모델 파일에 판·역할 지문 → 다른 분할(`--eval-frac`·`--split-seed`·`--drop`·`--maps`)로 `--stage report`면 거부.
- 관점: 모델 판 shard 테란전은 두 관점 모두 스트림. `model` 출처에 테란 상대 스트림이 있으면 `--drop <src>=config/plan_s0/jepa_diag_tp_views.json`(뷰마다 [리플레이 sha256, 자기 시작 슬롯], `bot`·`model`) 또는 `--keep-bot-perspective` 필요. 목록에 없는 스트림이 있으면 거부.
- S 대조 상대 행: 기본 같은 출처 다른 판의 쓸 수 있는 행(유효 레이블, 뺀 체인 행 아님) 하나, 생성기 하나(seed 12345)가 `--src` 순서로. `--s-partner same-game`(`--v1`) = 같은 판, 전역 순서(`--src` 순서, 판 id).
- 표준화: 정답 sd 바닥(내 상태 0.5개, privileged 0.05), 학습 행 상수 열 제외. ô 머리 지표 10열(SCV, 서플라이 2, 배럭, 벙커, CC, 디폿, 정제소, 팩토리, 병력) + 34열 `o_all`.
- 내 상태 지표: 수준 R²(`o`·`o_all`), 변화 R²(`od`·`od_all`, 보고 기준), `cut` = 1 − err_X / err_U(짝 bootstrap).
- k마다 U·A·A+d·H·S(같은 구조·step·seed)와 M3c용 A(사람만, 모델 판만)를 `<out>/models/`에. 있는 모델은 재학습 안 함(`--retrain`). 같은 스레드 수면 비트 동일.
- 표 `<out>/s0.json`·`s0.md`(`--tag`면 `s0-<tag>.*`): M0, M1(전체·운영 행동 행, 출처 묶음별), M2a·M2b, M3a(시간대별), M3b·M3c, M3d, 6.5 판정표(채점 대상 판 결과·8:00 SCV 따로). 구간은 판 단위 bootstrap 95%. 문턱 기본값은 기본안(미확정).
  - `--v1`이 아니면 1·2행 M1에 내 상태 기준(k = `--th-own-k`, pooled 운영 행동 행 A 변화 오차 감소 구간 > 0이고 S 대조 감소의 `--th-s-ratio`배 이상), 4행은 ŷ와 함께 A·H 변화 오차 감소도. `--th-own-k 0` = 내 상태 기준 끔.
- 메모리: 행당 약 3.2 KB를 출처별 미리 잡은 배열에(사본 없음). 130만 행 약 4.2 GB, 최대 약 5~6 GB.

### 모델 판 출처·결정 행 ([053](../spec/2026_11_18_08_58_053-planning-predictor-data.md)-R5·R6)
- 원본 `<shared>/datasets/replays/raw/`: `dagger_m2/{r1,r2,r3,t1,t2,t2z}`, `distill/d1/{distill-m2-d1,distill-m2-d1-x1}`, `distill/d2/distill-m2-d2`. 폴더마다 `replays/`, `memory/`(기억 기록 `g<id>.jsonl`), `results.jsonl`.
- build(재레이블 없음, 출처마다 `<R>` = 원본 폴더, 저장소 루트, `URANIUM_MAPS_DIR` 필요): 삭제된 `uranium-replay build <R>/replays --src branch --out <O>/shards/<출처>/<출처> --records <O>/build/branch_<출처>.jsonl --memory-log <R>/memory --time-limit 14400 --until-frame 14400 --jobs N`
  - 기억 기록 관점(`players[0]`, 모델)만 씀. 테란전 상대 관점은 records `filtered`(`not the logged model's view`, [041-R28](../spec/2026_10_15_22_24_041-imitation-learning.md)). BC 데이터 아님([040-R25](../spec/2026_10_15_22_24_040-replay-dataset.md)), `--out`은 BC shard 폴더 밖.
  - 확인: records `memory.status` = `ok`, `memory.decision_steps`(재생 L − 2에 더한 결정 스텝).
  - 시간(Windows CPU 표본 15판, 2026-11-18): 판당 job 1개 약 6초(TvZ 러시)~11초(TvT·TvP 10분). 3,800판 `--jobs 6` 약 2시간(추정).
- 덤프: `plan-dump --shards <O>/shards/<출처> --splits train,val,test ...`(manifest 없는 shard는 모두 `train`, 그래도 build가 판을 val·test로도 나눔). CPU 2스레드 약 5.6행/초라 본 덤프는 Linux ROCm 호스트.
- 결정 행: `python -m uranium diag plan-decisions --dump <덤프> --job <R> [--job ...] --records <O>/build/branch_<출처>.jsonl`(`--records` 필수) → `<덤프>/decisions/`(`rows.npz`, `games.json`, `manifest.json`).
  - 기록된 결정(라이브 L)마다 재생 프레임 max(L − 2, 1)의 첫 행. 같은 행 프레임에 두 번째 결정(라이브 1·3)은 행 없음(`collisions`). 10:00 뒤 결정은 `beyond`.
  - `--job` = `replays/`와 `memory/` 또는 `acts/`(분기 줄기 행동 기록, T0 기록은 건너뜀)가 있는 폴더, `results.jsonl`이 있으면 판별 정책 sha256 앞자리(`policy_sha`).
  - 판 상태: `ok`, `no_record`(records에 없음), `no_log`, `incomplete`, `record_<memory.status>`(records), `other_view`(같은 리플레이의 다른 스트림), `no_replay`, `duplicate_replay`. `ok`만 씀(053-R5 ⑥).
- `plan-s0 --src <이름>:model:split:decision=<덤프>`: 그 출처는 결정 행만 예시(행동·지연 = 기록된 결정, NoOp 결정 행 포함, 명령 레이블 행은 없음). k = NoOp이 아닌 결정 수(051-R9 ① 단위). 행동 기록(`acts/`)의 거절 결정도 세지 않음, 기억 기록은 거절 여부가 없어 NoOp만 뺌. `--k-unit frame`과 함께면 거부. H 창 = t부터 t+k 결정 행 앞까지. 정책 확률 `Data.propensity` = 덤프 π, 덤프 체크포인트가 둔 판(`policy_sha`)만, 나머지 NaN.
  - 체인 행 빼기(`--chains drop`)는 결정 행 출처에 적용하지 않음(053-R5 ③, 사용자 결정 2026-11-18). 다른 출처는 그대로.
- `plan-s0 --mmap <로컬 폴더>`: h·y·priv·logp를 `<폴더>/<지문 앞 16자>/<필드>.bin` 로컬 사본으로 메모리 매핑, 나머지 필드는 RAM. 덤프는 파일 읽기로만(매핑 없음). 같은 출처·선택이면 사본 재사용, 다른 선택은 다른 하위 폴더.
  - 거부: 폴더가 `URANIUM_SHARED_DIR` 안(실제 경로 비교). 공용 드라이브가 다른 드라이브 문자·마운트 경로로 붙어 있으면 막지 못함.
  - `s0.json` `memory`·`s0.md` 끝 줄: 프로세스 최대 RSS(Linux VmHWM, Windows 최대 working set), mmap 사본 폴더·재사용·새로 쓴 필드.
  - 053-AC10(1,000만 행 1,000 step)은 단계 2 전체 덤프 때 잼. 2026-11-18 Windows 표본(119만 행, 2스레드): RAM 최대 private 7.7 GB → mmap 4.3 GB, 사본 3.3 GB.

### 053 결과 정답·섞기·검증 ([spec 053](../spec/2026_11_18_08_58_053-planning-predictor-data.md) R2~R4)
`plan-s0` 새 플래그(기본 = S0b 동작, 같은 스레드 수면 모델·표 비트 동일): `[--q-heads held_8m,held_s,alive_10m,win] [--results <src>=<results.jsonl>[,…] | --labels <src>=<labels.json>] [--side <src>=model|scripted] [--mix human=0.2 [--op-x 5 --rare-share 0.001 --rare-x 20]] [--val-frac 0.1 [--val-every 500 --patience 4 --max-steps 20000 --val-rows 50000]] [--split-nets [--score-wd 0.01 --score-val-every 100]]`
- 결과 정답(053-R2): `--q-heads` 이름 목록(기본 `win,scv8`; 쓸 수 있는 이름 `held_8m`·`held_s`·`alive_10m`·`win`·`scv8`). `held_8m`·`held_s`·`alive_10m`이 있으면 교사·모델 출처마다 `--results` 또는 `--labels` 필수, 사람 출처는 덤프에서(`held_8m`·`win`만). `scv8`은 늘 덤프 값.
  - 봇 줄: `--side` 필드(기본 교사 `scripted`, 모델 `model`; 교사 botgen 결과는 교사 T0 세션 지표가 `scripted`에 있음)가 null이 아닌 줄. 교사 plan 폴더에 `plan.toml`·`games.jsonl`이 있으면 판의 `players[0]` T0 빌드(`t0_build`)와 같은 줄만(T0 대 T0 테란전). 판 id마다 마지막 시도: job 형식은 `<job>/results/*.jsonl`을 모두 합쳐(호스트별 파일) 판 id의 시도 번호로, plan 폴더 형식은 마지막 줄. 깨진 줄·NUL은 건너뛰고 `bad_lines`로 셈. 리플레이: job 형식 `<job>/<단계 이름>/replays/g<n>.rep`, plan 폴더 형식 `<results 폴더>/replays/g<id>.rep` → sha256 → 덤프 `games.json` `sha`.
  - 정의: `held_8m` = `scv_8m` ≥ 8 또는 (`won`이고 `end_frame` < 11,520), 8:00 전 패 0, 그 밖 없음. `held_s` = `scv_min_1m` > 4. `alive_10m` = 14,400 전 패 0, 승 또는 끝 ≥ 14,400이면 1. `win` = 승패 난 판만. `error`가 있는 줄(크래시)은 모든 머리 없음(coverage `error`). 결과 옆 게임 기록(job 형식 `<job>/games/*.jsonl`, plan 폴더 형식 `games.jsonl`)에서 `outcome`이 `Aborted`인 판(상대 봇 크래시 등)도 모든 머리 없음(coverage·`join` `aborted`, 053-R2 ⑧). 게임 기록이 없으면 이 검사 없음(`ledger_files` 0, stderr 알림). 사람 판은 덤프 `scv8`이 없으면(8:00 전에 읽기를 멈춘 덤프) `held_8m` 없음. 잇지 못한 판·`skipped` 관점은 없음(0 아님), 없는 정답은 손실·표에서 뺌.
  - 한 리플레이의 관점이 둘 이상인 봇 출처: `--drop` 관점 표(`plan-label --views`)의 `model` 관점만 정답, 다른 관점은 없음(`other_view`). 관점 표가 없으면 그 리플레이의 관점 모두 없음(`ambiguous_view`).
  - coverage(출처·머리별 정답 판 수·비율·1 수, 학습·검증·평가 판 수) → `<out>/coverage.json`, `[data] label coverage` 줄, `s0.md` 표.
- `python -m uranium diag plan-label --dump <덤프> --kind human|teacher|model [--results <results.jsonl>[,…]] [--side model|scripted] [--views <관점 표>] --out <labels.json>`: 같은 정답을 파일로(판 id → 머리 값·`sha`·`start`, `join`·`coverage`·결과 파일별 줄 수·재시도·리플레이 없음). `plan-s0 --labels`가 읽음(`--results`와 같은 모델). 판의 `sha`·`start`가 덤프 `games.json`과 다르거나 판 목록이 다르면 거부. `join`에 `aborted`가 없는 옛 파일(053-R2 ⑧ 전)도 거부. `--labels` 출처의 coverage에 파일의 `join`을 함께 적음.
- 섞기(053-R3, `--mix`가 있을 때만): 배치를 출처 종류 몫으로(지정 안 한 종류는 남은 몫을 행 수 비례, 행 없는 종류는 빼고 다시 맞춤), 종류 안 운영 행동 행 × `--op-x`, 학습 행 몫 < `--rare-share`인 운영 행동은 대신 max(`--op-x`, min(`--rare-x`, `--rare-share` ÷ 몫)). 목표·기대·실현 몫(뽑은 행 기준) → `<out>/mix.json`, `s0.md` 표.
- 검증(053-R4, `--val-frac` > 0일 때만): 학습 판(`train` 출처 전체, `split` 출처의 평가 아닌 판)의 몫을 판 단위(리플레이 sha256, 두 관점 같은 쪽)로 검증 판으로, seed는 `--split-seed`와 `<src>/val` crc32. `--val-every` step마다 검증 손실(행 균등, 최대 `--val-rows`행), 망마다 최저 step 가중치를 남기고 `--patience`번 연속 안 낮아지면 그 망만 멈춤, 최대 `--max-steps`(`--steps` 대신). 곡선·고른 step → `<out>/val/<모델>.json`, `s0.md` 표. 보고 지표는 평가 판만.
- 단계 4([053-R8](../spec/2026_11_18_08_58_053-planning-predictor-data.md)): `[--explore <src>=<탐색 job>[,…]] [--pairs <이름>=<분기 폴더> --pair-dump <이름>=<줄기 plan-dump> [--pair-root <dir>] [--pair-w 1] [--pair-batch 64]]`
  - `--explore`: `<src>`는 `<이름>:model:split:decision` 출처(탐색 덤프 + `plan-decisions`). job `acts/`의 054-R4 `explore` 줄(결정 순번 = 결정 행 `dec`, 프레임 L − 2·행동 일치 검사)로 탐색 결정 행 가중치 1 / propensity(상한 10), 나머지 행 1. 이 출처의 평가 판은 `--eval-frac`와 무관하게 20%(판 단위), 검증은 남은 판에서 `--val-frac`. 손실·검증 손실 모두 행 가중치. `s0.md` "탐색 행 가중치" 표, `s0.json` `explore`.
  - `--pairs`: plan-branch 형식 분기 폴더(`points.jsonl`·`branches.jsonl`)의 한 결정 `force` 대안마다(강제 행동은 시점마다 그 분기 기록의 `rules`) 시점·대안 짝 (σ(q̂_a) − Σπσ(q̂) − (Ȳ_a − Ȳ_none))²(Ȳ = 그 시점 유효 분기 평균, `none` 기준은 051-R13 ② M3u와 같은 Σπ). 예측기 A(출처 제한 없는 것)의 결과 망에만, step마다 `--pair-batch`짝, 가중치 `--pair-w`. 줄기 25%(그 줄기 모든 분기)는 떼어 두고 보고(`s0.md` "분기 짝 손실" 표)만, 남은 줄기의 10%는 검증 줄기(`--val-frac` 0이어도 학습 제외, 그때는 보고 `val`에만). 줄기를 덤프 체크포인트가 두지 않은 분기 묶음(B1 등)은 거부(B1은 시험만). 떼어 둔 줄기·검증 줄기 리플레이가 `--src` 학습 판이면 거부. 결과 망 검증 손실 = 결과 머리 합 + `--pair-w` × 검증 줄기 짝 손실(곡선 `pair`, `--val-frac` > 0일 때).
- `--split-nets`: 세계 망(ŷ·p̂·ô, Adam) + 결과 망(q̂, AdamW `--score-wd`) 따로, 같은 배치. 검증 손실 세계 = y + p + o, 결과 = 결과 머리 합. 검사 간격 세계 `--val-every`, 결과 `--score-val-every`(기본 100, 053-R4 ④), 참을성은 망마다 자기 검사 횟수. 곡선 줄의 `nets` = 그 step에 잰 망. 두 간격이 다를 때만 모델 `training`에 `score_every`. 없으면 한 망·검증 손실은 둘의 합.
- 결과 머리·정답(`q_digest`)·분할은 모델 지문에, 섞기·검증·망 설정은 모델 `training`에 → 다르면 `--stage report`·재사용 거부(`--retrain`).

### 첫 실행 순서 (덤프 Linux ROCm 호스트, 학습·표 Linux CPU 호스트)
1. 표본(수 분, 저장소 루트): 아래 덤프에 `--games 4 --limit-batches 20`, 출력 `local/work/plan_s0/smoke/...` → 같은 호스트 `plan-s0 ... --steps 50 --boot 20 --out local/work/plan_s0/smoke/s0`.
2. 덤프(Linux ROCm 호스트, 저장소 루트, 사용자가 비워 둔 장비에서 학습·측정 job 없을 때). `<ckpt>` = `<shared>/checkpoints/m2-s1/ckpt-39096`, `<D>` = `local/work/plan_s0/m2-s1__ckpt-39096`:
     ```
     export LD_LIBRARY_PATH=<그 호스트의 rocBLAS 경로> HSA_ENABLE_SDMA=0 MALLOC_ARENA_MAX=2 URANIUM_BC_FEED_THREADS=5
     mkdir -p local/work/plan_s0
     python -c "import os, sys, json; from uranium.measure import per_action as p; json.dump(p.load_classes('auto', 'orig'), open('local/work/plan_s0/teacher_classes.json', 'w'))"
     python -m uranium diag plan-dump --checkpoint <ckpt> --dataset replays/shards/stardata --dataset replays/shards/community --dataset replays/shards/scr_ladder --dataset replays/shards/personal --splits train --games 400 --seed 1 --config config/bc.toml --backend rocm --lanes-per-group 4 --out <D>/human_train
     python -m uranium diag plan-dump --checkpoint <ckpt> --dataset replays/shards/stardata --dataset replays/shards/community --dataset replays/shards/scr_ladder --dataset replays/shards/personal --splits val --games 150 --seed 1 --config config/bc.toml --backend rocm --lanes-per-group 4 --out <D>/human_val
     python -m uranium diag plan-dump --checkpoint <ckpt> --shards <cache>/diag_holdout/by_name/hold_orig --shards <cache>/diag_holdout/by_name/hold_macro2 --splits val,test --config config/bc.toml --backend rocm --lanes-per-group 4 --classes local/work/plan_s0/teacher_classes.json --out <D>/teacher
     python -m uranium diag plan-dump --checkpoint <ckpt> --shards <shared>/eval/jepa-diag-tp-20261109/shards/tp --splits train,val,test --config config/bc.toml --backend rocm --lanes-per-group 4 --out <D>/model
     cp -r <D> <shared>/eval/jepa-plan-feas-<날짜>/dump.part && mv <shared>/eval/jepa-plan-feas-<날짜>/dump.part <shared>/eval/jepa-plan-feas-<날짜>/dump
     ```
   - `hold_orig`·`hold_macro2`는 `protocol.py diag`가 그 호스트에 만든 연결 폴더([measurement_protocol](measurement_protocol.md) 4). `teacher_classes.json` = `per_action.py` 러시·운영형 분류([041-R27](../spec/2026_10_15_22_24_041-imitation-learning.md)) {sha256: 분류}.
   - 사람 `--splits train` = S1 학습 분할(모든 맵, `EvalStream`에 대상 맵 선택 없음). 맵 계열은 `games.json` `map`(0·1 = 대상 맵). val 150판 = val500(같은 seed) 앞 150판.
   - 모델 판 shard 520 스트림 중 160은 테란전 봇 관점 → 덤프는 모두 읽고 `plan-s0 --drop model=config/plan_s0/jepa_diag_tp_views.json`이 뺌.
3. 학습·표(Linux CPU 호스트, 저장소 루트, 덤프를 공용 드라이브에서 같은 `<D>`로 먼저 복사):
     ```
     python -m uranium diag plan-s0 --src human-train:human:train=<D>/human_train --src human-val:human:eval=<D>/human_val --src teacher:teacher:split=<D>/teacher --src model:model:split=<D>/model --drop model=config/plan_s0/jepa_diag_tp_views.json --threads 4 --out <D>/s0
     python -m uranium diag plan-s0 <같은 --src·--drop> --threads 4 --stage report --m3b-races T,P --tag tp --out <D>/s0
     cp -r <D>/s0 <shared>/eval/jepa-plan-feas-<날짜>/s0
     ```
   - 둘째 줄 = 모델 판(테란·프로토스 상대만) M3b·M3c 표(모델 판 shard에 저그 상대 없음).
   - 판정표: 1·2행은 "M3b(모델 판)"이 필요 → `s0-tp.md`. 5행(M3c 착각)은 저그 교사 보관분이 있는 `s0.md`. 3·4·6행은 둘 다 같음.
4. 비교 체크포인트(M1만): `<ckpt2>` = `<shared>/checkpoints/m2-lam-base/ckpt-3000`, `<D2>` = `local/work/plan_s0/m2-lam-base__ckpt-3000`로 2의 덤프 네 줄을 같은 판 수로, 3의 첫 줄을 `<D2>`·`--no-m3c`로. 두 `s0.md` M1 표(운영 행동 행, k = 8·32) 비교.
- 시간(추정): 덤프 행당 약 2.3 ms(Linux ROCm, 레인 그룹 4). 표본 합계 약 130만 행(사람 학습 400판 약 51만, val 150판 약 19만, 교사 433판 최대 29만, 모델 판 최대 34만) → 1~2시간(shard 훑기 포함), 4의 비교 덤프 같은 시간 추가. 디스크 약 7 GB(`--gk ''` 약 4 GB). 학습·표: 예측기 14개 × 3,000 step 약 40분~1시간 + 표 20~30분.

### 둘째 실행 S0b
- 위 1~4는 이제 둘째 설계로 돔. 첫 실행 재현은 `plan-s0`에 `--v1`(첫 실행 모델 파일로 `--stage report --v1`도 가능).
- `<J>` = `<shared>/eval/jepa-diag-tp-20261109`(모델 판 원본), `<O>` = `<shared>/eval/jepa-plan-feas-20261112`. 사람·교사 덤프는 첫 실행 것(`<shared>/eval/jepa-plan-feas-20261111/dump/`)을 쓰고 모델 판만 다시.
1. 모델 판 다시 build(Linux CPU 호스트, 저장소 루트, 약 20~25분). 레이블 = 리플레이의 모델 자신 명령(`--relabel` 없음 → 출처 태그 `botgen`, [040-R14](../spec/2026_10_15_22_24_040-replay-dataset.md)):
     ```
     set -a; . ./.env; set +a   # .env가 셸 문법(KEY=값, 공백 없음)이어야 한다. 아니면 URANIUM_SHARED_DIR을 직접 export
     J=$URANIUM_SHARED_DIR/eval/jepa-diag-tp-20261109; O=$URANIUM_SHARED_DIR/eval/jepa-plan-feas-20261112
     export URANIUM_MAPS_DIR=$URANIUM_SHARED_DIR/datasets/replays/build/maps
     mkdir -p $O/records/model_own $O/logs
     for part in games extra; do
       <삭제된 uranium-replay build> $J/tp-$part/replays --src botgen --out $O/shards/model_own/$part \
         --records $O/records/model_own/botgen_$part.jsonl --jobs 6 --until-frame 11520 --time-limit 14400 < /dev/null > $O/logs/build_$part.log 2>&1
     done
     ```
   - `botgen` 5분 기준(`dagger`만 예외) → 5:00 전 종료 리플레이는 `filtered`(shorter than 5 minutes). 테란전 봇 관점 일부는 무효 레이블 20% 이상([040-R19](../spec/2026_10_15_22_24_040-replay-dataset.md))으로 빠짐(봇 관점은 어차피 관점 표가 뺌). 관점 키는 레이블과 무관해 `config/plan_s0/jepa_diag_tp_views.json` 그대로 맞음.
   - 확인: `$O/logs/build_*.log` 마지막 줄 `by_outcome`, records `filtered` 사유.
2. 모델 판 덤프(Linux ROCm 호스트, 약 15~30분). S0 전용 사본(`local/work/s0/repo`를 origin/master로, Rust 변경 없으면 그 사본 `_core` 그대로)에서:
     ```
     export LD_LIBRARY_PATH=<그 호스트의 rocBLAS 경로> HSA_ENABLE_SDMA=0 MALLOC_ARENA_MAX=2 URANIUM_BC_FEED_THREADS=5
     R=$PWD; cd $R/local/work/s0/repo && git fetch -q origin && git checkout -q --detach origin/master && export PYTHONPATH=$PWD/python
     D=$R/local/work/s0b/m2-s1__ckpt-39096
     <venv python> -m uranium diag plan-dump --checkpoint <shared>/checkpoints/m2-s1/ckpt-39096 --shards <O>/shards/model_own --splits train,val,test \
       --skip-views config/plan_s0/jepa_diag_tp_views.json --config config/bc.toml --backend rocm --lanes-per-group 4 --out $D/model_own
     mkdir -p <O>/dump && cp -r $D/model_own <O>/dump/model_own.part && mv <O>/dump/model_own.part <O>/dump/model_own
     ```
3. 학습·표(Linux CPU 호스트, 같은 S0 사본, 본 표 약 25~30분 + `tp` 표 약 7분). 첫 실행 덤프가 `local/work/s0/m2-s1__ckpt-39096`에 없으면 `<shared>/eval/jepa-plan-feas-20261111/dump/`에서 복사:
     ```
     R=$PWD; cd $R/local/work/s0/repo && git fetch -q origin && git checkout -q --detach origin/master && export PYTHONPATH=$PWD/python
     D1=$R/local/work/s0/m2-s1__ckpt-39096; D=$R/local/work/s0b/m2-s1__ckpt-39096
     mkdir -p $D && cp -r <O>/dump/model_own $D/model_own
     SRC="--src human-train:human:train=$D1/human_train --src human-val:human:eval=$D1/human_val --src teacher:teacher:split=$D1/teacher --src model:model:split=$D/model_own --drop model=config/plan_s0/jepa_diag_tp_views.json --threads 4"
     <venv python> -m uranium diag plan-s0 $SRC --out $D/s0b
     <venv python> -m uranium diag plan-s0 $SRC --stage report --m3b-races T,P --tag tp --out $D/s0b
     cp -r $D/s0b <O>/s0b.part && mv <O>/s0b.part <O>/s0b
     ```
   - 판정표는 첫 실행 3과 같음. 내 상태 기준(k = 8) = "M1 내 상태 변화 오차 감소" 표 pooled·운영 행동 행 A 감소.
4. 선택 비교(각 3과 같은 시간, `$SRC` 그대로): 레이블 고침만 `--v1 --out $D/s0b-v1`, 프레임 k `--k-unit frame --ks 144,576 --th-own-k 144 --out $D/s0b-frame`(결정 k = 8·32에 가까운 6초·24초).
- B1 분석용 다시 학습([051-R1](../spec/2026_11_12_12_39_051-branch-games.md) ②, 사용자 결정 2026-11-17): 체크포인트를 `<shared>/checkpoints/m2-gn-t1e2/ckpt-2844`로, 폴더 이름을 `m2-gn-t1e2__ckpt-2844`로. 예측기 입력 h'가 체크포인트마다 달라 첫 실행 2의 사람·교사 덤프도 이 체크포인트로 다시. 출력 `<shared>/eval/jepa-plan-feas-<날짜>/s0b`.

## 12. 래더 수집
([spec 043](../spec/2026_10_16_22_48_043-ladder-replay-collector.md), Windows, SC:R 로그인 상태)
- `python -m uranium ladder probe [--leaderboard <id> | --toon <t> --gateway <g> [--gamemode <m> --season <s>] | --match-id <link> | --download <url>]`([m4_ladder_probe](../report/milestone/2026_10_16_23_08_m4_ladder_probe.md)), `shape <json> [--pointer /a/0]`.
- 연속 반복 `python -m uranium ladder collect --plan config/ladder/kr_asia.toml [--limit N] [--dry-run]`(루프 `local\scripts\ladder_loop.ps1`) → `raw/scr_ladder/`, 집계 `python -m uranium ladder status`, 날짜별 수 `python -m uranium ladder daily --since <날짜>` → `ladder\daily_counts.csv`. 0.5 req/s, 일일 한도 없음([043-R4](../spec/2026_10_16_22_48_043-ladder-replay-collector.md)). 랭크 A 이상 = `min_bucket = 6`.
- 스키마 실패 재시도 `collect --plan ... --retry-failed [사유 접두어, 기본 schema:]`([043-R9](../spec/2026_10_16_22_48_043-ladder-replay-collector.md), 같은 속도·한도).
- 로그인된 SC:R 클라이언트 로컬 웹 API 사용. 포트는 Windows API(ctypes)로 탐지, `URANIUM_SCR_API_PORT`로 고정 가능. HTTP 401이면 SC:R 재로그인.
- 리플레이는 약 30일 뒤 사라지고 프로필엔 최근 25경기 → 연속 반복([AMB-043-8](../spec/README.md)).
- 바퀴마다 `raw\` SHA-256 인덱스 확인(`ladder\raw_index.json`, 몇 분). 다시 실행하면 `collect.jsonl` 보고 이어 감. 수집기는 하나만(`ladder\collect.lock`).
- `datasets\replays\ladder\collect.jsonl`에 toon 평문 → 공용 드라이브 밖으로 옮기지 않음([AMB-043-6](../spec/README.md)). 원본 응답 플레이어 이름은 출력·커밋 금지([043-R11](../spec/2026_10_16_22_48_043-ladder-replay-collector.md), PowerShell 5.1은 `Get-Content -Encoding UTF8`).
- `failed (schema)` 20번 연속이면 멈춤 → `python\uranium\ladder\schema.py`만 고침(043-R9·R10).
- 데이터는 [040](../spec/2026_10_15_22_24_040-replay-dataset.md)의 예외로 내부 학습 전용, 재배포 금지([AMB-043-1](../spec/README.md)).

## 13. Windows
([001-R8](../spec/2026_10_15_22_24_001-system-architecture.md), [011-R16](../spec/2026_10_15_22_24_011-bridge-openbw.md), [020-R8](../spec/2026_10_15_22_24_020-env-orchestration.md)) 명령은 PowerShell, 스크립트 `powershell -ExecutionPolicy Bypass -File <script>`. 검증 [m3_windows](../report/milestone/2026_10_16_11_33_m3_windows.md), [m3_remote](../report/milestone/2026_10_16_12_28_m3_remote.md).
- 준비: Visual Studio 2026(또는 2022) "C++를 사용한 데스크톱 개발", CMake 3.16+, Git. CMake 생성기 기본 `Visual Studio 18 2026`, VS 2022는 `URANIUM_CMAKE_GENERATOR="Visual Studio 17 2022"`.
- `.gitattributes` 이전 clone이면 패치 재체크아웃: `Remove-Item third_party\patches\*.patch; git checkout -- third_party/patches`.
- `.env` Windows 경로는 작은따옴표. 셸 스크립트 로더 `tools\env.ps1`(`. tools\env.ps1; Import-UraniumEnv <repo>`). PowerShell 변수 이름은 대소문자 무구분(`$T` = `$t`).
- 할당자: 옛 Windows `uranium._core`의 mimalloc은 삭제됨(대체 없음, 영향은 측정 안 함).
- 게임 데이터: 추출기(Rust `casc-extract`·`casc` CLI)는 삭제, 이관 안 됨(이미 추출한 `local/sc_data/openbw` 복사). 추출 `content_sha256`·맵 sha256은 `config/assets.toml`과 대조([011-R13](../spec/2026_10_15_22_24_011-bridge-openbw.md)). 맵은 SC:R `Maps\ladder`에서 `2024Season1\(4)Fighting_Spirit_1.3.scx` → `fighting_spirit_1.3.scx`, `Season 10\(4)Circuit Breaker.scx` → `circuit_breaker_1.0.scx`.
- 빌드 산출물:
  - OpenBW+BWAPI `third_party\bwapi\build\bin\Release\{BWAPILauncher.exe, BWAPI.dll, OpenBWData.dll}`(`URANIUM_BWAPI_DIR=third_party\bwapi\build`)
  - 브리지 `bridge\openbw\build\Release\uranium_bridge.dll`(export `gameInit`·`newAIModule`만)
  - T1 봇 `<URANIUM_OSS_BOTS_DIR>\<bot>\{module.dll, module.pdb, VERSION, bwapi-data\}`(Linux와 같은 커밋·패치, `tools\oss\common.ps1`이 봇마다 CMake 프로젝트 → MSVC)
  - C++ 라이브러리 `build\cpp\lib\uranium_cpp.dll`(`tools\cpp\build.ps1`). hostd·스케줄러·에이전트는 Python(`python -m uranium hostd serve`·`run`·`agent`)
- hostd: LAN 매칭은 게임마다 `URANIUM_HOSTD_PORT_BASE`(기본 17000)부터 루프백 TCP 포트 2개(011-R16, LISTEN 중 포트 건너뜀). 런처는 게임마다 Job Object(kill-on-close) → hostd가 죽으면 함께 끝남([020-AC3](../spec/2026_10_15_22_24_020-env-orchestration.md)). 봇 크래시는 WinDbg `cdbX64`에 `-y <module.pdb 폴더>`.

## 14. 여러 호스트
([spec 020](../spec/2026_10_15_22_24_020-env-orchestration.md)) 학습 호스트 = 스케줄러(에이전트 서버 내장, `python -m uranium run`) + 로컬 hostd. 원격 Linux 게임 호스트 = hostd만. 원격 브리지는 학습 호스트 에이전트에 접속.
- 원격 게임 호스트:
  1. `git pull --ff-only` → `tools/openbw/build.sh` → `tools/openbw/build_bridge.sh` → `tools/cpp/build.sh` → `uv pip install --python <venv python> -e .` → `tools/oss/build_<bot>.sh`(패치가 바뀐 봇은 먼저 `git -C third_party/<bot> reset --hard && git -C third_party/<bot> clean -fdx`).
  2. 게임 데이터를 `local/sc_data/`(`openbw/`, `maps/`)에 복사 → `config/assets.toml`로 검증.
  3. `.env`: `URANIUM_DATA_DIR`·`URANIUM_MAPS_DIR`·`URANIUM_CACHE_DIR`·`URANIUM_BWAPI_DIR`·`URANIUM_BRIDGE_LIB`·`URANIUM_OSS_BOTS_DIR`, `URANIUM_HOSTD_LISTEN=<LAN 주소>:7700`, `URANIUM_HOSTD_WORK_DIR=<저장소>/local/work/hostd`(절대 경로, 기본값은 시스템 임시 폴더라 재부팅하면 기록이 사라질 수 있음).
  4. `python -m uranium calibrate` 한 번 → `mkdir -p local/work/hostd && setsid nohup <venv python> -m uranium hostd serve > local/work/hostd/hostd.log 2>&1 < /dev/null &`.
  - 원격 `pkill -f`는 SSH 명령 자신도 죽임 → hostd pid를 기록해 `kill <pid>`(python 프로세스라 이름 일괄 종료 금지).
- 학습 호스트: `config/hosts.toml`(git 미추적, 형식 `config/hosts.example.toml`)에 로컬·원격 hostd. `.env` `URANIUM_HOSTS_FILE`, `URANIUM_AGENT_LISTEN=0.0.0.0:7600`, `URANIUM_AGENT_PUBLIC_ADDR=<원격에서 닿는 주소>:7600`(로컬 게임도 이 주소).
  - Windows는 들어오는 TCP 7600 방화벽 허용(관리자): `New-NetFirewallRule -DisplayName 'Uranium agent' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 7600 -Program <python> -Profile Any`.
- 응답 없는 hostd는 경고 후 제외, 도중 끊기거나 10분 무응답인 hostd의 판은 Aborted(`hostd lost`), 같은 seed로 다시 둠([020-R4](../spec/2026_10_15_22_24_020-env-orchestration.md)). 호스트를 바꾸려면 run 정지 → hosts 파일 수정 → 재시작. `eval-worker`는 hosts 파일을 1분마다 다시 읽음.

## 15. 문제 해결
- **PC가 꺼져 잠금이 남음**: 같은 PC에서 다시 띄우면 이어 감. 다른 PC 작업자는 heartbeat 10분 정지를 보고 자동 인수.
- **재개 거부**(설정·데이터 지문 다름): 설정·데이터가 바뀐 것. 억지로 잇지 말고 원인 확인([7](#시작-검사재개)).
- **"URANIUM_PYTHON is not set"**: `.env`에 venv python 경로.
- **shard 재생성 후**: `python -m uranium manifest <shard 폴더>`로 manifest 재생성. manifest에 없는 shard를 출처 폴더에 두지 않음(공유 제공 PC의 로컬 모드는 폴더 목록을 읽어 지문이 달라짐, [061-R12](../spec/2026_10_15_22_24_061-shared-storage.md)).
- **"map hash(es) ... have no map precompute v2"**: [1](#게임-데이터표) 맵 사전계산 복사.
- **다른 호스트 판이 0초에 끝남**: 에이전트 `.env` `URANIUM_AGENT_LISTEN`/`URANIUM_AGENT_PUBLIC_ADDR`를 LAN 주소로([7](#평가데이터-확인)).
- RL 끊김·멈춤: [9](#9-rl) 정지 감지, [8](#supervise).
