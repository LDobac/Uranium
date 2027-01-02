# AGENTS.md — Uranium

스타크래프트1 **테란 밀리 AI 봇** 구현·강화학습. 학습 OpenBW(1.16.1), 실전 SC:R.

표기: [BC][s041] = 리플레이 모방학습, [RL][s042] = 강화학습, [T0][s021] = 자체 C++ 규칙 기반 봇, [T1][s021] = OpenBW로 빌드한 공개 BWAPI 봇.

## 진행 상황
- [timeline](docs/timeline.md)
- 세계 모델 개편: [조사 리포트](docs/report/survey/2026_12_03_15_41_world_model_bot_architecture.md), [관문 지표 정의서](docs/report/plan/2026_12_05_01_44_gate_metrics.md)
- Checkpoint 1: [리포트](docs/report/release/2026_11_08_12_21_checkpoint1.md)
- Checkpoint 1 RL: [리포트](docs/report/release/2026_11_08_13_35_checkpoint1_rl.md)
- Checkpoint 2·Checkpoint 2 RL: [리포트](docs/report/release/2026_11_17_09_05_checkpoint2.md)
- Checkpoint 3(모델 2 최종 t2)·Checkpoint 4(확대 B 끝): [리포트](docs/report/release/2026_11_27_21_37_checkpoint3_4.md)
- SC:R 남은 과제: [m7_scr_bridge](docs/report/milestone/2026_10_23_00_16_m7_scr_bridge.md) 4절
- 학습 호스트 Linux 이전: [인계](docs/report/plan/2027_01_02_19_40_train_host_linux_move.md)
- JEPA 계획 설계: [jepa_planning](docs/report/plan/2026_11_11_14_56_jepa_planning.md)

## 고정 조건
| 항목 | 값 |
|---|---|
| 종족 | 테란 고정. 상대 T / P / Z |
| 맵 | 투혼(Fighting Spirit), 서킷브레이커(Circuit Breaker) |
| 학습·추론 호스트 | 학습은 Windows CUDA 학습 호스트 한 대만. Linux ROCm 호스트는 GPU 추론(순전파)과 학습 외 CPU 작업(게임·build·추출), 그 밖 호스트는 학습 외 CPU 작업 ([060][s060]). 직접 쓴 커널: 학습 전용은 CUDA만(기준 구현·gradcheck·끄는 설정 필수), 추론 경로는 한 소스로 CUDA·HIP 빌드(기준 구현·끄는 설정 필수) ([060-R1][s060]) |
| 프레임워크 | Python **3.14**(CPython) + PyTorch **2.14.x**: 학습·추론·게임 실행·데이터·저장소. 성능·메모리가 결정적인 부분과 외부 라이브러리 연결은 C++(C 함수 + Python ctypes, CMake 빌드) ([001][s001], [062][s062], [AMB-000-4][amb]). 정밀도 [032-R8][s032](CUDA bf16 혼합, ROCm f32). 테스트·비트 일치 기준 CPU. Linux·Windows 빌드 ([001-R8][s001]) |
| 시뮬레이터 | OpenBW + BWAPI 4.2 포크, Linux 헤드리스. 다른 LAN 호스트 가능 |
| SC:R 연동 | 실게임 보류(SC:R 재개 때 다시 결정, [012][s012]). 플러그인은 재개 때 C++로 새로 작성(samase + samase_scarf). **로컬/LAN 커스텀 게임만**, 배틀넷 공개 게임·래더 대전 금지. 래더 리플레이 수집용 SC:R 실행은 보류 대상 아님 ([043][s043]) |
| 체크포인트·데이터 | 공용 드라이브(SMB, `URANIUM_SHARED_DIR`). pull → 학습 → push, run당 한 호스트(heartbeat 잠금) ([061][s061]) |
| C++ | OpenBW 브리지(shim·본문, `bridge/openbw`), 직접 쓴 커널, 성능·메모리가 결정적인 부분(`cpp/`, 범위 목록 [062][s062]: feature 추출·행동 마스크·executor·T0·탐색 트리·shard 읽기·쓰기·배치 묶기·에이전트 쪽 소켓 등). 나머지는 Python |

## Spec Driven 규칙 (필수)
1. **`docs/spec/`이 단일 진실 공급원.** 작업 전 [docs/spec/README.md](docs/spec/README.md)와 관련 spec을 읽는다.
2. `Approved`가 아닌 spec은 구현하지 않고 사용자에게 알린다.
3. 동작 변경: **spec 수정 → 사용자 확인 → 코드**. 코드와 spec이 다르면 코드를 고치거나 spec 변경을 제안.
4. 요구사항 ID(`010-R3` 등)는 테스트 이름과 커밋 메시지 body에 적는다.
5. 새 spec: `docs/spec/<YYYY_MM_DD_HH_mm>_<NNN-name>.md`, 템플릿 `Status / Purpose / Scope & Non-goals / Requirements / Interfaces / Acceptance Criteria / Risks & Open Questions / Related`, README에 추가. 번호는 영역 대역(00x 개요, 01x 게임 연동, 02x 실행 환경, 03x 모델, 04x 데이터·학습, 05x 평가, 06x 인프라)에서 빈 번호를 고르고, 한 번 정한 번호는 바꾸지 않는다. 구현 순서 [마일스톤][ms](M0~M7 옛 계보 기록, M8~M10 개편 영역).
6. 큰 작업(새 Python 패키지·C++ 라이브러리, 아키텍처 변경, 여러 spec에 걸친 변경)은 Plan 모드로 승인받는다.

## 모호함 처리 (필수)
- **추측하지 않는다. 결정이 필요하면 사용자에게 묻는다. 질문은 모아서 한 번에.** 기본안은 "기본안(미확정)"으로만. 사용자가 정하지 않은 수치·정책·범위(승률 목표, APM 제한, 데이터 출처, 실행 환경 등)는 확정하지 않는다.
- `[SPEC AMBIGUOUS] AMB-<spec>-<n>`: 사용자 판단이 필요한 값. README 레지스트리에 등록, 의존 코드 금지.
- `[SPEC DEFERRED(Mx)]`: 뒤 마일스톤으로 미룬 결정. spec 승인은 막지 않음, 의존 코드 금지, 그 마일스톤 전에 다시 묻는다.
- `TBD(Mx)`: 측정하면 정해지는 값.
- 확정: 본문 반영 → 태그 제거 → 레지스트리 `Resolved (YYYY-MM-DD: 결정)`.
- 남은 작업·대규모 배치 전 점검: 태그 외에 미이행 약속("Mx에서 ~", "비교해 채택")·미실행 AC(Acceptance Criteria)도.

## 아키텍처 원칙
- 에이전트 코어는 게임 버전을 모른다 ([001-R1][s001]). 버전 의존 코드는 `bridge/*`와 [013][s013] 매핑 표(`tables/`)에만.
- 브리지는 얇게: 상태 직렬화, 명령 실행, 시야 필터링, 재생 build의 열 인코딩·압축·shard 쓰기([048][s048])만 ([001-R3][s001]).
- 브리지 ↔ 에이전트는 [010][s010] 자체 고정 레이아웃 메시지로만. 같은 장비는 공유 메모리, 원격은 TCP.
- **맵핵 금지**: 관측은 자기 시야 기준 ([010-R5][s010], [011-R5][s011], [012-R3][s012], [030-R2][s030]).
- SC:R 명령은 네트워크 커맨드 경로로만, 유닛 메모리 직접 수정 금지 ([012-R4][s012]).
- 학습은 lockstep, SC:R 실전은 realtime ([001-R5][s001]).
- 맵 고정은 RL·평가만. BC는 전체 맵 사전학습 → 대상 맵 파인튜닝 ([041][s041]).

## 저장소 구조
```
docs/
  spec/                  스펙, README.md = 목록·레지스트리
  report/<목적>/          milestone, investigation, bench, experiment, review, advice, plan, survey, release
  guide/                 commands.md, scr.md, measurement_protocol.md
  timeline.md
cpp/                     에이전트 쪽 C++ 라이브러리(CMake, C 함수 → ctypes, 범위 062), extern/(zstd 소스 고정)
python/uranium           ladder/(래더 수집기, 043), hostd/(게임 호스트 데몬, 020), runner/(실행기·calibrate·평가 작업자, 020), agent/(에이전트 서버, 001), shard/(build·로더·분할, 048), diag/(probe·통계), measure/(측정 프로토콜·표, 실행 파일 tools/eval), kernels/, replay/(.rep 파서), storage/(공용 드라이브 잠금·push/pull·manifest, 061), worker/(run 큐 작업자·감시, 061·060), winjob.py(Windows Job Object, 060-R6), cpp.py(C++ 라이브러리 ctypes 로더), feat.py·label.py·t0.py·maps.py(C++ feature·정답·T0·맵 사전계산 연결), fsutil.py, proto.py·transport.py(메시지·전송), clip.py, device.py, env.py, provenance.py, tables.py. 진입점 `python -m uranium`
bridge/openbw            C++ 브리지(src/, 세션 시험 test/) → liburanium_bridge, 프로토콜·전송은 cpp/의 uranium_proto
tools/                   cpp/(C++ 라이브러리 빌드), openbw/, oss/, eval/(측정 명령 실행 파일 → `uranium.measure`, 호스트 목록), archive/(공용 드라이브 압축 보관), worker/, bwapi-tables/(BWAPI 표 생성, Python), env.sh·env.ps1, build_common.sh·build_common.ps1, pins.txt
tables/                  버전별 표([013][s013]: BWAPI 타입·행동·리플레이 명령·SC:R 표)
tests/                   python/(pytest, CPU 기준, `-m gpu` 장치 비교), fixtures/
config/                  평가·게임 설정(`*.toml`), plans/, protocol/, ladder/, hosts.example.toml
third_party/             OpenBW·BWAPI·T1 봇 소스(git 제외) + patches/
runs/                    코드 기본 출력 (git 제외)
local/                   장비별 (git 제외)
  work/<작업>/ scripts/ sc_data/(맵·OpenBW 데이터·캐시)
```

## 코딩 규칙
- 모델 코드는 장치 무관, 실행 시 `torch.device`로 고른다. 단위 테스트 CPU, 장치 비교 pytest `gpu` 마커 ([032-R1][s032]).
- **최적화는 모델 동작 유지** ([032-R19][s032]): 같은 수식의 빠른 구현만. 구조·헤드·해상도·distance bias·dropout·손실·하이퍼파라미터 불변. 학습 최악 모양은 Windows CUDA 학습 호스트, 추론 최악 모양은 Linux ROCm 추론 호스트 메모리 예산([060-R3][s060])에서 돌아야 채택.
- 버전별 ID·오프셋은 데이터 테이블로만 ([013-R1][s013]).
- **개인·보안 정보 금지** ([001-R10][s001]): 추적 파일 전부(코드·config·문서·커밋)에 IP, 호스트 이름, 계정, 이메일, 개인 경로, 자격 증명 금지(`<server>`, "Linux ROCm 호스트"로). 예외: 제3자 라이선스 고지 파일(원 저작자 표기 그대로). 장비 종류·모델명·번호·상태는 추적하지 않는 config, `docs/report/`, `docs/timeline.md`에만. 나머지 추적 파일은 OS·백엔드로만.
- **설정은 `.env`** ([001-R9][s001]): 루트 `.env`(git 제외), 프로세스 환경변수 우선. 새 키는 `.env.example`에도.
- 결정론: executor와 feature 추출은 같은 입력이면 같은 출력. C++는 Windows(MSVC)·Linux(GCC) 빌드 사이 비트 일치 ([031-R7][s031], [030-R1][s030], [062][s062]).
- **중단 후 재개**: 모든 작업(build·학습·측정·판 생성·원격 작업·포팅·정리)은 중단 뒤 같은 지점에서 재개 가능. 장기 작업 완료 조건에 재개 시험(중간에 끊고 이어 돌린 결과 = 끊지 않은 결과). 세부는 각 spec.
- 각 spec의 AC는 테스트나 벤치로 검증.
- **주석 금지**: 코드·config에 주석을 쓰지 않는다. 예외는 실행에 쓰이는 것만: 지시문(`# noqa`, shebang), argparse가 `__doc__`로 보여 주는 모듈 설명, `.env.example`의 키 설명, `.gitignore`. 생성 스크립트도 생성하는 config·plan·표에 주석을 쓰지 않는다.
- **리뷰**: master 반영 전 별개 리뷰어 에이전트로 spec 적합성·코드 품질 리뷰. 지적은 반영하거나 안 한 이유를 남긴다.
- **git**: worktree 브랜치 `fetch` → `rebase origin/master` → 테스트 → `push origin HEAD:master`(fast-forward), merge 커밋 금지. 뒤에 메인 사본(루트 `master`) `pull --ff-only`. 커밋 안 된 변경이 있거나 `master`가 아니면 건드리지 않고 알린다.
- **커밋 메시지**: `<type>: <subject>` + 빈 줄 + `[body]`. type은 feat, fix, docs, test, chore, refactor, style. 제목 50자 이내.
- **대규모 배치(4시간 이상) 전**: 출력에 영향 주는 결정이 모두 확정·구현됐는지 확인, 표본으로 build → 학습 끝까지 먼저. 영역 ② 첫 전체 build 예외: 최종 코드 표본 build와 로더·C++ 정답 읽기 시험 선행, 새 학습 코드 끝까지 시험은 전체 build 뒤([040-R29](docs/spec/2026_10_15_22_24_040-replay-dataset.md), 사용자 결정 K422).
- 게임 데이터(MPQ, CASC 추출물, 맵, 리플레이)는 커밋하지 않는다.

## 문서 규칙
- 문서는 `docs/` 안에만(폴더는 저장소 구조). 새 문서 이름 `YYYY_MM_DD_HH_mm_<이름>.md`(작성 시각). 고정 이름: `docs/timeline.md`, `docs/guide/*`, `docs/spec/README.md`. 루트에는 `AGENTS.md`, `CLAUDE.md`(`AGENTS.md` 참조만), `README.md`만.
- 짧게. 대상: 문서·커밋 메시지·리포트·코드 안 문자열(도움말·오류 메시지). 평서문 대신 명사형·짧은 구절, 표·목록. 인사·맺음말·군더더기 접속사·서술·경위·중복 금지. 다른 문서 내용은 링크.
- 코드(`042-AC1`, `AMB-…`, BC 같은 약어)만 쓰지 않는다. 문서에서는 출처 문서를 링크하고, 사용자에게 설명할 때는 그 코드가 담긴 문서를 함께 밝힌다.
- timeline: `## YYYY-MM-DD` 아래 `- HH:MM — 한 일 ([근거](경로))` 한 줄(최대 두 줄). 결정·발견·장시간 실행 시작/끝·새 리포트. 지우지 않고 `정정:`. 상세 [머리말](docs/timeline.md).
- 실험 리포트에는 실험 전 배경·예상과 진행 기록.

## 파일 생성 규칙
- 로그·임시 출력·일회용 스크립트 `local/work/<작업>/`, 장비별 재사용 스크립트 `local/scripts/`, 게임 데이터 `local/sc_data/`. 직접 만드는 로그·스크립트·임시 파일은 `local/` 밖(홈, `/tmp`, 루트, 추적 폴더)에 두지 않는다. 예외: 코드·빌드 기본 출력(`runs/`, `build/`), 다른 장비와 나눌 결과(공용 드라이브). 모든 장비 동일.
- 백업 파일(`.bak`, `.orig`, 복사본) 금지. 되돌릴 것은 git으로.
- 임시 문서 금지. 근거로 쓰는 산출물(체크포인트·로그·평가 출력)은 남기고 위치를 문서에 적는다. 공용 드라이브에 사본이 있으면 로컬·git 사본은 지운다. 나머지 임시 파일은 그 작업에서 지운다.
- 구조 개편 같은 단절 때 옛 근거는 작은 파일만 보관, 큰 중간물은 삭제 가능(삭제 목록은 사용자 승인).

## 명령어
상세: [commands.md](docs/guide/commands.md), SC:R [scr.md](docs/guide/scr.md).
- 테스트: `<venv python> -m pytest tests/python`(GPU 호스트 `-m gpu`도, C++ 시험은 라이브러리 없으면 skip, `URANIUM_CPP_REQUIRED=1`이면 실패)
- 빌드: `tools/openbw/build.sh` → `build_bridge.sh`(Windows `.ps1`), `tools/cpp/build.sh`(Windows `.ps1`), `uv pip install --python <venv python> -e .`
- 게임: `python -m uranium hostd serve`(OpenBW 인스턴스 데몬), `python -m uranium run --plan config/plans/<plan>.toml`, `python -m uranium calibrate`
- 리플레이: `python -m uranium.shard.build`
- 작업자 `python -m uranium worker`, 감시 `python -m uranium supervise`, manifest `python -m uranium manifest`
- 래더 리플레이 수집: `python -m uranium ladder` ([043][s043])
- 평가·측정: [measurement_protocol.md](docs/guide/measurement_protocol.md), `tools/eval/`

[s001]: docs/spec/2026_10_15_22_24_001-system-architecture.md
[s010]: docs/spec/2026_10_15_22_24_010-game-protocol.md
[s011]: docs/spec/2026_10_15_22_24_011-bridge-openbw.md
[s012]: docs/spec/2026_10_15_22_24_012-bridge-remastered.md
[s013]: docs/spec/2026_10_15_22_24_013-version-mapping.md
[s021]: docs/spec/2026_10_15_22_24_021-opponent-pool.md
[s030]: docs/spec/2026_10_15_22_24_030-observation.md
[s031]: docs/spec/2026_10_15_22_24_031-action-space.md
[s032]: docs/spec/2026_10_15_22_24_032-model-architecture.md
[s041]: docs/spec/2026_10_15_22_24_041-imitation-learning.md
[s042]: docs/spec/2026_10_15_22_24_042-rl-training.md
[s043]: docs/spec/2026_10_16_22_48_043-ladder-replay-collector.md
[s060]: docs/spec/2026_10_15_22_24_060-infra.md
[s061]: docs/spec/2026_10_15_22_24_061-shared-storage.md
[s048]: docs/spec/2026_12_05_08_06_048-six-frame-shard.md
[s062]: docs/spec/2026_12_05_08_06_062-rust-migration-cpp.md
[amb]: docs/spec/README.md
[ms]: docs/spec/README.md#마일스톤
