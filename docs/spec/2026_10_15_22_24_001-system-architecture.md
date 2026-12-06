# 001 — System Architecture

- **Status**: Approved (**2026-12-06 개정 2(코디네이터 판단 2026-12-06)**: 12-06 결정 기록과 대조해 바로잡음 — step 길이를 S(현재 6)로. 2026-10-15, **2026-12-05 전면 개정**: Rust 제거, Python + C++ 구성(062), 같은 장비 공유 메모리·원격 TCP(R2), 에이전트 서버 C++ 소켓·배치 묶기·feature + Python 추론·MCTS 파동 루프(R6), `PrivilegedSummary`·상대 시야 관측 쓰임(R7), 브리지 안 재생 build(R3), 빌드 매트릭스(R8), `.env` 읽기(R9), 구성·의존 방향·데이터 흐름·인터페이스, AC2 탐색 판 재현 범위, AMB-001-2 재결정. **2026-11-16 개정(crate 재배치, 사용자 확인 2026-11-16)**: shard 형식·분할 규칙을 `uranium-data`로, 호스트 배치 레이아웃을 `uranium-env`로, 분기 게임·운영 지표·양보·항복 판정을 새 crate `uranium-match`로 옮김(Cargo Workspace·의존 방향·R8). **2026-11-09 개정(모델 2)**: R7 privileged를 learner 안 보조 목표 정답으로도 사용(032-R24), 사용자 확인 2026-11-09. 2026-10-23 개정: 학습·추론을 Python + PyTorch로 전환(AMB-000-4) — 구성도, R6 batch broker, R8 빌드 매트릭스, R9 Python, R10 ROCm 표기, Cargo Workspace·Python 패키지, 데이터 흐름, 의존 방향. 2026-10-17 개정: 스케줄러를 `uranium-runner` crate로 분리(AMB-001-3), 에이전트 서버의 모델 정책·배치 추론 / `uranium-runner` 라이브러리화, `uranium-train rl`(3단계 계획 승인). 2026-10-22 개정: R1·Cargo Workspace에서 `uranium-adapter` 계획 삭제, `bridge/scr` 자체 workspace(AMB-001-5, 사용자 결정). 2026-10-19 개정: 001-R10 장비 표기 규칙(G-D9, 사용자 결정), R1·Cargo Workspace 표기 정정: 현재 매핑 테이블 위치를 적고 `uranium-adapter`를 M7 예정으로 표시)
- **Related**: [010](2026_10_15_22_24_010-game-protocol.md), [011](2026_10_15_22_24_011-bridge-openbw.md), [012](2026_10_15_22_24_012-bridge-remastered.md), [020](2026_10_15_22_24_020-env-orchestration.md), [060](2026_10_15_22_24_060-infra.md), [061](2026_10_15_22_24_061-shared-storage.md), [062](2026_12_05_08_06_062-rust-migration-cpp.md)

## Purpose
프로세스 구성, 네트워크 토폴로지, 언어(Python·C++) 경계, 데이터 흐름을 정의한다.

## 구성도
```
 [게임 호스트 (Linux/Windows)]                              [Windows CUDA 학습 호스트 (학습은 여기만)]
 hostd(Python) ◄──제어 TCP── 러너(Python)                  Python 프로세스 `python -m uranium`
   ├ 대전: BWAPILauncher ×2 (1v1 LAN)                         ├ PyTorch 학습·추론, MCTS 파동 루프(Python)
   │   ├ C++ 브리지 ══ 같은 장비: 공유 메모리 / 원격: TCP ══►  └ C++ 라이브러리(ctypes): 소켓·배치 묶기·feature·executor·MCTS 트리
   │   └ 상대: C++ 브리지(셀프플레이·T0) | OSS 봇
   └ 재생 build: BWAPILauncher(replay) + C++ 브리지 ── 두 시야 shard(048) ──┐
                                                                            ▼
 [Linux ROCm 호스트] GPU 추론(같은 Python 에이전트 서버, PyTorch ROCm 순전파) + 학습 외 CPU 작업(게임·build·추출)
                                                                              [공용 드라이브 (SMB)] checkpoints/ · datasets/ · locks/
 [SC:R PC] 보류(012)
```

## Requirements
| ID | 요구사항 |
|---|---|
| 001-R1 | **MUST** 에이전트 코어(feature, model, executor)는 게임 버전을 모른다. 버전 의존 코드는 브리지와 013 매핑 표에만 둔다. 버전별 표는 표 폴더 한 곳(`tables/`, 013-R1)에 두고 코드는 표를 읽기만 한다. SC:R 표 3개도 같은 폴더에 둔다. 별도 변환 계층(`uranium-adapter`)은 만들지 않는다(2026-10-22 사용자 결정, AMB-001-5: SC:R 원시 ID가 BW와 같고 정규화는 브리지 안에서 끝난다) |
| 001-R2 | **MUST** 브리지와 에이전트는 [010](2026_10_15_22_24_010-game-protocol.md) 프로토콜로만 통신한다. 같은 장비는 공유 메모리(이벤트/futex 대기, 회전 대기 없음), 원격은 TCP다. 두 경로의 메시지 형식은 같다(010-R1) (2026-12-05 개정. 이전: 같은 호스트든 원격이든 같은 TCP 경로) |
| 001-R3 | **MUST** 브리지는 얇게 유지한다. 상태 직렬화, 명령 실행, 시야 필터링만 하고 의사결정 로직은 넣지 않는다. 재생 build의 열 인코딩·압축·shard 쓰기([048](2026_12_05_08_06_048-six-frame-shard.md))는 브리지 안에 둔다 (2026-12-05 개정) |
| 001-R4 | **SHOULD** OpenBW 호스트를 추가할 때 코드 수정 없이 설정 파일만 바꾸면 되게 한다 |
| 001-R5 | **MUST** 학습 모드는 lockstep(게임이 에이전트 응답을 기다림), 실전(SC:R) 모드는 realtime(데드라인 초과 시 무명령)으로 동작한다 |
| 001-R6 | **MUST** 에이전트 서버가 listen하고 브리지가 접속한다(같은 장비는 공유 메모리 연결, 001-R2). 서버는 원격 PC 또는 같은 PC일 수 있다. 셀프플레이에서는 두 브리지가 같은 서버에 접속하고 `game_id`/`slot`(010-R9)으로 구분한다. 소켓·공유 메모리 처리, 배치 묶기, feature 추출, executor, MCTS 트리는 C++ 라이브러리가 하고 Python이 ctypes로 부른다. feature는 미리 잡은 pinned 배치 버퍼에 C++가 직접 쓰고 배치당 장치 전송은 한 번이다. 모델 추론과 MCTS 파동 루프(C++ 트리에서 펼칠 노드 묶음을 받아 한 배치로 추론)는 Python(PyTorch)이 한다. 배치는 모델 키(체크포인트 × 샘플링 모드)별로 묶는다 (2026-12-05 개정. 이전: Rust 스레드 + batch broker) |
| 001-R7 | **MUST** 학습 전용 정보(`PrivilegedSummary`, 상대 시야 관측)는 학습 경로로만 흐른다: 학습 중 세계 모델 조건 입력, 세계 모델 정답(privileged 변화), belief 정답, critic 입력. 추론 서버의 정책 경로·`act()`·탐색 입력에는 들어가지 않는다(030-R9, 032-R11). 판 중 실전 경로에는 상대 시야가 없다. 새로 두는 판은 판 중 에이전트가 본 것·행동 확률·가치만 기록하고, 상대 시야·privileged는 판 뒤 `.rep` 재생 build로 만든다(048) (2026-12-05 개정. 이전: learner·value head, `aux_priv` 정답) |
| 001-R8 | **MUST** Python 패키지 `uranium`과 C++ 라이브러리·브리지·hostd는 Linux와 Windows 모두에서 빌드·실행된다(Unix 전용 API 금지). Python은 CPython 3.14(free-threaded 빌드 아님)다. C++는 C 함수로 내보내고 Python 표준 `ctypes`로 부르며, 빌드는 CMake로 GCC·MSVC 모두에서 된다. C++ 범위·빌드 경로·두 컴파일러 계산 일치는 [062](2026_12_05_08_06_062-rust-migration-cpp.md). PyTorch는 GPU를 쓰는 호스트만 백엔드별 빌드를 쓴다: 학습 호스트 CUDA, Linux ROCm 추론 호스트 ROCm. 그 밖 호스트는 GPU를 쓰지 않는다(060) (2026-12-05 개정. 이전: Rust crate·maturin `uranium._core`, ROCm 학습) |
| 001-R9 | **MUST** 호스트별 설정(경로, 주소, 포트, 디버그 옵션 등)은 저장소 루트의 `.env` 파일에서 읽는다. `.env`는 git에 올리지 않는다(`.gitignore`). 같은 이름의 프로세스 환경변수가 있으면 그 값이 `.env`보다 우선한다. 쓸 수 있는 키와 설명은 값 없는 템플릿 `.env.example`로 커밋한다. 셸 프로필(`.bashrc` 등)에 설정을 두는 방식은 쓰지 않는다. Python 진입점(`python -m uranium`)은 시작 시 `.env`를 읽고(같은 우선순위), 셸 스크립트는 `tools/env.sh`로 읽는다. 작업자가 Python 학습 자식을 띄울 때 쓰는 인터프리터는 `URANIUM_PYTHON`이다. 비밀번호 같은 자격 증명은 `.env`에도 두지 않고 OS 자격 증명 저장소나 권한 600 파일(예: cifs credentials)에 둔다 (2026-10-15 사용자 결정. 2026-12-05: Rust 바이너리 문구 삭제) |
| 001-R10 | **MUST** spec, 문서, 리포트, 코드 주석, 커밋 메시지에는 IP 주소, 호스트 이름, 계정 이름, 이메일, 개인 경로(`/home/<user>` 등), 자격 증명 같은 개인·보안 정보를 쓰지 않는다. 필요하면 `<server>`, `<user>` 같은 자리표시자를 쓰고 실제 값은 `.env`에만 둔다. `127.0.0.1` 같은 루프백 주소와 예시 사설 대역 표기는 예외다 (2026-10-15 사용자 결정). 저장소에 넣은 제3자 소스의 라이선스 고지 파일(`cpp/extern/LICENSES/` 등, 원 저작자 표기 그대로)도 예외다 (2026-12-05 사용자 결정). **장비 표기(2026-10-19 사용자 결정, G-D9, AMB-001-4)**: git이 추적하는 파일(spec, 코드·주석, 추적되는 config, docs, AGENTS.md·CLAUDE.md, tools 스크립트)에는 장비 종류·상태(보드·GPU 모델명, 장비 번호, 특정 PC 이름·사양, 어느 장비가 어떤 역할을 할 수 없는지 등)를 쓰지 않고 OS와 백엔드(Linux/Windows, CUDA/ROCm/CPU)로만 표기한다(2026-10-23: 학습 백엔드가 Vulkan에서 ROCm으로 바뀌어 표기도 바꿈). 장비 표기는 git이 추적하지 않는 config와 리포트(`docs/report/`)에만 쓸 수 있다 |

## 구성 (2026-12-05)
| 위치 | 언어 | 역할 |
|---|---|---|
| `python/uranium/` | Python | 진입점 `python -m uranium`, hostd(020)·러너(020)·공용 드라이브 저장소(061)·작업자·감시(060-R6, 061-R13)·manifest, 에이전트 서버·추론, MCTS 파동 루프, 모델(032)·학습(041·042), 경기 판정·분기·운영 지표·항복(051·052), `.rep` 파서·SC:R 리플레이 변환(040, 013-R6), build 작업 분배·메타, 래더 수집기(043) |
| `tools/bwapi-tables/` | Python | BWAPI 표 생성 도구(BWAPI 소스 → `tables/`, 013-R1) |
| `bridge/openbw/` | C++ | OpenBW 브리지(011): BWAPI shim, 관측·명령, 시야 필터, 공유 메모리·TCP, 재생 build(두 시야 → 열 인코딩 → 압축 → shard 쓰기, 048) |
| `cpp/` | C++ | 에이전트 쪽 라이브러리: 프로토콜 코덱, 소켓·배치 묶기·pinned 버퍼 쓰기, feature 추출(030)·행동 마스크(034)·executor(031)·맵 사전계산, MCTS 트리(037), T0 규칙 봇(021), shard 디코드·미리 읽기·학습 때 레이블 계산(048), PKWare 해제. 범위 목록은 [062](2026_12_05_08_06_062-rust-migration-cpp.md) |
| `tables/` | 데이터 | 013 버전별 표(SC:R 표 포함) |
| `pyproject.toml` | — | Python 패키지 빌드. C++는 CMake 별도 명령([062](2026_12_05_08_06_062-rust-migration-cpp.md)) |
- 삭제(2026-12-05): Rust crate 전부(`uranium-proto`·`env`·`match`·`data`·`store`·`league`·`train`·`replay`·`hostd`·`agent`·`runner`·`py`·`scripted`·`ladder`·`bridge-openbw`), `bridge/scr`(SC:R 재개 때 C++로 새로, 012), `tools/casc-extract`(추출물 유지, 011-R13). `uranium-league`·증류·`bc-epoch`는 옮기지 않는다(리그는 [042](2026_10_15_22_24_042-rl-training.md)에서 새로 구현).

## 데이터 흐름 (학습 판 1 step)
1. 브리지가 프레임 `f = 1 + Sk`에서 `RawFrame`을 보낸다(step 길이 S, 현재 6, 031-R9·011-R15).
2. 에이전트 쪽 C++ 라이브러리가 여러 세션의 관측을 feature로 바꿔 pinned 배치 버퍼에 쓴다([030](2026_10_15_22_24_030-observation.md)).
3. Python이 배치를 한 번에 추론하고, 탐색을 쓰면 MCTS 파동 루프로 C++ 트리를 펼쳐 행동을 고른다.
4. executor(C++)가 의미 단위 행동을 `Command` 목록으로 바꿔 브리지로 보낸다.
5. 브리지가 명령을 실행하고 S프레임 진행한 뒤 1로 돌아간다.
6. 판 중 기록은 에이전트가 본 것·행동 확률·가치뿐이다. 판 뒤 `.rep`을 재생 build해 두 시야·privileged를 만들고 프레임으로 합친다([048](2026_12_05_08_06_048-six-frame-shard.md)).

- **의존 방향 (2026-12-05)**: Python → C++(ctypes, C 함수). C++ 라이브러리는 Python을 부르지 않는다. 브리지와 에이전트 쪽 라이브러리는 프로토콜 코덱만 함께 쓰고 서로 링크하지 않는다. T0는 에이전트 쪽 라이브러리다(001-R3). RL 프로세스 구성은 [042](2026_10_15_22_24_042-rl-training.md).

## Interfaces (요약)
```
세션 1개 (에이전트 쪽 C++ 라이브러리, C 함수로 내보내 Python ctypes로 부름)
  hello()     -> Hello                                  backend, mode, game_id, slot
  game_info() -> GameInfo
  observe()   -> (RawFrame, Option<PrivilegedSummary>)  privileged는 lockstep 학습 모드에서만
  act(cmds, advance_frames, valid_until_frame)
  result()    -> Option<GameEnd>
```

## Acceptance Criteria
- 001-AC1: 같은 에이전트 진입점이 설정 플래그(`--backend openbw|scr`)만 바꿔서 두 백엔드에 접속한다. SC:R 쪽은 012 보류(**[SPEC DEFERRED(M7)] AMB-012-7**)를 따른다.
- 001-AC2: OpenBW 호스트가 원격 PC(TCP)에 있어도 같은 장비(공유 메모리)와 같은 결과를 낸다. 같은 seed와 같은 명령 시퀀스로 결정론적 재현이 되어야 한다. 탐색(MCTS)을 붙인 판은 판 재현을 요구하지 않는다. 대신 C++ 트리 논리가 같은 신경망 출력을 넣었을 때 CPU 기준 구현과 같은 출력을 낸다(037, [062](2026_12_05_08_06_062-rust-migration-cpp.md)).

## Risks & Open Questions
> **[SPEC DEFERRED(M7)] AMB-001-1**: SC:R 실전 시 추론을 어디서 할지 정해야 한다. M7에서 지연을 측정한 뒤 사용자 확인을 받는다.
> - 기본안(미확정): SC:R PC에서 로컬 추론(2026-10-23부터 PyTorch, 실전 PC는 CUDA 학습 호스트와 같은 PC — AMB-012-2)
> - 대안: LAN 너머 학습 호스트의 추론 서버에 요청
> - 확인 필요: SC:R PC의 GPU 사양

- **확정 (2026-10-15, AMB-001-2. 2026-12-05 재결정)**: OpenBW 브리지는 C++다.
  - 외부 라이브러리(BWAPI 등) 연결은 얇은 C++ shim이다.
  - 성능·메모리가 결정적인 부분은 C++ 라이브러리로 만들어 Python에서 링크한다. 범위는 [062](2026_12_05_08_06_062-rust-migration-cpp.md).
  - (이전: shim은 C ABI 중계만, 로직은 Rust staticlib.)
