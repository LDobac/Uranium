# Uranium

스타크래프트1 테란 밀리 AI 봇. 리플레이 모방 학습(BC) → 강화학습(RL). 학습은 OpenBW(1.16.1), 실전은 SC:R 로컬·LAN 커스텀 게임.
학습·추론·게임 실행·데이터·저장소는 Python + PyTorch(`python -m uranium`), 성능·메모리가 결정적인 부분은 C++(ctypes 연결).

## 현재 상태
- 시간순 기록: [docs/timeline.md](docs/timeline.md)
- 세계 모델 개편: [조사 리포트](docs/report/survey/2026_12_03_15_41_world_model_bot_architecture.md), [관문 지표 정의서](docs/report/plan/2026_12_05_01_44_gate_metrics.md)
- 릴리스: [checkpoint1](docs/report/release/2026_11_08_12_21_checkpoint1.md), [checkpoint1_rl](docs/report/release/2026_11_08_13_35_checkpoint1_rl.md), [checkpoint2](docs/report/release/2026_11_17_09_05_checkpoint2.md), [checkpoint3_4](docs/report/release/2026_11_27_21_37_checkpoint3_4.md)

## 문서 위치
- 요구사항(단일 진실 공급원): [docs/spec/](docs/spec/README.md)
- 실행 안내: [docs/guide/](docs/guide/) — 명령 [commands.md](docs/guide/commands.md), SC:R 실전 [scr.md](docs/guide/scr.md), 경로 측정 [measurement_protocol.md](docs/guide/measurement_protocol.md)
- 리포트: `docs/report/<목적>/`(advice, bench, experiment, investigation, milestone, plan, release, review, survey)

## 빠른 시작
- 설치·`.env`·빌드: [commands.md 1절](docs/guide/commands.md#1-설치설정), 명령 대응표 [0절](docs/guide/commands.md#0-명령-현황-2026-12-06-rust-삭제-뒤)
- 게임 실행: `python -m uranium hostd serve` → `python -m uranium run --plan config/plans/<plan>.toml`([3절](docs/guide/commands.md#3-게임-실행))
- 리플레이 → shard: `python -m uranium.shard.build`([6절](docs/guide/commands.md#6-리플레이))
- 래더 수집: `python -m uranium ladder`([12절](docs/guide/commands.md#12-래더-수집))
- 옛 BC·RL 학습 명령(7·9절)은 이관 안 됨(기록)
- 테스트: `<venv python> -m pytest tests/python`
