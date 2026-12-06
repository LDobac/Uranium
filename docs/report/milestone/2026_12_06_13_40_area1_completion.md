# 영역 ① 완료 보고

- 상태: **완료**(사용자 완료 선언 대기, 6절)
- 기준: master `4c4bec40`(2026-12-06 13:47). 계획 [area1_cleanup_port](../../../local/work/migration/plan/area1_cleanup_port.md) 5절 E1~E13, P9.5, K58·K319·K420
- 표시: [확인] 기록·파일·시험 확인 / [계산] 확인값으로 계산 / [추정] 가정 낀 값 / [미확인] 이번에 못 봄
- 근거 약칭: PROGRESS = `local/work/area1/<줄기>/PROGRESS.md`, timeline = [timeline](../../timeline.md), 결정 K = `local/work/migration/DECISIONS*.md`

## 0. 요약

| 구분 | 수 |
|---|---|
| 충족 | E1~E13 전부(13/13) |
| 조건 줄여 충족 | E5(1660ti 제외, K420), E6(분기 판 051 영역 ②로) |
| 영역 ②로 넘김 | 5절 19건 |
| 사용자 확인 | 6절(완료 선언). 삭제 후보 4.4는 삭제됨 |

## 1. 완료 조건 대조 (계획 5절)

| # | 조건 | 판정 | 증거 | 남은 것·넘김 근거 |
|---|---|---|---|---|
| E1 | spec·AGENTS·README 개정, 048·062 Approved, 035·036·037 미착수 | 충족 [확인] | README 인덱스 048·062 Approved, 035~037 spec 파일 없음. 개정 505b53c8·a0a60794·9d546ed5 등 | — |
| E2 | Rust·`_core`·Cargo 없음, 참조 0, 시험 통과 | 충족 [확인] | 98a90198(crate 13개·Cargo 삭제), 4cb2c427, 1eef06a1, f6ba3cd5. 코드·도구·config Rust 참조 0(남은 문자열: C++ `cargo` 변수, `tools/pins.txt` zstd 소스 URL). 메인 사본 미추적 `target/`·`_core` pyd 삭제 끝. pytest not gpu 866 통과(dp8 리뷰, 실패 3 = 알려진 환경) | — |
| E3 | 옛 모델 코드·`releases/` 없음 | 충족 [확인] | 메인 사본 `releases/` 없음, 최상위 = AGENTS 구조 | P3.7·P3.8 개별 커밋 대조 [미확인] |
| E4 | 백업 해시 일치, 옛 경로 대응표 문서 | 충족 [확인] | 백업 `archive/migration_area1/`(SHA256SUMS 21,998개 일치), 백업 복사 재개 시험 305/305(PROGRESS p93). 대응표: [commands](../../guide/commands.md) 0절 "옛 로컬 경로 → 백업 위치"(b5e4edba) | — |
| E5 | C++·build 도구·로더·feature·마스크·executor·정답 다섯 대 빌드·시험, MSVC·GCC 비트 일치 | 충족, **1660ti 제외**(K420) [확인] | master `c6694b7c` 재빌드: bc250_1·bc250_2·asus C++·브리지, pytest bc250 140 통과·asus 138+skip 2(CUDA 없음), 리플레이 관측·명령·사건·메타·스텝·묶음 해시 세 장비 = 이 PC(`local/work/master_rebuild_c6694b7c/PROGRESS.md`). 비트 일치: T0 golden·63조합(E), feature·shard·로더 digest(G·H·C2) | 1660ti: 사용자 허락 안 함 → 그 장비 없이 마무리(K420) |
| E6 | 실행기·hostd·에이전트 서버·T0 C++·분기·운영 지표·저장소·작업자·평가 작업자·래더 수집기 동작 | 충족, **분기 판 제외** [확인] | 실행기·calibrate·cmddump·opsdump(D), 에이전트 서버·T0(E, golden 해시 MSVC+GCC), 저장소·작업자(F), eval-worker(b3f2ab85), 래더 수집기 Python(60804fa3) | 분기 판 051(`uranium-match`)은 영역 ②에서 새로(코디네이터 판단 12-06, 계획 P7.1 행) |
| E7 | 표본 build 통과, 단가·크기·디코드 속도, 전체 build 어림 | 충족 [확인] | P9.1: 225관점·형식 오류 0, 1,988 B/step, 12.94 ms/step, 디코드 1,758 step/s([replay_build_sample](../experiment/2026_12_05_18_36_replay_build_sample.md)). 어림: 3절(DP8 반영) | feature·정답 읽기 약 390 step/s(필요 250~310) → 5절 1번 |
| E8 | 재개 시험 전부 통과 | 충족 [확인] | PROGRESS p93: 측정 표·eval-worker·래더 수집기·삭제 도구·build·백업 복사. dp8 목록 도구 include-run 재개 시험(PROGRESS dp8) | 발견 3건 중 `.part` 잔여는 aefa071c로 고침(1시간 넘은 `.part` 다음 쓰기 때 삭제). 나머지 2건 5절 15번·삭제 도구 용량 합 |
| E9 | DP1~DP8 답 기록, 출처 목록 확정 | 충족 [확인] | DP1 K356, DP2 K361, DP3 K362, DP4 K356·K357, DP5·DP6 K365, DP7 K415, DP8 K418·K419(master 4c4bec40, AMB-040-14 해제, 리뷰 `area1/dp8/review/review.md`). 출처 표 3절 | — |
| E10 | 래더 수집 중, 하루 수집량 기록, 전체 build 때 영구 정지 대기 | 충족 [확인] | Python 루프 12-05 16:24 재시작, 401 처리 5061cb7a, `daily_counts.csv` | 영구 정지는 영역 ② 전체 build 시작 때(D30) |
| E11 | 관문 지표 정의서, 050 개정본 | 충족 [확인] | [gate_metrics](../plan/2026_12_05_01_44_gate_metrics.md), 050 Approved | — |
| E12 | 평가 seed 범위 표·검사기, 호스트별 동시 판 수 | 충족 [확인] | `runner/seeds.py`·`plan.py`·`evaljob.py`, `host_games` 키(a6f41aaa) | 실제 값은 영역 ② ②.9.1 뒤 |
| E13 | 옛 실행 파일·`_core` 보관본 삭제 기록 | 충족 [확인] | 공용 `archive/migration_area1/old_rust_bin/` **11파일 36,318,736 B 삭제**(초안 "10파일" 정정). 삭제 전 T0 해시 일치·P9.1~P9.4 끝·사용자 확인 | — |

## 2. 계획 단계 결과

| 단계 | 상태 | 비고 |
|---|---|---|
| P0~P3 | 끝 | 대응표 b5e4edba(E4) |
| P4 | 끝 | |
| P5.1~5.7 | 끝 | 넘김 5절 |
| P6.1~P6.7 | 끝(분기 판 051 제외) | |
| P6.8 | 끝: T0 63/236(K415) | [p68](../experiment/2026_12_06_02_28_p68_t0_oss_executor_check.md) |
| P7.1·P7.2 | 끝 | 가이드 명령 표본 실행 [미확인] |
| P8.1 | [미확인] | 공용 `local/sc_data` 사본 기록 안 봄 |
| P8.2·P8.3 | 끝, 1660ti 제외(K420) | c6694b7c 재빌드·해시 일치(E5) |
| P9.1~P9.3 | 끝 | E7·E8 |
| P9.4 | 끝(DP8 반영) | 3절 |
| P9.5 | 이 보고 | |

## 3. 출처별 판 수·규모 (DP8 반영)

### 3.1 DP8 확정 판 수 [확인]

| 출처 | 판(관점) | 쓰임 | 근거 |
|---|---|---|---|
| 옛 DAgger(압축본에서 풂) | 900 | 세계 모델 전용 | `area1/dp8/model/model.tsv` |
| 예전 평가 판(eval self) | 19,349 | 세계 모델 전용 | 같음 |
| T0 botgen(p68 236 · 상한 245) | 481 | 교사 | `area1/dp8/teacher/teacher.tsv` |
| Iron(T0 상한) | 108 | Iron 규칙 | 같음 |
| 분기 표본·시험 job | 251 | 제외 | K419 |
| 목록 합 | model 27,544행, teacher 10,160행 | | 세 목록·사람 출처 사이 같은 sha·내용 키 0 |

### 3.2 전체 규모 다시 계산

방법은 [p92 어림](../../../local/work/area1/p92/estimate.md) 그대로(단가·B/step 같음), DP8 확정 판으로 더함. 판 길이는 리플레이 헤더 프레임 [확인](옛 DAgger 900은 이번에 헤더 읽음, eval·교사는 기존 스캔). 용량·시간은 표본 단가 적용 [추정]. 스크립트 `local/work/area1/p95/recalc.py` → `recalc.json`.

| 항목 | DP8 전 | DP8 더함 | 합 |
|---|---|---|---|
| 관점 | 약 71,300 | +20,838 | **약 92,100** |
| step | 2.60억 | +0.94억 | **3.54억** |
| 공용 드라이브 디스크 | 530 GB | +96 GB | **약 627 GB** [추정] |
| 학습 호스트 로컬 격자 | 237 GB | +44 GB | **약 281 GB** [추정] |
| build 시간, 작업 큐(bc250 2대 + asus) | 40.2 h | +10.0 h | **약 50 h** [추정] |
| build 시간, 정적 분배(24부분) | 46.5 h | | **약 58 h** [추정, 큐 비율로 늘림] |

| DP8 추가 내역 | 관점 | step(백만) | 디스크 GB | 큐 h |
|---|---|---|---|---|
| 옛 DAgger 900 | 900 | 1.81 | 1.6 | 0.14 |
| eval self | 19,349 | 89.73 | 91.2 | 9.56 |
| T0 botgen 481 | 481 | 2.23 | 2.3 | 0.27 |
| Iron 108 | 108 | 0.36 | 0.9 | 0.06 |

- p92의 DP8 후보 어림(관점 +21,134·step +0.94억·+95 GB)과 거의 같음. 차이: 표본 job 251·p68 236 위치 이동, T0 363 → 481 + Iron 108
- 래더는 12-06 수집분까지. 하루 증가분은 p92 4절(step +1~3%)

## 4. 정리 상태

### 4.1 끝난 삭제 [확인]

| 항목 | 크기 | 근거 |
|---|---|---|
| 임시 정리(understand_probe 작업 사본 2대, 원격 `area1_*`·옛 `master_rebuild_*`, 병합 worktree 28개·브랜치) | 약 109 GB | `local/work/migration/cleanup_20261206.md`, K420 |
| `old_rust_bin/` 11파일 | 36,318,736 B | E13 |
| 메인 사본 `target/`·`_core` pyd, 표본 v1 `sample/` | | 삭제 끝 |

### 4.2 원격 장비 남은 폴더 (`~/Workspace/Uranium/local/work/`) — 보관

| 장비 | 폴더 | 크기 | 무엇 | 근거 문서 |
|---|---|---|---|---|
| 세 대 | `area1_p8` | 0.8~1.3 GB | P8 재빌드 기록 | PROGRESS p8 |
| 세 대 | `master_rebuild_c6694b7c` | | 최신 재빌드 | `local/work/master_rebuild_c6694b7c/PROGRESS.md` |
| bc250_1 | `ctx_r` | 69 MB | CTX-R 학습 메모리 실측 | [ctx_t2](../experiment/2026_11_30_05_06_ctx_t2.md) 9절 |
| bc250_2 | `ctx_r_infer` | 36 KB | 추론 서버 메모리 실측(중단) | [iron_teacher](../experiment/2026_11_30_14_07_iron_teacher.md) 12절 |
| bc250_1·2 | `hosts_restore` | 0.6 MB·0.1 MB | 12-01 빌드 복구 | timeline 12-01 |
| bc250_2 | `irn_l` | 134 MB | IRN-L Linux 확인 | iron_teacher 8절 |
| bc250_1 | `iron_unused` | 13 MB | 학습하지 않은 Iron 스텝 셈(원격 실행 폴더) | iron_teacher 17절 |
| bc250_1·2 | `iron_gen2/sample` | 341·317 MB | Iron 생성 표본 | [iron_mass](../experiment/2026_12_02_00_49_iron_mass.md) |
| bc250_1·2 | `iron_mass/runs`·`status`·`mon` | 1.5·1.2 GB 외 | 부분 6·7 run(공용에 안 옮김) | iron_mass 8절 |
| asus | `asus_setup`·`hostd`, bc250 `fix_sc_data.sh` | KB 단위 | 장비 설정 | — |

### 4.3 이 PC `local/work/area1/` — 보관(근거)

| 경로 | 무엇 | 근거 문서 |
|---|---|---|
| `c2/`(2.0 GB) | 표본 v2 build | [replay_build_sample](../experiment/2026_12_05_18_36_replay_build_sample.md) |
| `p92/`, `p95/` | 규모 어림·다시 계산 | 3절 |
| `dp8/model`·`teacher`·`overlap.py` | DP8 목록 | 3.1 |
| `dd/content_keys_v3.tsv`·`scan.tsv` | 같은 판 내용 키 | p92 estimate 입력 |
| `ms/run1`·`run2`, `ts/run2`, `bp/run1` | 모델·교사·분기 목록 | p92 estimate 입력 |
| `x2_scan2/`, `x2_scan/` | 자동화 명단 903·850계정 | p92 estimate, PROGRESS x2 |
| `p8/windows_out`·`windows_digest.json` | P8 Windows 기준 해시 | PROGRESS p8 |
| `l/z1cmp_fix.json`·`src_fix.tar` | 정답 Z1 대조 | PROGRESS l |
| 줄기 `PROGRESS.md`·`review/`(문서) | 줄기 기록 | — |

### 4.4 삭제 후보 — 삭제됨 (12-06, K420 승인)

| 위치 | 크기 | 상태 |
|---|---|---|
| 이 PC `area1/dd/pt`·`pt_all` | 316 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/ms/pytest`·`review/pytest_all`·`review/pt2` | 333 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/runner_fix/pytest-*` | 325 MB | 삭제됨 (pytest 임시(폴더 전체)) |
| 이 PC `area1/l/pt_all`·`pt2` | 250 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/dp8/pt3` | 223 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/ev/pytest_tmp`, `area1/d/pytest_tmp` | 각 207 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/e/pytest_full`, `area1/h/pytest_push_all` | 각 78 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/x2_tmp` | 110 MB | 삭제됨 (pytest 임시) |
| 이 PC `area1/p8/windows_work` | 346 MB | 삭제됨 (P8(c31f1935) 재생 중간물, 해시는 `windows_out`에 남음, c6694b7c 재빌드로 대체) |
| 이 PC `area1/c/obw` | 203 MB | 삭제됨 (P5.4 격리 BWAPI 빌드 트리, 패치 master 반영·재빌드로 대체) |
| 이 PC `area1/wt_dp8` | 45 MB | 삭제됨 (병합된 worktree(K420 범위)) |
| bc250_1·2 `iron_mass/hostd/*/work` | 403·303 MB | 삭제됨 (판별 hostd 임시, 문서에 위치 없음(`hostd.log`만 남기면 됨)) |
| **합** | **약 3.4 GB** | |

## 5. 영역 ②로 넘기는 일

| # | 항목 | 출처 |
|---|---|---|
| 1 | 학습기: shard → batch를 배치 고정 버퍼로(지금 약 390 step/s, 필요 250~310), 무효 비율 관점별 저장 검토 | p91, e |
| 2 | 모델 정책에 `FeatBatch` 연결, 060-R3 메모리 예산으로 `max_bytes` 실측, 다른 스트림 추론·RL `copy=True` | e |
| 3 | 모델 단계(올리기·warm-up·원격 추론 서버), `unit_rejections`, lineage `wm` 지점(K412) | d |
| 4 | 분기 판 051(`uranium-match`) 새로(feed는 bc_cutoff_frame 연결됨) | p71, bp |
| 5 | `TrainSession`·작업자 자식 명령 확정(K385·K386) | f |
| 6 | 반 바퀴 표본을 학습 단계별로 둘지 | g |
| 7 | BC 정답 코드가 `loader.bc_excluded(meta)`로 거르기 | ts |
| 8 | 거리 8·32 행동 요약(048-AC9), 세계 모델·belief 정답 C++(②.2.10), `teacher_drop`(048-R7) | l, p91 |
| 9 | 048-R6·AC6 게임 기록 병합 도구, 에이전트 쪽 관측별 사건 기록 | c2, p91 |
| 10 | 전체 build 직전: 래더 영구 정지(D30) → 자동화 명단(`python -m uranium.shard.automation --jobs 8`) → 분기·probe·B1 줄기 목록 | x, x2, g |
| 11 | 식별 헤더 정규화 v4 검토 | dd |
| 12 | 교사 종류 → 절단 프레임 표(040-R21), 래더 승자 열(043-R8), 048-AC8 새 출처 5관점 | c2, l |
| 13 | `mapgen`·granularity 덤프 생성기 Python 이관(필요 시) | p71, h |
| 14 | `host_games` 값, 평가 관문 plan 값(②.9.1 뒤) | d |
| 15 | 같은 seed 판 리플레이 바이트 차이(브리지 UnitSet 순서, 게임·관측 영향 없음). 고치려면 BWAPI 패치 + 011 개정, 사용자 결정 | nd |
| 16 | 래더 DT 1판 isMoving 비트 차이(옛 BWAPI 원인, 0019 빌드는 차이 없음) | c2 |
| 17 | 옛 shard·로컬 cache·파생물 삭제(②.3.5), 옛 job ops 표는 build 뒤 `opsdump` | 계획 6·7절, p71 |
| 18 | ROCm profiler H2D 이벤트 시험 1건 실패(bc250 2대, 계측 문제) | p8 |
| 19 | 삭제 도구 용량 합 표시 | p93 |

- 영역 ① 안에서 닫음: E4 대응표, 1660ti(K420으로 제외), asus pytest(c6694b7c 재빌드), 원격 임시 폴더, E13, `.part` 잔여(aefa071c)

## 6. 사용자 확인이 필요한 것

| # | 항목 |
|---|---|
| 1 | 영역 ① 완료 선언 → 영역 ② 시작 |

## 7. 한계

- E3·P3·P8.1·P7.2 표본은 PROGRESS·git 대조만, 개별 커밋 대조 안 함
- 3.2 용량·시간은 출처당 5~30관점 표본 단가, eval self는 dagger_m2b 단가로 대신 [추정]
