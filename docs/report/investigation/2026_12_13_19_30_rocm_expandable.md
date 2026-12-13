# ROCm `expandable_segments` 계산 오류: 영향 범위와 막기

- 대상: Linux ROCm 호스트(gfx1013, PyTorch 2.14.1 ROCm 소스 빌드, 2026-11-17 설치)의 PyTorch 할당기 설정 `expandable_segments:True`
- 결론: 켜면 같은 코드·입력의 GPU 출력이 틀리고 실행마다 달라짐 [확인]. 원인(할당기·커널·드라이버 중 어디) 미확인. 진입점에서 거부([060-R9](../../spec/2026_10_15_22_24_060-infra.md), 사용자 결정 2026-12-13), CUDA는 그대로

## 1. 배경·예상
- 발견: 관문 지표 속도 작업(브랜치 `area2-gate-speed`, 2026-12-13)에서 기준 경로 EMA 인코더 출력이 CPU 기준과 다름
- 예상: 할당기 설정만 바꿨을 때 결과가 같아야 함(할당 위치만 다름)

## 2. 근거 (관문 속도 작업 기록, 원자료 `local/work/area2/gatespeed/PROGRESS.md`, 원격 `local/work/area2_gatespeed/`)
| 실행 | 할당기 | 결과 |
|---|---|---|
| EMA 단독 비교(창 하나, 96행 한 번 대 16행씩) | 끔 | 차이 1.5e-7 [확인] |
| 같은 명령 | 켬 | 차이 0.06 [확인] |
| 관문 1창(기준 경로) | 끔 | 초반 `lat_den`이 CPU와 같음 [확인] |
| 관문 1창(기준 경로) | 켬 | CPU와 다름, 두 번 실행끼리도 다름 [확인] |
| 관문 빠른 경로(32행 묶음) | 켬 | 지금까지 CPU와 같음, 보장 못 함 [확인·추정] |

## 3. 켠 곳·시기 (Linux ROCm 호스트만, Windows CUDA 학습 호스트는 대상 아님)
| 곳 | 시기 | 판정 |
|---|---|---|
| master 코드: `train`·`train2`·`imagine_cmp`의 `alloc_default`(`--backend cuda`, 학습용) | 2026-12-12~ | Linux ROCm 호스트에서 이 진입점을 돈 기록 없음 [확인] |
| 호스트 `.env`·셸 설정·`/etc/environment`·systemd 환경, `tools/`·`config/`·`.env.example` | – | 켜는 값 없음 [확인] |
| 관문 속도 작업 스크립트(두 대, `export`) | 2026-12-13 07시~19:01 | 켬 → 다시 측정(아래) |
| 추론 서버 메모리 실측(`ctx_r_infer`, [060] AMB-060-4 ②) | 2026-12-01 | 켠 조합 전에 첫 조합(끔)에서 중단, 켠 실행 없음 [확인] |
| GPU 시험 `test_graph_replay_…_032_r19[True]` | GPU pytest 때 | 시험 안에서만 런타임으로 켬. ROCm에서는 건너뛰게 고침 |
| 옛 `m2b` 줄기 ROCm 게임 추론(`PYTORCH_HIP_ALLOC_CONF`, [045]-R9 ②) | 2026-11-20~11-27 | 켬. 같은 PyTorch 빌드 [확인]. 옛 모델 경로에서도 틀렸는지는 재현 불가(코드·스크립트 삭제) [추정] |

## 4. 영향받은 결과
| 결과 | 처리 | 이유 |
|---|---|---|
| 관문 속도 측정 전부(시간·메모리 여유·동등성·기준 대 빠른 경로 비교·구간 프로파일, 브랜치 보고서 초안 수치) | 다시 측정(변수 없이, 그 작업자가 진행) | 켠 채 잼 |
| 추론 지연·메모리([infer_latency](../bench/2026_12_12_02_52_infer_latency.md)) | 그대로 | 켜지 않음 [확인] |
| 동시 판 수·DAgger 스모크([dagger_concurrency](../bench/2026_12_12_16_35_dagger_concurrency.md)) | 그대로 | 켜지 않음 [확인] |
| 영역 ① 산출물·관문 측정(master `gate run`) | 그대로 | master `gate run`은 할당기를 건드리지 않고 스크립트에도 없음 [확인] |
| Checkpoint 4 val500·단서 진단 | 그대로 | CUDA에서 잼 [확인] |
| 옛 `m2b` 줄기 ROCm 추론 판(DAgger·측정 게임 일부) | 기록만 | 행동이 흔들렸을 수 있음 [추정], 줄기 종료·[045] Superseded |

## 5. 재현 시도 (2026-12-13, 결과 없음)
- 계획: 한 호스트, 창 하나 48 step × 레인 2, 켬/끔 × 2회 + 엔티티 attention `fused`/`torch`, 모듈별 출력 CPU 대조로 갈라지는 연산 찾기
- 첫 시도(19:51~20:17): 스크립트 버그(조각 크기)로 모두 결과 출력 전 종료. 켬 실행 4개 중 하나(켬·`torch` 2회째)는 3분 걸리던 일이 10분 timeout [확인]
- 두 번째 시도(20:18~): 끔·`fused` 1회째는 CPU와 같음(96행·조각 1·16·24행 최대 차이 3.4e-7, 같은 프로세스 두 번 실행 차이 1.6e-7) [확인]. 다음 켬·`fused` 1회째 실행 중 호스트가 SSH 무응답(ping은 됨), 사용자 재부팅(21:2x) [확인]. 원인은 이 재현으로 보임 [추정: 메모리 넘침 또는 GPU 행]
- 켠 실행에서만 멈춤·지연이 나옴(켬 5개 중 2개, 끔 5개 중 0개) → 켜면 멈춤 위험도 있음 [추정, 표본 적음]
- 코디네이터 결정: 재현 중단, 다른 호스트로 옮기지 않음. 갈라지는 연산 미확인. 임시 출력은 지움(원격 `local/work/area2_rocmalloc`)

## 6. 막기
- `device.configure`(CPU 백엔드 제외): ROCm PyTorch에서 `PYTORCH_ALLOC_CONF`·`PYTORCH_CUDA_ALLOC_CONF`·`PYTORCH_HIP_ALLOC_CONF` 중 하나라도 `expandable_segments:True`면 시작 오류. 학습 진입점이 ROCm에서 `--backend cuda`로 돌 때도 같음
- 덮지 못하는 곳: `configure`를 부르지 않는 GPU 진입점(master `gate run`, 관문 속도 브랜치가 `configure` 추가), 런타임 API(`torch._C._accelerator_setAllocatorSettings`)
- 시험: `tests/python/test_device_alloc.py`(060-AC9), 막기를 빼면 실패 [확인]
