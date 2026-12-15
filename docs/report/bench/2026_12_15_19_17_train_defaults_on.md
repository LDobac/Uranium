# 학습 기본값 켜기 근거: 비동기 checkpoint push·단계 ② CUDA 그래프 (2026-12-15)

- 결정(사용자 2026-12-15): ① `URANIUM_TRAIN_ASYNC_PUSH` 기본 켬 ② 단계 ② 학습(`train2`) CUDA 그래프 기본 켬 ③ `URANIUM_TRAIN_PREFETCH`·`URANIUM_TRAIN_EMA_GROUP` 기본 끔 유지. 모두 끄는 설정 유지([032-R19](../../spec/2026_10_15_22_24_032-model-architecture.md)).
- 장비: 학습 PC RTX 4070 Ti SUPER 16 GB(화면 출력 겸용). 메모리 기준 K514(카드 전체 15.1 GiB 이하, [train_cuda_graph](2026_12_13_19_05_train_cuda_graph.md) 4절).
- 원자료(학습 PC): `local/work/area2/opt2/runs/`(push·prefetch·EMA), `local/work/area2/s2graph/`(`speed_off.jsonl`·`speed_on.jsonl`·`speed_*_smi.csv`·`gpu_check.log`). 체크포인트는 보관 안 함.

## 1. 비동기 checkpoint push ([061-R4](../../spec/2026_10_15_22_24_061-shared-storage.md) ④)
- 조건: 1단계 `train`, T 1,024·레인 4, 20 update, 5 update마다 체크포인트(4번), 실제 공용 드라이브, 나머지 CUDA 기본값.

| 항목 | 끔 | 켬 |
|---|---|---|
| 벽시계 | 785 s | 527 s |
| update 밖 시간(벽시계 − Σupdate_s) | 391.2 s | 129.7 s |
| update 중앙 | 16.23 s | 16.24 s |

- 절약 258 s / 4번 = checkpoint당 64.5 s. update 시간 변화 없음.
- 기본값 기록: CUDA 학습 진입점(`train`·`train2`·imagine 비교)에서만 환경변수로 넣어 체크포인트 메타 `kernels`·`devices.jsonl`에 `URANIUM_TRAIN_ASYNC_PUSH=on`. CPU 실행은 기록 없이 켬.

## 2. 단계 ② CUDA 그래프
- 조건: `train2 --init`(1단계 체크포인트), T 1,024·레인 4·구간 16, 30 update, `URANIUM_TRAIN_PAD_ENTITIES=64`, 그래프 `off` 대 `on`(master 3cf1d53a).

| 항목 | 끔 | 켬 |
|---|---|---|
| update 중앙(update 4~30) | 33.37 s | 17.57 s |
| 첫 update | 96.7 s | 79.2 s(녹화 포함 update 2 39.4 s) |
| 손실 최대 상대 차(30 update) | — | 7.2e-4(무작위 실현값 차, 같은 수식) |
| 프로세스 최대 예약 | 11.56 GiB | 녹화 update마다 최대 14.01 GiB(update 2), update 13 13.22·update 30 13.30 |
| 카드 최대(nvidia-smi) | 12,646 MiB | 14,854 MiB(14.51 GiB) |

- 카드 최대 K514 안(측정한 모양에서만). update 약 47% 줄어듦.
- 단계 ② 최악 모양(엔티티 8모양 × 최대 BC 채움) GPU 메모리 미측정, TBD(단계 ② 준비 학습 전 측정). 측정 스크립트 학습 PC `local/work/area2/defaults/`.
- 그래프 `on`은 사용자 결정. 같이 켜는 패딩 `64`는 코디네이터 기본안(미확정, 측정 조건과 같게, 그래프 모양 수 제한).

## 3. prefetch·EMA 묶음 갱신
- 조건: 1단계 `train`, 12 update(o2_pf·o2_e16·o2_e32)·30 update(o2_cand = prefetch + EMA 16), 기본값 대비 같은 번호 update 짝 비교.

| run | 끔 중앙 | 켬 중앙 | 절약 |
|---|---|---|---|
| prefetch | 16.23 s | 16.20 s | 0.2% |
| EMA 16 | 16.23 s | 16.10 s | 0.8% |
| EMA 32 | 16.23 s | 15.94 s | 1.8% |
| prefetch + EMA 16 | 15.51 s | 15.75 s | −1.6% |

- 프로세스 최대 예약 모두 12.76 GiB, 손실 동등(o2_cand 대 기본 30 update `within`).
- 잡음 폭: 같은 설정 반복 run 차 o2_base 15.51 s 대 o2_noise(seed 2) 15.84 s(약 2.1%), 각 스위치 효과가 그 안.
- 효과 잡음 수준 → 기본 끔 유지. 데이터 읽기가 병목일 때(창 준비 시간이 커질 때) 재측정.
