# 단계 ① 짧은 비교 실행 표

- 상태: 준비(실행 전). 칸 목록·조건은 확정 결정 그대로([032-R2](../../spec/2026_10_15_22_24_032-model-architecture.md), [035 §4·§6.5](../../spec/2026_12_11_16_23_035-world-model.md), [036 §2·§4](../../spec/2026_12_11_16_23_036-belief.md), [041](../../spec/2026_10_15_22_24_041-imitation-learning.md), 사용자 확인 2026-12-13). 지표 식은 [관문 지표 정의서](2026_12_05_01_44_gate_metrics.md) ①-7·①-8·①-10.
- 기계용 표: `config/compare/cells.toml`, 칸 설정: `config/compare/<칸>.toml`. 도구: `python -m uranium compare`(`python/uranium/diag/compare.py`).
- 이 PC 학습은 구간 전체 CUDA 그래프 작업 반영 뒤 시작.

## 1. 칸 공통

| 항목 | 값 | 근거 |
|---|---|---|
| 길이 | 1,000만 step = 2,442 update(레인 4 × T 1,024 = 4,096 step/update, 올림) | K203 |
| 학습률 | 3e-4(Checkpoint 4 승계), warmup 122 update(2,442의 5%), 감쇠 없음 | K261, K323 |
| 구성 | 레인 4·T 1,024·재계산 구간 16(본 학습과 같음). 큰 인코더 칸이 메모리에 안 들어가면 구간 8부터 줄이고 칸 시간 따로 보고 | K217, K324 |
| 가중 | belief/세계 모델 1, 복원 0.5(가중 칸만 다름) | K203, 035 §4 |
| 데이터 | 학습 몫 고정 부분집합 `datasets/replays/build/hashes/compare_subset.txt`(출처별 step 비례, 모든 칸 같음) | K175, K203 |
| 검증 | 검증 몫(시험 몫 안 씀), 관점 단위 | K234, K261, 정의서 1절 |
| seed | 기준 1·2, 대안 1, 채택 후보 재실행 2 | K203, K262 |
| 체크포인트 | 407 update마다(시간 체크포인트 끔). 1,221 update(500만 step) = 중간 판정 지점. 공용 드라이브 최근 5개 유지 규칙에서 끝까지 1,221이 남음 | K497, 061 |
| 항별 기울기 기록 | 500 update마다(모든 칸 같음, ms/step 집계에서 그 update 제외) | K254, D14 |

## 2. 칸 목록·순서·조건

| 순서 | 칸 | 바꾸는 것 | 언제 | 같음 판정(잡음 폭 안) |
|---|---|---|---|---|
| 1 | base_s1 | 기준(4층×384, belief M 묶음 46토큰, 1조각 교차) seed 1 | 늘 | — |
| 2 | base_s2 | 기준 seed 2 | 늘 | — |
| 3 | enc4x512 | 유닛 인코더 4층×512(16 head·head 폭 32·ffn 2048) | 늘. **재개 시험 칸**(5절) | 기준 유지 |
| 4 | belief_s | belief S(d 512, 2블록) | 늘 | 싼 쪽(S) 채택 |
| 5 | belief_l | belief L(d 1024, 4블록) | 늘 | 기준 유지 |
| 6 | belief_prepend | belief 조건 앞에 붙이기 | 늘 | 작은 쪽(앞에 붙이기) 채택 |
| 7 | belief_cross5 | belief 조건 `[g, r]` 5조각 교차(g 1024×4 + r) | 늘 | 1조각 유지 |
| 8 | enc6x512 | 유닛 인코더 6층×512 | enc4x512가 seed 1에서 채택 후보일 때만 | 기준 유지 |
| 9 | w_belief05 | belief/세계 모델 가중 0.5 | 늘 | 기준 유지 |
| 10 | w_belief2 | belief/세계 모델 가중 2 | 늘 | 기준 유지 |
| 11 | mix50 | 표본 섞기 50% | 늘(**구현 뒤**, 6절 1번), 실행 전 속도 측정 | 기준 유지 |
| 12 | mix25 | 표본 섞기 25% | mix50의 표본 조건 손실이 잡음 폭 밖일 때만 | 기준 유지 |
| 13 | w_recon01 | 복원 가중 0.1 | 첫 비교 학습 뒤 기울기 크기 조정 재판단(K480)에서 방식을 바꿀 때만 | 기준 유지 |
| 14 | w_recon1 | 복원 가중 1 | 13과 같음 | 기준 유지 |
| — | base_new_s1·s2 | 새 조정 방식의 기준 seed 1·2 | 13과 같음(K498). 설정은 그 방식이 정해진 뒤 | — |
| — | `<칸>_s2` | 채택 후보 칸 seed 2(`compare derive`) | 그 칸이 seed 1에서 채택 후보일 때 | — |
| — | 조합 | 구조 승자 + 가중 승자(`compare combine`) | 둘 다 있을 때 | — |

- 칸 수: 기준 2 + 구조 5~6 + 가중 3~6 + 재실행·조합 1~5(+ 기준 재실행 0~2) = 11~21칸, 칸당 약 18.6시간(최적화 전 어림, 계획 ②.5).
- 다음에 돌릴 칸은 `compare table`의 "다음 칸"이 조건으로 계산.

## 3. 칸 하나 실행 절차

`<R>` = 결과 폴더(칸마다 `<R>/<칸>/`), `<S>` = 공용 드라이브.

| 단계 | 장비 | 명령 |
|---|---|---|
| 0. 부분집합(한 번만) | CPU 장비 | `python -m uranium compare subset --steps 10002432 --seed <seed> --out datasets/replays/build/hashes/compare_subset.txt` |
| 0. 설정 검사 | 아무 곳 | `python -m uranium compare check`(실패하면 칸 시작 안 함) |
| 1. 학습 | Windows CUDA 학습 호스트 | `python -m uranium train --run cmp-<칸> --config config/compare/<칸>.toml --log <R>/<칸>/train.jsonl` |
| 2. 중간 검증 | Linux ROCm 호스트(학습과 병행) | ckpt-1221이 push되면 로컬로 복사 뒤 `python -m uranium.diag.gate run --ckpt <복사본> --data val --device cuda --out <R>/<칸>/gate_mid` |
| 3. 중간 멈춤 판정 | 아무 곳 | `python -m uranium compare mid --base <R>/base_s1/gate_mid <R>/base_s2/gate_mid --cell <R>/<칸>/gate_mid` → `"stop": true`이면 그 칸 run 폴더에 `STOP` 파일(041-R40) |
| 4. 끝 검증 | Linux ROCm 호스트 | `... gate run --ckpt <S>/checkpoints/cmp-<칸>/ckpt-2442 --data val --latent --device cuda --out <R>/<칸>/gate_end` |
| 4'. 표본 조건 | Linux ROCm 호스트 | 기준 두 칸·표본 섞기 칸만: 같은 명령 + `--cond sample`, `--out <R>/<칸>/gate_end_sample` |
| 5. 판정 표 | 아무 곳 | `python -m uranium compare table --root <R> --k480 same\|changed\|unknown [--extra <bc250 표본 지연 JSON>] --out-md <R>/table.md --out-json <R>/table.json` |

- 학습 중 검증: 학습 루프에는 검증 평가가 없다(확인). 중간·끝 검증은 체크포인트 위 gate pass로만, 학습 호스트와 다른 장비에서.
- 기준 두 칸의 gate_mid가 있어야 다른 칸의 중간 판정 가능 → 기준 두 칸을 먼저.
- gate pass·학습 모두 중단 뒤 재개(gate는 `--out` 폴더 그대로 다시 실행).

## 4. 판정 규칙 (`compare table`)

| 항목 | 규칙 | 근거 |
|---|---|---|
| 주 지표 | 명시 정답 손실(①-7, 거리 1·8·32 평균)·belief NLL(①-8) | K203, K258 |
| x(잠재) 예측 손실 | 같은 인코더 칸만 보고(인코더 칸은 표에서 뺌). 채택 판정에 넣을지는 6절 4번 | K258 |
| 보조 지표 | 게임 값(적 실제 + 자기 상태 CE)·사건 BCE·승패·복원(①-10), ms/step(update 중앙값 ÷ 4,096, warmup·기울기 기록 update 제외), 최대 할당 GiB | K203 |
| 잡음 폭 | 기준 seed 1·2 값의 차. 기준 값 = 두 seed 평균. 나쁨 = 차 > 잡음 폭, 나음 = 차 < −잡음 폭 | K203 |
| 채택 | 주 지표 둘 다 나쁘지 않고 하나가 나음. "같음 판정 채택" 칸(belief S·앞에 붙이기)은 둘 다 잡음 폭 안이어도 채택 | K203, K205, K206 |
| seed 재실행 | seed 1 채택 후보만 seed 2로 다시, 둘 다 통과해야 채택 | K262 |
| 부트스트랩 | 칸 − 기준 평균의 관점 단위 짝 부트스트랩 95%(500회) 구간도 표에(판정은 위 잡음 폭) | K262 |
| 표본 섞기 | 표본 조건 명시 정답 손실이 잡음 폭보다 나음(기준 두 seed 표본 조건 값의 차) + 정답 조건 주 지표 둘 다 나쁘지 않음 | K260, K496 |
| 중간 멈춤 | 1,221 update에서 주 지표 둘 다 기준 두 seed 같은 지점 대비 나쁨 → 멈춤, 기각 | K497 |
| 인코더 칸 | 레인·T·재계산 구간이 기준과 다르면 펼침 변화 표, 최대 할당 비교 | K204, K324 |
| belief 크기 | bc250 표본 지연(②.4.2 측정)을 `--extra`로 열에 붙임. 2 step 지연 조건 판정은 결과 보고서 몫 | K226 |
| 조합 | 채택된 구조 칸 + 가중 칸 → 조합 한 칸, 같은 규칙 | K263 |

## 5. 재개 시험 (남은 첫 대안 칸 = enc4x512, D33·K498)

| 단계 | 내용 |
|---|---|
| 1 | enc4x512 본 run(`cmp-enc4x512`)을 ckpt-407 push 뒤 약 450 update에서 프로세스 강제 종료(자기 pid만) |
| 2 | 같은 명령으로 다시 시작 → ckpt-407에서 이어 끝까지. 로그는 같은 파일에 이어 쓰고, 같은 update는 뒤 줄이 이김 |
| 3 | 기준 run `cmp-enc4x512-ref`: 같은 설정·seed, 끊지 않고 `--total 814`(약 6시간 추가) |
| 4 | `python -m uranium compare resume --cut <R>/enc4x512/train.jsonl --ref <ref 로그> --noise <R>/base_s1/train.jsonl <R>/base_s2/train.jsonl --upto 814 --ckpt <cut ckpt-814> <ref ckpt-814> --floor <cut ckpt-407> <ref ckpt-407>` |
| 판정 | 손실 곡선 1~814 update 평균 차 ≤ 기준 두 seed 평균 차(032-R19 ⑤ 기준), 가중치 상대 차는 보고(끊기 전 407 지점 차 = GPU 비결정성 바닥과 비교) |

- 코드 수준 재개 시험(CPU 비트 동일)은 학습 코드 시험이 이미 맡음([041-R40](../../spec/2026_10_15_22_24_041-imitation-learning.md)).

## 6. 없는 설정·미결

| 번호 | 항목 | 상태 |
|---|---|---|
| 1 | 표본 섞기(R5) 학습 구현: `stage1._segment`가 belief 조건 비율 0 고정. 설정 키 `[train] belief_mix`는 있으나 0이 아니면 학습 시작 거부. 구현 위치가 학습 루프 구간 안이라 CUDA 그래프 작업 반영 뒤. 칸 실행 전 속도 측정 필요 | 미구현 |
| 2 | 검증 데이터 크기: 정의서·K261은 "검증 몫"(전체 약 5%). gate pass 한 번 시간 미측정, 칸당 2~3번(중간·끝·표본 조건) | 측정 필요(TBD), 너무 길면 사용자 판단 |
| 3 | 부분집합 크기·seed: 기본안(미확정) = 칸 한 번 분량(10,002,432 step, 반복 없음), seed는 사용자 지정 | 사용자 확인 |
| 4 | x 예측 손실을 같은 인코더 칸 채택 판정에 넣을지: 기본안(미확정) = 보고만(`--x-in-rule`로 켤 수 있음) | 사용자 확인 |
| 5 | seed 재실행 판정: 기본안(미확정) = seed 1·2 각각 채택 규칙 통과 | 사용자 확인 |
| 6 | 25% 생략 판정 지표: 기본안(미확정) = 표본 조건 명시 정답 손실이 잡음 폭 안이면 생략 | 사용자 확인 |
| 7 | 6층×512 시작 조건: 기본안(미확정) = 4층×512의 seed 1 채택 후보(재실행 전) | 사용자 확인 |
| 8 | 구조 승자가 여럿(예: 인코더 + belief 크기)일 때 조합 칸 구성 | 사용자 확인 |
| 9 | 재개 시험 기준 run 추가 시간(약 6시간)·가중치 판정 문턱 | 사용자 확인 |
| 10 | K498 새 방식 기준 칸 설정: 재판단 결과 뒤 작성 | 대기 |
