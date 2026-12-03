# 세계 모델 기반 봇 구조 조사 (2026-12-03)

- 작성: 2026-12-03 15:41. 개정: 같은 날 리뷰 반영(사실 정정·코어 구성 선택지 추가).
- 사용자 요청(원문): "우리 봇을 완전히 리팩토링 하려고 한다 model-based로. model-based로 스타크래프트 월드를 구현하고, 그것을 기반으로 스타 밀리를 하는 봇을 구현하는 형태로 한다고 하면 대충 전체 구조가 어떻게 되어야 하는지 조사하고 보고해"
- 같은 날 사용자 말(원문, 전제):
  - "어쨋든간에 모델 구조를 한 번 뒤엎을거야"
  - "만약 model based로 간다면 jepa 레이어를 조금 두고 가는게 아니라, 아예 model이 코어가 될 수 있는거라고"
- 범위: 구조 조사만. 코드·spec 변경 없음.
- 입력:
  - 정리 노트(git 밖): `local/work/wm_arch/literature.md`(외부 문헌), `local/work/wm_arch/internal.md`(내부 자산·제약)
  - [모델 기반 학습 조사][mb_survey], [이해도 측정][probe], [이해도 측정 해석][probe_i](9절 정정 포함)
- 사실 표시:
  - [확인: 출처 위치] 원문을 읽음. [확인: 초록 …] 초록만 읽음. [확인(작업자): …] 조사 작업자가 읽음.
  - [기존 조사: …] [모델 기반 학습 조사][mb_survey]에 있는 값. [2차] 검색 요약·블로그.
  - [추정] 어림·계산. [미확인].
  - [운영 기록] 저장소 밖 사용자 운영 메모. 출처 약칭은 8절.
- 판단 표시: **기본안(미확정)** = 사용자가 정하기 전의 기본 선택지. **제안(근거)** = 적힌 근거에서 나온 작성자 제안(코디네이터 의견이 아님). 둘 다 결정이 아니다.
- 약어:
  - BC = 리플레이·교사 판 행동 모방학습([041][s041]), RL = 강화학습([042][s042])
  - privileged = 학습 판에서만 오는 적 실제 상태 요약 383차원([030][s030] 030-R9)
  - CP4 = 배포 Checkpoint 4([리포트][cp34])
  - T0 = 자체 규칙 봇, t1·t2 = 교사 라운드 1·2 모델([모델 2 계획][model2])
  - GTrXL = Gated Transformer-XL(CP4의 기억 코어)
  - h = 코어 출력, x_in = 코어 입력, L4 = 코어 마지막 층, e_pool = 엔티티 인코더 묶음 출력
  - D1 = CP4 대 공개 봇 300판, D2 = CP4 대 ZZZKBot 150판([이해도 측정][probe] 4.3절)
  - S0·S0b = 계획형 JEPA 예측기 첫 측정(행동 조건 없음·있음), B1~B3 = 분기 판 측정(B1 러시 대응 강제·금지, B2 정책 1~3위 한 결정 강제, B3 운영 계획 6개)([계획형 JEPA 설계][jepa_planning] 11절)
  - MCTS = 몬테카를로 트리 탐색, MBPO = Model-Based Policy Optimization
  - DAgger = 모델이 둔 판에 교사 행동을 붙여 다시 모방하는 방식(Dataset Aggregation), EZ V2 = EfficientZero V2, FLOPs = 부동소수점 연산 수
  - Dyna = 실제 경험으로 세계 모델을 고치며 상상 경험으로 정책을 학습하는 방식
  - CoG = IEEE Conference on Games 스타1 봇 대회

## 0. 요약

학습 때(기본안(미확정) 코어 구성 (가2) 기준. [신] = 새로 만듦, [재] = 재사용. 가중치 시작점은 7절 4번)

```
 리플레이·교사 판·OpenBW 실제 판 ── 자기 시야 관측(030)[재]
        │
        ▼
 ① 관측 인코더[재: 구조] ────────────▶ ② 기억 코어[재: 구조] ─────────▶ 잠재 z_t
        ▲                                   ▲                              │
        └─ 단계 1: L_wm + L_belief / 단계 2: + L_BC 역전파 ─┘                  │
                                                                           ├─▶ ④ 세계 모델[신, 053 예측기 확장]
 privileged·상대 관점 재생 ─ 정답 ─▶ L_wm, L_belief                           │     (z_t, 행동) → z_t+k, 사건, 결과
                                                                           ├─▶ ③ belief 머리[신] → 숨은 적 상태 분포
                                                                           └─▶ ⑤ 정책 머리[재: 구조, 6단 자기회귀]·가치[신: V(z, s)]
                                                                                 단계 2: L_BC(교사·사람 행동)가 코어까지 미세조정, L_wm 유지
                                                                                 단계 3: L_RL(④ 상상 + 실제 판 앵커)은 ⑤만 학습, 강화학습 손실을 ①②④로 보내지 않음
                                                                                 ④는 실제 판으로 따로 갱신(Dyna), ①②도 함께 갱신할지는 7절 14번
 OpenBW 실제 판 → ④ 재학습 데이터(Dyna) + 정책 선택·앵커. 실제 판은 정책 기울기를 주지 않음
```

실전 때(SC:R realtime, OpenBW 평가도 같은 경로)

```
 SC:R 플러그인[재] ─ 자기 시야 관측 ─▶ ① ─▶ ② ─▶ z_t ─▶ ⑤ 정책 ─▶ 실행기[재] ─▶ 명령
                                               └▶ (선택, 지연 실측 뒤) ⑥ 계획기[신]: π 표본 K개 × ④ 짧은 상상 → V
 쓰지 않음: privileged. ③ belief 출력의 실전 사용은 7절 결정
```

- 코어 구성이 바뀌면 그림도 달라진다(2.0절).
  - (가1)이면 단계 2의 L_BC도 ①②로 보내지 않는다(정책·가치는 처음부터 기울기를 끊은 z 위).
  - (나) 공동 손실이면 L_BC·L_RL도 ①②로 역전파하고, 단계 1·2가 합쳐진다.
  - (다) 분리면 ②는 정책 몸통(CP4 코어)이고, ③④는 따로 둔 몸통이나 기울기를 끊은 h 위에 놓인다.

1. 확인 범위에서 학습된 세계 모델로 실시간 RTS 전체 게임을 이긴 선례는 없다.
   - 가장 가까운 사례는 MOBA Dyna다. 게임 보상만 쓴 상상 학습 0%, 긴 판·승 보상·PPO 묶음·보상 조정을 누적한 상상 학습 33.7%, Dyna 루프 뒤 70.2%였다. Dyna 루프는 실제 판으로 세계 모델을 갱신하고 체크포인트를 고르는 과정이다 [확인: MOBA Dyna 표 5·5.4절].
   - 원문은 "the real game never provides a gradient"라고 적었다 [확인: MOBA Dyna 초록].
   - 모델 기반이 같은 예산의 모델 프리보다 낫다는 RTS 근거는 확인 범위에 없다. MOBA Dyna 원문에도 그런 대조가 없다 [확인: MOBA Dyna 1·2·5.3절].
2. 제안(근거: 1번): 구조는 두 축이다. 하나는 학습된 세계 모델(코어 잠재·상상·계획), 다른 하나는 OpenBW 실제 판(정답·세계 모델 갱신·정책 선택·평가)이다.
   - OpenBW를 탐색 분기에 쓰려면 브리지 작업이 필요하다. 스냅샷 함수가 브리지 C ABI에 없다 [확인: uranium_bridge.h:138-145].
   - 공개 봇은 재현 보장이 없다 [확인: jepa_planning:487].
3. 기본안(미확정): 코어 구성 (가2). 세계 모델·belief 손실로 인코더·코어를 먼저 학습하고, BC는 세계 모델 손실을 유지한 채 코어까지 미세조정하며, 상상 RL 손실은 코어로 보내지 않는다(Dreamer 4식).
   - 근거: BC로 학습한 CP4 코어 출력에서는 관측 정보가 화면 입력보다 덜 꺼내진다(D1 배럭 수 R² 0.681 대 0.950) [확인: probe_i:42].
   - 세계 모델 손실이 이를 바꾼다는 것은 [추정]이다.
   - (가2)를 고른 이유: 요청 전제("model이 코어")에 가장 직접 맞고, 확인된 선례(Dreamer 4)가 하나 있는 안이다 [확인: Dreamer 4 3.3절]. (가1)은 BC 선례가 확인 범위에 없다. (나)와의 차이는 근거로 가려지지 않는다 [추정].
4. 제안(근거: 1.3절): 숨은 정보는 belief 머리를 privileged·상대 관점 재생으로 학습하고, 실전 입력은 자기 시야만 쓴다. privileged로 학습한 추정값을 실전에 쓸지는 정해지지 않았다 [확인: jepa_planning:72].
5. 단계 1(세계 모델 사전학습)을 넘어가는 관문에 "세계 모델이 행동 효과를 구분하는가"를 둔다.
   - 이전 측정에서는 정책이 고를 만한 행동·계획 사이 효과가 측정 한계 아래였다. T0 상대, 이기는 상황만 쟀다 [확인: jepa_planning:847-849].
   - 지는 상황(공개 봇·러시)에서 잴지는 7절 1번이다.

## 1. 전체 구조

### 1.1 구성 요소

[신] = 새로 만듦, [재] = 재사용. ②·⑤의 학습 방식은 2.0절 코어 구성 선택에 따라 다르다(맨 오른쪽 열).

| 구성 요소 | 역할 | 입력 → 출력 | 시간 단위 | 재사용 자산 | 근거 | 2.0 선택에 따른 차이 |
|---|---|---|---|---|---|---|
| ① 관측 인코더 [재: 구조] | 자기 시야 관측 → 토큰·요약 | `ObsTensors`(엔티티 ≤ 512 × 범주 4 + 연속 76, 공간 128² × 26채널, 스칼라) → 엔티티 임베딩, 공간, 스칼라, e_pool | 결정마다 | 030 feature 추출, 엔티티 트랜스포머·패치 인코더·스칼라 인코더(`UraniumNet.encode` 단독 호출) | [확인: schema.rs:4-14], [확인: net.py:175], [확인(작업자): encoders.py:31-91,238-261] | 모든 안에서 같음 |
| ② 기억 코어 [재: 구조] | 관측 이력 → 잠재 z_t | 인코더 출력 → h | 결정마다, 바깥 LSTM 32결정마다 | `GtrxlCore`(CP4 1024·4층·기억 64), 바깥 LSTM, `SetState`(CPU 비트 일치) | [확인(작업자): core.py:11,74-87], [확인: config/bc_m2b_teacher_t2.toml:54 `outer = 32`], [확인(작업자): 051 spec:40-44] | (가1) 세계 모델·belief 손실만. (가2) 단계 1 세계 모델·belief, 단계 2 BC 미세조정(세계 모델 손실 유지), 단계 3 강화학습 손실은 받지 않음(Dyna 갱신 여부는 7절 14번). (나) 모든 손실이 처음부터 함께. (다) BC·RL |
| ③ belief [신] | 안개 속 적 상태 추정 | z_t → privileged 383 분포, 적 도착·착공 사건 | 결정마다 | `aux_priv`(h → 383, MSE 점 추정), 상대 관점 재생 도구 `ev`(판당 약 2초, 오류 0) | [확인(작업자): auxiliary.py:12-30], [확인: STATUS.md:38-39] | (다)면 따로 둔 몸통 위 |
| ④ 세계 모델 [신] | 행동 조건 다음 상태 예측 | (z_t, 행동 또는 거시 선택) → z_t+k, 자기 상태 변화, privileged 변화, 사건, 결과 | k 결정(기존 8·32) 또는 거시 단위 | 053 예측기 `Predictor`(출력 y·p·o·q, 행동 임베딩 변형, `q_all`) | [확인: pred.py:525], [확인(작업자): pred.py:20-36,535-615] | (가1)(가2) 코어를 학습시키는 주 손실. (나) 손실 중 하나. (다) 고정 h 위 별도 모델(기존 053과 같은 형태) |
| ⑤ 정책·가치 [정책 재: 구조, 가치 신] | 행동 사전분포·상태 가치 | z_t → 6단 자기회귀 행동, V, 실전 승패 추정 | 결정마다 | 행동 머리 6개(`action_logp` 단독 호출), value(privileged는 학습 때만), `win_open` | [확인(작업자): heads.py:14-227], [확인(작업자): value.py:10-46] | (가1) 기울기를 끊은 z 위. (가2) BC는 코어까지, 상상 RL은 머리만. (나)(다) 코어까지 학습. 코어를 새로 학습하면 CP4 머리 가중치는 맞지 않음 |
| ⑥ 계획기 [신] | 후보를 모델로 굴려 고름 | z_t, π 표본 K개 → 고른 행동 | 기본안(미확정): 거시 결정만 | 없음. 분기 판 강제 재생(`ForcedPrefix`)은 OpenBW 측정용 | [확인(작업자): branch.rs:283-325] | 모든 안에서 같음 |
| ⑦ 실행기·브리지 [재] | 명령 실행, 관측 직렬화 | 행동 → 게임 명령 | 프레임 | 031 실행기, OpenBW shim, SC:R 플러그인, `uranium-proto`, `uranium-hostd` | [확인: AGENTS.md 아키텍처 원칙], [확인: jepa_planning:92-93] | 모든 안에서 같음 |

### 1.2 관측 인코더 (재사용 범위)
- 재사용: 030 feature(자기 시야, 적 건물은 마지막 목격 + 경과 프레임) [확인: 030 spec:22]. 결정론 [확인: AGENTS.md 031-R7·030-R1].
- 블록 단위 호출이 가능하다(인코더만, 몸통만) [확인: net.py:175,241,262,272,282].
- 오늘 측정(D2, 내 벙커 수 R²): e_pool 0.751 → x_in 0.732 → L4 0.354 → h 0.610 [확인: probe_i:53]. 인코더 출력 쪽이 코어 출력보다 높다.
- 같은 구조 전체(인코더·코어)를 무작위 초기화한 망의 h가 CP4 h보다 더 꺼내지는 질문이 많다. 예: D1 적 가스 착공 시각 0.794 대 0.486 [확인: probe_i:68-72]. 단서: 해석 리포트는 이를 "무작위 망도 관측을 큰 차원으로 흩어 두어 직선으로 꽤 꺼내진다"는 가설로 설명한다 [확인: probe_i:79]. CP4 인코더 가중치가 낫다는 근거는 아니다.
- 직선 probe는 꺼내지는지만 보고, 결정에 쓰이는지는 보지 않는다 [확인: probe_i:22-23].
- 걸림:
  - CP4 구조는 다른 체크포인트와 가중치 호환이 안 된다 [확인: checkpoint3_4:29].
  - 덤프 `model_rows`는 패치 경로에서 실패할 수 있다 [미확인: 코드만 읽음, dump.py:142-145].

### 1.3 숨은 정보 추정(belief)
- 학습 정답:
  - privileged 383: 적 자원·업그레이드·테크·유닛 완성 수·생산 중 수 [확인: jepa_planning:70].
  - 상대 관점 재생 사건: `first`, `first_done`, `first_loaded`, `near` [확인: probe_i:255-256].
  - 적 유닛 위치는 privileged 항목에 없다. 위치를 정답으로 쓰려면 상대 관점 재생이 필요하다 [확인: jepa_planning:70의 항목 목록].
- 실전 입력: 자기 시야만(010-R5·011-R5·012-R3·030-R2). SC:R 세션은 privileged를 받지 않는다 [확인: 012 spec:64].
- 허용 범위:
  - privileged는 value 입력과 보조 목표 정답으로만 쓴다(2026-11-09 개정) [확인: 030 spec:29], [확인: 001 spec:29].
  - 그 정답으로 학습한 추정값을 실전 채점·입력에 쓸지는 미정이다 [확인: jepa_planning:72].
- 문헌:

| 사례 | 결과 | 출처 |
|---|---|---|
| Defogger(SC1, 1,820판/설정) | 기준(보통 시야) 61. 빌드: Defog +5초 66, 완전 시야 66. 전술: Defog +5초 61, +30초 50, 완전 시야 57. 빌드+전술: Defog +5초 61, 완전 시야 72 | [확인: Defogger 표 2, 이번에 대조] |
| CherryPi 적 유닛 보조 예측 | 유무 차이 표준편차 안 | [확인: CherryPi 표 1] |
| 우리 `aux_priv`(λ 0.2·0.4) | seed 잡음 폭 안 | [확인: model2:21,118] |
| PIGDreamer(관측·상태 세계 모델 정렬, 배포는 관측 쪽만) | 평균 보상 10.68, Informed-Dreamer 3.27, Scaffolder 3.38. 학습 시간 +28% | [확인: PIGDreamer 표 6] |
| 상태만 보는 critic | V(s)는 V(h)의 편향 추정. 기록·상태 critic V(h,s)는 불편 | [확인: Baisero·Amato 정리 4.2·5.1] |
| Ataraxos(Stratego) | belief 망이 숨은 말을 표본 → 표본 상태에서 깊이 제한 rollout | [확인: Ataraxos Methods] |

- 오늘 측정: D1 풀 목격 뒤·저글링 목격 전 행의 60초 안 도착 AUC는 0.573 [0.344, 0.750]이다. 전체 행은 0.904다 [확인: probe_i:164-165].

### 1.4 세계 모델(동역학)

| 항목 | 내용 | 근거 |
|---|---|---|
| 예측 대상 | 다음 잠재 z, 자기 상태 변화(완전 관측), privileged 변화(적), 사건(교전·적 도착·건물 완성·탑승), 결과(승패 확률), 종료 | 기존 예측기 출력 y·p·o·q [확인(작업자): pred.py:20-36] |
| step 단위 후보 | 프레임(24/초), 결정(CP4 분당 중앙값 약 76), 사건, 거시 단위(k 결정) | [확인: iron:910,1242-1246], [확인(작업자): pred.py:20-36 k 단위 = 결정 수] |
| 엔티티 구조화 | 관측이 이미 엔티티 토큰(≤ 512). MOBA Dyna는 유닛마다 토큰 1개로 위치·체력·상태 회귀 + 사건 머리 | [확인: schema.rs:4-14], [확인: MOBA Dyna 표 1] |
| 행동 조건 | 6단 자기회귀 행동(종류 101 → 지연 16 → queued → 선택 ≤ 12 → 대상 유닛/위치 128²). 예측기 변형 A(행동 임베딩 32)·Ad(+지연)·H(구간 행동 히스토그램) | [확인: jepa_planning:76-81], [확인(작업자): pred.py:535-615] |
| 이전 행동 조건 결과 | S0: 행동 조건 이득 0. S0b: 행동을 주면 내 상태 오차 −21%. B1 채점 부호 일치 ≈ 0.5 | [확인: jepa_planning:825-827] |
| 오늘 측정(미래, D1) | 1분 뒤 적 병력 변화 R²: h 0.160, 지금 정답(직선) 0.244, MLP 0.281, 지속 기준선 −0.211 | [확인: probe_i:102] |

### 1.5 정책·가치
- 정책: 6단 자기회귀 머리와 `type_mask`를 그대로 쓴다 [확인: jepa_planning:76-77]. 행동 공간은 2026-11-09 측정 뒤 유지하기로 했다 [확인: model2:39,49]. APM 제한은 없다 [확인: 000 spec:34].
- 가치:
  - 실전 `win_open` MSE는 0.86~0.87로, 상수 1.0보다 조금 낫다 [확인: jepa_planning:100-101].
  - 사람 데이터 단계에서는 처음 보는 판에 상수 예측을 못 넘는다 [확인: m2b_value_head:20,27-29].
  - 모델 판으로 따로 학습한 결과 예측기는 BCE 0.181, 상수는 0.687이다 [확인: jepa_planning:829].
- 도착 전 결정에서 벙커가 허용되지 않은 예가 있다(원인 미측정).
  - ZZZKBot 판, 도착 전 결정의 벙커 허용 비율 판 중앙값: 인접 시작 0.000, 대각 시작 0.065~0.066 [확인: probe_i:240].
  - 정책 표본으로 후보를 만들면, 허용되지 않은 행동은 계획기가 고를 수 없다 [추정: 구조상].

### 1.6 계획기

| 항목 | 내용 | 근거 |
|---|---|---|
| 쓰는 결정 | 거시만: CherryPi·Liu·Puppet Search 전략층. 미시만: Portfolio Greedy·SparCraft·MCTSCD. 둘 다(분리): Puppet Search 20% + NaiveMCTS 80% | [확인: 문헌 노트 4.2절 표] |
| 후보 생성 | 정책에서 K개 표본만 탐색. Sampled MuZero 바둑은 K=50에서 기준선 근접, Pacman은 K=2 부족·K=3 근접. Gumbel은 시뮬레이션 2회에서도 학습 | [확인: Sampled MuZero 그림 2·3], [확인: Gumbel MuZero 그림 2] |
| 드문 행동의 포함 확률 | 결정당 1% 행동은 K=50이면 약 39% 확률로 표본에 든다 | [추정: 1−0.99^50], 1% 근거 [확인: cp1rl:484] |
| SC2 선례 | AlphaStar Unplugged: 정책 표본 안에서만 MCTS. 탐색 없음 1425 → 탐색 1578, 최고 모델 프리 1563 | [기존 조사: mb_survey 3절 Elo 표], [확인: AlphaStar Unplugged 4.2절] |
| 실시간 예산(우리) | 1프레임 약 42 ms. 명령 유효 기한은 관측 + 24프레임. CP4 OpenBW 추론은 CUDA 3.2~3.6 ms, ROCm 23~31 ms. 지금 모델의 SC:R 실게임 지연은 미측정 | [확인: jepa_planning:64-65], [확인: 012 spec:49], [확인: m2b_scaleup:160] |
| 실시간 예산(문헌) | Pluto 대회 출품 설명: 프레임당 44 ms. Pluto GitHub: 예산 40 ms, 데스크톱 CPU step 약 20 ms, 6코어 i5-12500T·유닛 200기 약 60 ms, 후반 큰 전투 최대 약 3배. SC1 대회 55 ms 규칙. Ataraxos 수당 1.26초(턴제). StarWM 결정당 11.6초 | [확인: PLUTO_README], [확인: Pluto GitHub README], [2차], [확인: Ataraxos Ext. Data Fig. 2], [기존 조사: mb_survey 3절] |

- 제안(근거): 거시 결정에만 먼저 쓴다. (1) 우리 행동 공간은 자기회귀 6단이라 열거할 수 없다. (2) 추가 지연 허용치가 미정이다.

### 1.7 실행기와 SC:R 연동 (유지 범위)
- 그대로 둔다: 브리지 ↔ 에이전트는 `uranium-proto`만, 에이전트 코어는 게임 버전을 모름, 맵핵 금지, SC:R 명령은 네트워크 커맨드 경로로만 [확인: AGENTS.md 아키텍처 원칙].
- 실행기 규칙은 최소다(`pick_worker`·`pick_building` 결정론, 무효면 실패 기록) [확인: jepa_planning:92-93].
- SC:R 제약:
  - 플러그인은 게임 스레드를 막지 않는다 [확인: 012 spec:43].
  - 관측 → 명령 처리는 p50 2프레임, p99 3프레임이다 [확인: m7_scr:38].
  - 프레임 훅 p99는 0.37~0.49 ms다(기준 ≤ 0.5 ms) [확인: m7_scr:77].
  - 실전 추론은 Windows CUDA PC에서 한다 [확인: m7_scr:6].
- 실전은 realtime이라 시뮬레이터 분기가 불가능하다 [확인: 001 spec:27], [기존 조사: mb_survey 5절]. 실전 계획은 학습된 모델로만 할 수 있다.

### 1.8 학습된 세계 모델과 OpenBW의 역할 분담

| 역할 | 학습된 세계 모델 | OpenBW | 근거 |
|---|---|---|---|
| 실전 계획 | 가능(유일한 수단) | 불가(SC:R realtime) | [확인: 001 spec:27] |
| 학습 중 상상 rollout | 주 수단 | — | MOBA Dyna, Dreamer 4 [확인] |
| 정답·세계 모델 갱신·선택 | — | 실제 판 생성, privileged, 상대 관점 재생, 평가 | [확인: 030 spec:29], [확인: STATUS.md:38-39] |
| 상태 복제 분기 | — | 있음: 엔진 `copy_state`, BWAPI 포크 `saveSnapshot`/`loadSnapshot`. 우리 C ABI에 노출되지 않았고 사용 0건이다. 복원하면 BWAPI 유닛 객체를 다시 만들어 봇 포인터가 깨진다 | [확인: bwgame.h:19789-19791], [확인: BWData.cpp:1570-1590], [확인: uranium_bridge.h:138-145], [확인(작업자): GameImpl.cpp:1115-1200] |
| 강제 재생 분기 | — | 같은 seed로 새 판 + 줄기 행동 재생. lockstep·T0에서만 성립(관측 900개 일치). 5분 분량 4~5초 | [확인: 051 spec:11,19,22], [확인: jepa_planning:457,545-566] |
| 공개 봇 재현 | — | 보장 없음(시각·난수 seed). 고정 seed 패치는 [상대 풀 spec][s021]의 "패치하지 않음" 결정과 충돌 | [확인: jepa_planning:487], [확인: 051 spec:16] |
| 처리량 | GPU 계산 | 이 PC 동시 판 포화 약 18.4k~19.0k 프레임/초, Linux ROCm 호스트 5판 합 6,508. 추론이 끼면 CUDA 판당 180~300, ROCm 약 60 프레임/초 | [확인: m3_remote:40,44-58], [확인: jepa_planning:583] |

## 2. 설계 선택지

### 2.0 코어 구성

| 안 | 내용 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|---|
| (가1) 세계 모델이 코어, 정책 기울기 끝까지 끊음 | 세계 모델·belief 손실만 인코더·코어를 학습. 정책·가치는 처음부터 기울기를 끊은 잠재 위 | DreamerV3: 세계 모델 목적식은 예측·동역학·표현 손실뿐이고 actor·critic은 상상 궤적에서 학습 [확인: DreamerV3 학습 알고리즘 절, 이번에 대조]. 단 원문 ablation 문구상 보상·가치 예측 기울기가 표현을 정하는 것이 기본이다 [확인: DreamerV3 Ablations 절] | 잠재를 끊고 BC한 사례는 확인 범위에 없음 [추정]. 정책 품질이 잠재가 담은 정보에 묶임. RTS 선례 없음 |
| (가2) 세계 모델 사전학습 → BC 미세조정 | 단계 1 세계 모델 손실로 인코더·코어 학습. 단계 2 BC가 코어까지 미세조정(세계 모델 손실 유지). 단계 3 상상 RL 손실은 코어로 보내지 않음 | Dreamer 4: 1단계 세계 모델 사전학습, 2단계 "Finetune world model with task inputs for policy and reward heads"(BC·보상 머리 + 영상 손실 유지로 트랜스포머 미세조정), 3단계 상상 RL에서 "keep the transformer frozen" [확인: Dreamer 4 3절·3.3절·Algorithm 1, 이번에 대조] | BC 미세조정이 세계 모델 정보를 줄이는지 모름(CP4는 BC만으로 학습한 경우라 직접 근거 아님) [추정]. RTS 선례 없음 |
| (나) 공동 손실 몸통 | 한 몸통을 BC·RL·세계 모델·belief 손실이 처음부터 함께 학습 | MuZero 계열: 잠재가 펼친 동역학의 보상·가치·정책 예측으로 정해짐, 관측 복원 없음 [확인: MuZero 3절]. 지금 CP4: aux_jepa(λ 0.1)·aux_priv(λ 0.2) 보조 손실, 효과는 seed 잡음 폭 안 [확인: model2:114-122]. JOWA: 세계 모델과 Q 모델이 트랜스포머 공유 [확인: 초록 JOWA]. UniZero: 트랜스포머 잠재에서 다음 잠재·보상 + 정책·가치 [확인: UniZero] | 우리 시도에서 보조 손실이 표현을 바꾸지 못함. 손실 가중 조정이 새 하이퍼파라미터가 됨. 보조 모듈 step이 AdamW eps 1e-5에 눌림 [확인: jepa_planning:835] |
| (다) 분리 | 정책 몸통(지금 CP4 코어)과 세계 모델을 따로 둔다 | 우리 053 예측기: 고정 체크포인트 h 위 별도 모델. 결과 예측은 상수보다 나았지만(BCE 0.181 대 0.687) 행동 순위는 우연 수준 [확인: jepa_planning:829-832]. Defogger: 규칙 봇에 붙인 별도 예측기 [확인: Defogger] | 세계 모델 입력이 BC 코어의 h면 그 h가 덜 담은 정보를 못 씀(D1 배럭 수 R² h 0.681 대 화면 0.950) [확인: probe_i:42]. 요청 원문 전제("model이 코어")와 다름 |
| 비교: 모델 프리 자기대전 | Pluto형: 순수 자기대전 RL, 탐색·세계 모델 없음 | Pluto: 리플레이·모방·스크립트 없음, 315M, "no search" [확인: PLUTO_README]. 2026 CoG 우승, 결승 PurpleWave 4-1 [확인: CoG 2026 결과]. Generals.io GPU 4장 7일, 공개 래더 10주 1위 [확인: 초록] | 우리 RL 13 run 채택 0, 공개 봇 승률 변화 0(4절). Pluto 학습 계산량 비공개 [확인: PLUTO_README] |

- 사실:
  - MOBA Dyna 원문에는 같은 예산의 모델 프리 대조가 없다. 비교는 모델 기반 파이프라인 변형끼리뿐이다 [확인: MOBA Dyna 2·5.3절, 이번에 대조].
  - 모델 기반이 모델 프리보다 낫다는 RTS 근거는 확인 범위에 없다. 확인 범위의 RTS 1대1 최상위 성과는 모델 프리(AlphaStar, microRTS 2023 우승, Pluto)다 [기존 조사: mb_survey 0절], [확인: PLUTO_README·CoG 2026 결과].
  - 요청 원문은 model-based로 리팩토링하려 한다는 전제다(머리말). 이 절은 그 전제 안에서 코어 구성을 고르는 것이다.
- **기본안(미확정)**: (가2).
- 근거:
  - [확인] BC로 학습한 CP4 코어 출력은 관측 정보를 화면 입력보다 덜 담는다(D1 배럭 수 R² 0.681 대 0.950) [확인: probe_i:42].
  - [확인] 같은 측정에서 코어 앞쪽(e_pool 0.751)이 코어 출력(0.610)보다 높다(D2 벙커 수) [확인: probe_i:53].
  - [확인] 공동 손실((나))의 보조 손실은 효과가 잡음 폭 안이었다 [확인: model2:114-122].
  - 단서: (나)를 세계 모델이 주 손실인 가중으로 시험한 적은 없다. model2:114-122는 λ 0.1·0.2의 작은 보조 손실이고 행동 조건이 없었다 [확인: model2:114-122], [확인(작업자): auxiliary.py:26-51].
  - (가2)를 고른 이유: 요청 전제("model이 코어")에 가장 직접 맞고, 확인된 선례(Dreamer 4)가 하나 있는 안이다. (가1)은 BC 선례가 확인 범위에 없다. (나)와의 차이는 근거로 가려지지 않는다 [추정].
  - [추정] 세계 모델 손실이 코어의 주 손실이면 상황 정보가 더 남는다. 이 가설은 개편 모델에 같은 probe를 다시 걸어서 확인한다 [확인: probe_i:179,182는 가설로 기록].

### 2.1 세계 모델 형태

| 안 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|
| A. 잠재형 MuZero 계열(다음 잠재·보상·가치·정책) | MuZero는 관측 복원 없이 5 step 펼침 [확인: MuZero 3절]. EfficientZero V2는 1.3M 파라미터, 결정당 4.7×10⁷ FLOPs [확인: EfficientZero V2 표 7]. AlphaStar Unplugged 탐색 +153 Elo [기존 조사] | 가치 품질에 좌우되는데 우리 가치 머리가 약함(1.5절). 탐색 결과를 학습 목표로 쓰면 붕괴 [확인: AlphaStar Unplugged 5.10절] |
| B. 구조화 엔티티 모델(유닛 토큰 → 위치·체력·사건 회귀) | MOBA Dyna: 0.66M 파라미터, 세계 모델 말뭉치 10,700판. 200 tick 열린 루프 위치 오차: Dyna 전 22.8칸 → 계속 Dyna 9.7칸, 변화 없음 예측 28.5칸 [확인: MOBA Dyna 표 1·4]. 일부 기제는 손으로 쓴 규칙 [확인: 같은 곳] | 적 유닛이 안개 속이라 belief와 합쳐야 함. 적 위치 정답은 상대 관점 재생으로만 얻음. 모델이 못 그린 기제는 정책도 못 씀(기절 재현율 0%, 킬 앞 기절 7% 대 26%) [확인: MOBA Dyna 표 7] |
| C. 생성형(토큰·확산·비디오) | IRIS A100 8장 환경당 약 3.5일 [확인: IRIS 부록 G]. DIAMOND CS:GO 4090 12일·381M [확인: DIAMOND 6절]. Dreamer 4 2B·TPU-v5p 256~1024 [확인: Dreamer 4 4절] | 우리 관측은 픽셀이 아님. 기억이 짧음(Genie 16 프레임, DIAMOND 프레임 4장). 드문 사건에 약함 [확인: 각 원문]. 빠른 장비가 1대뿐(5절) |

- **기본안(미확정)**: B의 명시 정답(자기 유닛·사건·적 요약)과 A의 잠재 다음 상태 정답을 함께 둔다.
- 제안(근거):
  - 관측이 이미 엔티티 단위라 B의 정답을 바로 만들 수 있다.
  - 명시 정답이면 오늘 probe처럼 지속 기준선·지금 정답 기준선과 비교해 잴 수 있다(1.4절).
  - C는 계산량 사례가 우리 장비 규모를 넘는다.

### 2.2 시간 추상화

| 안 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|
| A. 고정 주기 두 단계 | Director K=8 [확인: Director 2.2절]. Pang(SC2) 상위 8초·하위 1초, 내장 AI 7단계 0.93·10단계 0.43 [확인: Pang 표 1] | 부정 근거: 고정 주기 여러 수준의 계층 세계 모델이 최종 return에서 기존 방법을 넘지 못했고, 주 문제는 상위 수준 모델 악용 [확인: 초록 2406.00483]. 이를 피한 근거는 찾지 못함 |
| B. 매크로·빌드 단위(또는 사건 단위) | CherryPi 빌드 25개 전환: 0.793 → 0.878~0.888 [확인: CherryPi 표 1]. TStarBot 매크로 165개 81.0% [확인: TStarBots]. Hi-LeWM: 학습 궤적 매크로로 탐색을 제한해야 +11.3~+14.7%p [확인: 초록 Hi-LeWM]. THICK·TAP 사건 경계 [2차]·[확인: 초록] | 우리 운영 계획 6개 효과 \|D\| < 0.05(T0) [확인: jepa_planning:833-834]. 매크로 정의가 상한 [기존 조사: mb_survey 6절 D] |
| C. 원시 행동만 | Pluto 6프레임마다 1 step, 탐색 없음 [확인: PLUTO_README]. MOBA Dyna tick 단위, 상상 1,400 tick [확인: MOBA Dyna] | CP4 판 길이 중앙값 10.6분 [확인: ctx_t2:139]. 긴 rollout 오차 누적(MBPO 200 step이 짧은 것보다 나쁨, 500 step 학습 불가) [확인: MBPO 6.2절] |

- 기본안 없음. A와 B를 동등한 선택지로 둔다. A의 부정 근거를 피할 근거를 찾지 못했다.
- 공통 사실:
  - 하위 단위는 어느 안이든 지금의 결정 단위다(정책이 원시 행동을 낸다).
  - A를 고르면 주기 후보로 CP4 바깥 LSTM 주기 32결정이 이미 있다 [확인: config/bc_m2b_teacher_t2.toml:54], [확인(작업자): variants.py:14,75-87].
  - 어느 쪽이든 상위 탐색은 정책·학습 궤적 안으로 제한한다(Hi-LeWM).

### 2.3 계획 사용

| 안 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|
| A. 학습 때만(Dyna·상상 RL) | MOBA Dyna 표 5 누적 계단(각 계단은 앞 계단의 변경을 포함, seed·길이가 다른 별도 실험): 게임 보상만 쓴 상상 학습 0.0% → +긴 판·승 보상 1.3% → +PPO 묶음 5.7% → +경험 보상 절반·shaping 33.7% → +계속 Dyna 루프 53.0% → +사망 벌점 제거·KL 앵커 70.2%(421/600, 보지 않은 seed). 세계 모델 고정 대조 +9.2%p [3.5, 14.7] [확인: MOBA Dyna 표 5·5.3·5.4절]. Dreamer 4 오프라인 상상 RL [확인] | 실제 판 앵커가 없으면 4~6 업데이트 안에 실제 승 약 30/60 → 0~8 [확인: MOBA Dyna] |
| B. 실전 탐색 | AlphaStar Unplugged 1425 → 1578 [기존 조사]. Ataraxos 매 수 1,000 rollout [확인] | 지연 허용치 미정, 지금 모델 SC:R 지연 미측정(1.6절). 탐색 목표로 학습하면 붕괴 |
| C. 둘 다 | MuZero. Ataraxos: 자기대전 RL + belief + 실전 탐색(belief 표본 상태에서 게임 규칙 시뮬레이터 rollout), 최고 선수 1명(Pim Niemeijer) 상대 20판 15승 1패 4무 [확인: Ataraxos Methods·Evaluation, 이번에 대조] | A·B의 걸림돌을 모두 가짐. Ataraxos의 rollout은 학습된 모델이 아니라 진짜 게임 규칙 |

- **기본안(미확정)**: A부터 한다. B는 지연 실측과 효과 확인 뒤 거시 결정에만 붙인다.
- 제안(근거): A는 실전 경로(SC:R)를 바꾸지 않는다. B는 OpenBW에서 같은 모델로 탐색 유무를 비교할 수 있다(AlphaStar Unplugged 비교 방식).

### 2.4 belief 사용

| 안 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|
| A. 정책 입력(추정값을 feature로) | Defogger +5초: 빌드 66, 전술 61, 둘 다 61(기준 61). +30초 전술 50 [확인: Defogger 표 2] | privileged로 학습한 값을 실전에 쓰는 문제(미정) [확인: jepa_planning:72]. 보조 손실로는 효과 없음 [확인: model2:118] |
| B. 계획용 표본(상상 시작 상태) | Ataraxos 표본 → rollout [확인]. 단일 belief 결정화는 완전 관측 대비 8~15% 이내 [2차] | 표본을 낼 분포형 머리가 필요함(지금 `aux_priv`는 MSE 점 추정) [확인(작업자): auxiliary.py:12-30]. 실전에 쓰면 A와 같은 미정 문제 |
| C. 안 씀(기억에 맡김) | Pluto: 별도 belief 없이 GRU + 느린 트랜스포머 기억 [확인: PLUTO_README] | 오늘 측정에서 h가 관측 이력보다 덜 꺼내짐(D1 풀 시각 0.580 대 0.761). 기억 512·64 차이 작음 [확인: probe_i:85] |

- **기본안(미확정)**: B를 학습 안에서만 쓴다(상상 시작 상태 표본, 세계 모델·critic 정답). 실전 사용은 7절 결정 뒤로 미룬다.
- 제안(근거): 학습 안에서만 쓰면 2026-11-09 개정 범위 안이다 [확인: 001 spec:29]. critic은 V(h,s) 형태로 둔다 [확인: Baisero·Amato 정리 5.1].

### 2.5 실제 시뮬레이터 사용

| 안 | 근거 사례·수치 | 우리 조건 걸림돌 |
|---|---|---|
| A. 실제 판 Dyna(세계 모델 갱신·정책 선택·앵커) | MOBA Dyna: 세계 모델 배치의 1/4을 지금 정책의 최근 실제 100판에서. 앵커 교체는 새 seed에서 9승 이상 많을 때. 실제 판은 정책 기울기를 주지 않음 [확인: MOBA Dyna 초록·4.3절] | 지금 인프라로 가능(hostd·RL actor). RL 중 게임이 learner 소비의 약 4배를 만들어 약 74% 버려짐 [확인: timeline:303] |
| B. 스냅샷 rollout | Ataraxos·ReBeL은 진짜 규칙으로 rollout [확인]. Liu(SC2)는 학습 동역학 오차가 커서 규칙 추상 시뮬레이터로 바꿈 [확인: Liu] | 브리지 C ABI 추가·[011][s011] 변경 필요. 복원 때 봇 포인터 깨짐, 상대 봇 내부 상태 복원 불가 [확인: jepa_planning:454-459]. 공개 봇 재현 불가 [확인: jepa_planning:487]. 실전(SC:R)에는 못 씀 |
| C. 안 씀(오프라인만) | AlphaStar Unplugged, Dreamer 4 | MOBA Dyna 게임 보상만 쓴 상상 학습 0.0% [확인: 표 5]. Iron: val 채점 점수는 오르는데 실전 승률은 내려감 [확인: iron:1428] |

- **기본안(미확정)**: A를 쓴다. T0 상대 강제 재생 분기(기존 051)는 행동 효과 측정용으로만 쓴다. B는 하지 않는다.
- 제안(근거): B의 기록된 걸림돌(봇 포인터, 공개 봇 내부 상태, 실전 불가)이 해결되지 않았다.
- A에서 ④를 실제 판으로 갱신할 때 ①②도 함께 갱신할지(7절 14번, 기본안 없음):
  - ④만 갱신: ⑤가 받는 z가 고정된다. 새 실제 판의 정보는 기존 잠재가 담을 수 있는 만큼만 ④에 들어간다 [추정].
  - ①②④ 함께 갱신: 잠재가 새 판에 맞춰지지만, ⑤가 받는 z가 학습 중에 움직인다 [추정].
  - 세계 모델을 고정하는 Dreamer 4식(3단계 트랜스포머 고정 [확인: Dreamer 4 3.3절])과 실제 판으로 세계 모델을 계속 갱신하는 MOBA Dyna식 [확인: MOBA Dyna 4.3절]을 합친 조합은 선례가 없다 [추정: 확인 범위 기준].

## 3. 학습 단계

코어 구성(2.0절)에 따라 단계가 달라진다.

| 코어 구성 | 단계 1 | 단계 2 |
|---|---|---|
| (가2) 기본안(미확정) | 인코더·코어·③④를 세계 모델·belief 손실로 학습. 가중치 시작점은 7절 4번 | BC가 코어까지 미세조정(세계 모델 손실 유지). 단계 3 강화학습 손실은 ①②④로 보내지 않음. ④는 실제 판으로 따로 갱신(①② 함께 갱신 여부는 7절 14번) |
| (가1) | 위와 같음 | ⑤ 정책·가치 머리만 기울기를 끊은 z 위에서 BC |
| (나) | 단계 1·2를 합쳐 공동 손실로 학습 | — |
| (다) | CP4 h 위에 ③④를 따로 학습(053 방식) | CP4 정책 그대로 또는 재학습 |

단계 3~5는 세 안이 같다.

### 3.1 단계 1: 세계 모델·belief 사전학습
- 데이터:
  - 사람 리플레이 33,880게임(8,637만 step, 대상 맵 투혼 10,476·서킷브레이커 725) [확인: dataset_stats:7,37-41]
  - 규칙 교사 판 6,075 [미확인: 코디네이터 문서 값, iron:1021, 원 집계 대조 안 함]
  - DAgger·자기 판 단계별 300~600 [확인: m2b_scaleup:76-82]
  - Iron 440판 + 대량 생성 유효 2,827(사용 여부는 7절 11번) [확인: timeline:932]
  - 분기 판 약 7,900(T0) [확인: mb_survey:58]
  - probe 판 450 [확인: probe:82-83]
- 목표: 다음 잠재·자기 상태·privileged 변화·사건·결과 예측. belief 정답 = privileged 383 + 상대 관점 재생 사건.
- 넘어가기 전에 확인할 것:

| 확인 | 지표 | 근거 |
|---|---|---|
| 행동 효과 구분: 효과가 측정된 분기에서 부호·순위가 맞는가 | B1(벙커 한 결정 강제 +19%p, 90초 금지 −16%p)을 떼어 둔 판에서 맞히는지. 이전 부호 일치 ≈ 0.5 | [확인: jepa_planning:827] |
| 지는 상황에서도 구분하는가(7절 1번) | 공개 봇·ZZZKBot 판(CP4 공개 봇 54/297)에서 같은 측정. 이전 측정은 모두 T0·이기는 상황 | [확인: mb_survey:12,32,53] |
| 순위가 우연이 아닌가 | 떼어 둔 분기 판 승 Spearman. 이전 단계 4는 우연 수준(≈ 0, 천장 0.78) | [확인: mb_survey:28] |
| 기준선을 넘는가 | 다단계 열린 루프 오차를 지속 기준선(변화 0)·지금 정답 기준선과 비교 | [확인: probe_i:100-106], [기존 조사: StarWM 복사 기준선] |
| 자기 판에서도 맞는가 | 정책 자기 판 오차(MOBA는 말뭉치에서는 정확, 자기 판에서 Dyna 전 22.8칸) | [확인: MOBA Dyna 표 4] |
| 드문 사건을 그리는가 | 탑승·적 도착 재현율(MOBA 기절 0%) | [확인: MOBA Dyna 표 7] |
| 잠재가 상황 정보를 담는가((가1)·(가2)·(나)) | 오늘 probe 질문을 같은 방식으로 다시 재서 CP4 h와 비교 | [확인: probe 4절 방법] |

- 예상 실패·감시:
  - 복사 기준선에 붙음(StarWM 적 예측) [기존 조사].
  - 우도는 좋은데 쓸모없음(우도-보상 상관 −0.06·0.07) [확인: Objective mismatch 4.1절].
  - 보조 모듈 step이 AdamW eps 1e-5에 눌림(정상의 1/5~1/15) [확인: jepa_planning:835].
  - 시작 위치 같은 외생 변수만 배움(ZZZKBot 220판 승 전부 대각 시작) [확인: probe_i:207-214]. 결과 머리를 시작 위치별로 나눠 본다.

### 3.2 단계 2: 정책 사전학습(BC)
- 데이터: 기존 경로(사람 → 교사 혼합 → DAgger → 교사 라운드) [확인: mb_survey:40].
- 목표: 계획 후보를 낼 정책 사전분포. (가2)면 세계 모델 손실을 유지한 채 코어까지 미세조정하고, (가1)이면 기울기를 끊은 잠재 위에서 학습한다.
- 넘어가기 전에 확인할 것:
  - 공개 봇 300판(6봇 × 50) 표준 지점에서 CP4와 비교 [확인: ctx_t2:126-134]. (가1)은 기울기를 끊어도 BC 품질이 유지되는지, (가2)는 BC 미세조정 뒤에도 세계 모델 지표(3.1절)가 유지되는지가 핵심이다 [추정].
  - 핵심 방어 행동이 사전분포에 있고 마스크가 허용하는가. 도착 전 벙커 허용 비율은 인접 시작 판 중앙값 0.000이었다 [확인: probe_i:240].
  - 세 종족 상대를 가중치 하나로 [운영 기록: single-model-all-races].
- 예상 실패: 방어 행동 확률이 결정당 1% 미만이면 표본에 드물게 든다(K=50에서 약 39% [추정: 1−0.99^50]) [확인: cp1rl:484].

### 3.3 단계 3: 모델 기반 RL(상상 + 실제 판 Dyna)
- 데이터: 실제 상태에서 짧게 분기한 상상 rollout(MBPO 방식) + OpenBW 실제 판. 실제 판은 세계 모델 배치와 정책 선택·앵커에만 쓴다.
- 목표: 교사 상한을 넘는 정책 개선.
- 넘어가기 전에 확인할 것:
  - 보지 않은 seed 실제 판 승(상상 지표 아님)
  - 세계 모델 고정 대조(MOBA +9.2%p 방식)
  - 상상 지표 ↔ 실제 승 상관
  - 같은 실제 판 예산의 모델 프리 RL 대조(7절 13번). MOBA 원문에는 이 대조가 없다
  - 근거: [확인: MOBA Dyna 표 5·5.3절]
- 감시:
  - 실제 판 점검 주기(MOBA는 앵커가 없으면 4~6 업데이트 안에 붕괴) [확인: MOBA Dyna].
  - 초반 빌드 갈림길 뒤집힘(t2 출발 RL `zerg_build` 51/64, KL 0.1 안팎에서도) [확인: leak_fix:133,143].
  - 수동적 플레이 붕괴(셀프플레이) [확인: cp1rl:31-46].
  - KL(π‖π_BC) [확인: jepa_planning:108-110].
  - 자기 판 모델 오차.

### 3.4 단계 4: 자기대전·리그
- 데이터: 자기 판, 공개 봇 풀, exploiter.
- 목표: 셀프 리그 BC 대비 ≥ 90%(000-G2), 공개 봇 종족×맵 6조합 각 ≥ 80%(000-G1) [확인: 000 spec:29-30].
- 근거: AlphaStar 리그(주 에이전트 + exploiter) [확인: 블로그]. Generals.io·Pluto 순수 자기대전 [확인: 초록], [확인: PLUTO_README].
- 넘어가기 전에 확인할 것:
  - 리그 후보가 가중치 여러 개가 되면 하나로 고르는 경로가 있는가 [운영 기록: single-model-all-races].
  - 공개 봇 300판 기준 퇴보가 없는가(t1 출발 RL 44 → 30) [확인: model2:604-613].

### 3.5 단계 5: 실전 탐색
- 목표: 거시 결정에서 정책 표본 K개 × 짧은 상상 → 가치로 마무리.
- 넘어가기 전에 확인할 것:
  - OpenBW에서 같은 모델의 탐색 유무 비교(AlphaStar Unplugged 비교 방식)
  - SC:R 실게임 지연 실측
  - 지연 허용치 안인가(미정)
- 금지: 탐색 결과를 그대로 정책 학습 목표로 쓰기(붕괴) [확인: AlphaStar Unplugged 5.10절].
- 참고: 탐색 라벨 증류는 정책망 단독 61.9%, 탐색 65.8%였다 [확인: Barriga 표 3].

## 4. 예전 시도와의 차이

| 시도 | 막힌 이유(기록된 것) | 이 구조가 다르게 하는 것 | 그대로 남는 위험(6절에 따로 쓰지 않음) |
|---|---|---|---|
| JEPA 보조 손실(모델 2) | λ 비교 7 run 모두 seed 잡음 폭 안, 행동 NLL 효과 −0.00000. 사용자 결정 11-10 기본안 유지, eps 안 B는 11-19 보류 [확인: model2:114-122,148-150], [확인: timeline:775-776] | (가1)·(가2)에서는 예측이 보조가 아니라 코어를 학습시키는 주 손실. 행동 조건 입력(기존 aux_jepa는 행동 입력 없음) [확인(작업자): auxiliary.py:26-51] | 예측이 결정에 쓰이는지 모름(probe는 꺼내지는지만). 보조 모듈 eps 문제 |
| JEPA 계획(S0~B3, 053·054) | 정책이 고를 만한 행동·계획을 바꿔도 판 결과가 측정할 만큼 안 바뀜 → 정답 신호 거의 없음. B2 ±0.02, B3 \|D\| < 0.05. 모두 T0 상대. 11-19 사용자 결정으로 판 측정 멈춤 [확인: jepa_planning:820,831-834,847-849] | 결과 대신 다음 상태·사건을 정답으로(분기 판만이 아니라 모든 실제 판이 정답). 실제 판으로 실제 승을 직접 잼 | 행동 사이 효과가 작으면 계획기가 고를 것이 없음. 공개 봇 분기 재현 불가 |
| RL Checkpoint 1 계열 13 run | 승패를 상대 첫 목표(외생)가 정함. 한 결정이 승패를 바꿀 확률이 작음. 방어 행동이 BC 사전분포에 1% 미만. 러시 구간 step 약 4%. 자기 모방이 운을 복제. 측정 잡음(10판 ±30%p). 원인 아님: KL·off-policy·엔트로피 붕괴·privileged critic [확인: cp1rl:480-489] | 드문 구간을 상상에서 더 많이 굴릴 수 있음 [추정]. 계획으로 사전분포 밖 행동을 평가할 수 있음 [추정: 표본에 들 때만] | 외생 결과(ZZZKBot 220판 승 전부 대각 시작) [확인: probe_i:207-214]. 드문 행동은 표본에 드물게 듦. 측정 잡음 |
| AC1(RL 판정 기준, T0 저그 러시 판, [042][s042] 042-AC1) | Checkpoint 1 계열 6 run 모두 미달 [확인: cp1rl:31-46]. 모델 2 경로 2: BC 80.0% → RL 84.8%(3 seed 평균), 판정 문턱(BC 구간 상한 85.0%) 미달 [확인: model2:670-675] | 같은 실제 판 예산에 상상 step을 더함 [추정] | 판정이 T0 저그 러시라 이기는 상황 위주 |
| t2 출발 RL 붕괴(`m2-rl-fix-3`) | 204 update 안에 초반 빌드 갈림길(1~2 결정) 뒤집힘, KL 0.1 안팎. 중단 규칙 [확인: leak_fix:133,143] | 없음(상상 RL도 같은 정책 갱신) | 같은 붕괴가 상상 안에서 더 빨리 날 수 있음 [추정]. 빌드 누출 지표를 감시 목록에 둠(3.3절) |
| Iron 교사 | 섞어 학습 21.7%(기준과 차이 없음), Iron만 1.7%·1.3%. val 채점 점수는 오르는데 실전 승률은 내려감. 12-02 사용자 결정 "Iron 갈래를 멈춤" [확인: iron:1428], [확인: timeline:932] | 세계 모델 데이터로는 모방 목표와 다른 용도(동역학) [추정] | 오프라인 지표와 실제 승의 괴리(6절). Iron 데이터 재사용 범위는 7절 11번 |

## 5. 자원과 일정 감

### 5.1 우리 자원

| 항목 | 값 | 근거 |
|---|---|---|
| 이 PC | Windows, RTX 4070 Ti SUPER 16 GB, CUDA bf16. RAM 31.6 GB, 무거운 작업 둘을 겹치면 죽음 | [확인: bench_cuda:4], RAM·겹침 [운영 기록: hosts-reference] |
| Linux ROCm 호스트 1·2호기(BC-250) | ROCm f32, 공유 메모리 14.85 GiB, 같은 PyTorch 조건에서 이 PC의 약 1/6 속도, 학습 프로세스 ≤ 12 GiB. 2호기는 12-01 GPU 메모리 접근 오류 뒤 다시 실행이 사용자 결정 대기 | [확인: torch_vs_burn:170], [확인: 060 spec:56-61], [확인: timeline:905], 메모리 [운영 기록: hosts-reference] |
| Linux 노트북(GTX 1660 Ti) | GPU 작업 안 함 | [운영 기록: host-usage-rules] |
| CP4 학습 메모리(이 PC) | (기억 512, 묶음 256, 8)까지 12.14 GiB | [확인: context_length:40-48] |
| 사람 데이터 | 8,637만 step | [확인: dataset_stats:37-41] |
| 저장 예산 | 데이터셋 ≤ 600 GB, 지금 약 131~136 GiB [추정: 어림] | [확인: 060 spec:63-68], [확인: 047 spec:324] |
| 지난 RL 규모 | 13 run, 6,596만 agent step, 학습 판 24,356, learner 약 89시간 | [확인: cp1rl:31-46] |
| learner 속도 | 이 PC V-trace 264~298 step/s, ROCm 약 28 | [확인: cp1rl:195-199] |

### 5.2 문헌 계산량

| 사례 | 규모 | 근거 |
|---|---|---|
| MOBA Dyna | 0.66M 파라미터. 세계 모델 말뭉치 10,700판(234 GB). 루프 전체 실제 판 약 4.6만(약 3.8만은 체크포인트 선택용). 둘의 겹침은 원문에 없음. 클라우드 기록분 $382 | [확인: MOBA Dyna 표 1, 1·6·7절, 이번에 대조] |
| Generals.io | GPU 4장 7일, 자기대전만 | [확인: 초록] |
| Ataraxos | RL H100 16장 1주 + belief H100 4장 4일, $8,000 미만 | [확인: Ataraxos] |
| Pluto | 315M, 학습 계산량 비공개 | [확인: PLUTO_README] |
| AlphaStar | 에이전트당 TPU 32개 44일 | [2차] |
| AlphaStar Unplugged | 사람 판 약 140만, 10¹⁰ 프레임 | [확인: 3.1·5.3절] |
| DreamerV3 | 12M~400M, Minecraft A100 1장 9일 | [확인], [기존 조사] |
| Dreamer 4 | 2B, TPU-v5p 256~1024 | [확인: 4절] |
| TD-MPC2 | RTX 3090 GPU-day 3.7(1M)~33(317M) | [확인: 표 1] |
| Director | V100 1장 24시간 미만 | [확인: 3절] |
| microRTS RAISocketAI(모방 → PPO) | 약 70 GPU-day | [확인: 표 II·XX] |

- 소비자 GPU 1장으로 SC 규모 세계 모델을 학습한 사례는 찾지 못했다 [기존 조사: mb_survey:211].
- [추정] 판 수는 MOBA Dyna 말뭉치(1만 판)와 우리 사람 리플레이(약 3.4만 게임)가 같은 자릿수다. MOBA 모델은 0.66M로 CP4(1억 3,868만 [확인: m2b_scaleup:45-63])보다 훨씬 작다.
- [추정] 계산량 근거가 있는 사례(Generals.io, Ataraxos)는 데이터센터 GPU 여러 장 × 1주 규모다. 우리는 빠른 장비가 1대라, 같은 규모면 벽시계가 여러 배 길어진다(배수는 근거 없음).
- 일정은 수치 근거가 없어 쓰지 않는다. 단계 1 관문 측정 뒤에 다시 어림한다.

## 6. 위험

4절에 적은 위험(외생 결과, 행동 효과 작음, 측정 잡음, 빌드 붕괴)은 다시 쓰지 않는다.

| 위험 | 근거 | 완화(문헌에 있는 것) |
|---|---|---|
| 모델 오차 누적 | MBPO 오차 경계가 분기 길이에 선형, 200 step 악화 [확인: MBPO 정리 4.2·6.2절]. StarWM 10초 지평 열화 [기존 조사]. Liu 학습 동역학 시제품 포기 [확인: Liu] | 짧은 분기 + 가치로 마무리(TD-MPC2 H=3, DreamerV3 16) [확인] |
| 계획·상상이 모델 오차를 파고듦 | 계층 모델 상위 악용 [확인: 초록 2406.00483]. Hi-LeWM 제한 없는 탐색이 나쁜 매크로 선택 [확인: 초록]. MOBA 앵커 없으면 붕괴 [확인] | 정책·학습 궤적 안으로 탐색 제한, 실제 판 앵커 |
| 상상 지표와 실제 승의 괴리 | MOBA 상상 보상-실제 승 상관 0.23, 상상 타워 −0.10 [확인: MOBA Dyna]. 우도-보상 ρ ≈ 0 [확인: Objective mismatch]. Iron val↑ 실전↓ [확인: iron:1428] | 채택·앵커 교체를 실제 판으로만 |
| 모델이 못 그린 기제 | MOBA 기절 0%, 감속 1% [확인: 표 7]. 우리 러시 방어는 벙커 → 탑승 → 수리가 다 맞아야 함 [확인: cp1rl:483] | 사건 머리 재현율 감시 |
| 실시간 예산 | 1프레임 약 42 ms, ROCm 추론 23~31 ms, SC:R 실게임 미측정(1.6절) | 거시 결정만, 학습 때만 계획 |
| 탐색 결과를 학습 목표로 쓸 때 붕괴 | AlphaStar Unplugged [확인: 5.10절] | 탐색은 결정 시에만, 증류는 Barriga식 비교 뒤 |
| 시뮬레이션·표본 수 부족 | MuZero 16 이하 학습 실패, Sampled MuZero K=2 부족 [확인] | Gumbel(2회에서도 학습) [확인] |
| belief를 잘못된 곳에 씀 | Defogger +30초 전술 50(기준 61) [확인: 표 2] | 지평·쓰는 곳별로 나눠 측정 |
| 상태만 보는 critic 편향 | [확인: Baisero·Amato 정리 4.2] | V(h,s) |
| (가1) BC 품질 저하 / (가2) BC 미세조정이 세계 모델 정보를 줄임 | [추정] | 단계 2 관문(CP4 비교, 세계 모델 지표 재측정) |
| 메모리 | ROCm 학습 ≤ 12 GiB, CP4 몸통 + 세계 모델은 재확인 필요 [확인: mb_survey:157] | 이 PC 주 학습(060-R8) |
| 갈래가 가중치 여러 개로 | [운영 기록: single-model-all-races] | 최종 선택 경로를 계획에 적음 |
| Dreamer 4식 고정과 MOBA Dyna식 계속 갱신을 합친 조합 | 선례 없음 [추정: 확인 범위 기준]. ①②를 함께 갱신하면 ⑤의 입력 z가 움직임 [추정] | 7절 14번 선택, 갱신 전후 실제 판 승 비교 |

## 7. 사용자에게 물을 결정

Plan 승인·spec 작성 전에 정할 것. 모든 기본안은 미확정이다.

| # | 질문 | 기본안(미확정) | 이유 |
|---|---|---|---|
| 1 | 단계 1 관문에 지는 상황(공개 봇·러시)의 행동 효과 측정을 넣을까요? | 넣는다 | 이전 측정은 이기는 상황(T0)뿐이었다(4절). [모델 기반 학습 조사][mb_survey] 0절 |
| 2 | 1번 측정 상대: ① 자체 규칙 봇만 ② 측정 전용으로 난수를 고정한 공개 봇 변형. ②는 [상대 풀 spec][s021]의 "공개 봇을 패치하지 않음" 결정을 다시 보는 것 | ②를 봇 하나로 재현 가능성만 먼저 시험, 경과 시간 기반 봇은 뺌 | [모델 기반 학습 조사][mb_survey] 7절 3번의 기존 기본안과 같음 |
| 3 | 코어 구성(2.0절): (가1) 세계 모델이 코어, 정책 기울기 끝까지 끊음 (가2) 세계 모델 사전학습 뒤 BC가 코어까지 미세조정, 강화학습 손실은 코어로 보내지 않음(Dreamer 4식) (나) 공동 손실 몸통 (다) 분리 | (가2) | 요청 전제("model이 코어")에 가장 직접 맞고, 확인된 선례(Dreamer 4)가 하나 있는 안 [확인: Dreamer 4 3.3절]. (가1)은 BC 선례가 확인 범위에 없음. (나)와의 차이는 근거로 가려지지 않음 [추정]. 참고: BC 코어가 상황 정보를 덜 담음 [확인: probe_i:42,53], 작은 보조 손실은 효과 없음 [확인: model2:114-122](세계 모델이 주 손실인 (나)는 시험한 적 없음) |
| 4 | 가중치 시작점: (ㄱ) 인코더·코어 모두 CP4에서 (ㄴ) 인코더만 CP4, 코어는 새로 (ㄷ) 모두 새로 | 기본안 없음(동등) | 인코더 가중치 재사용 여부의 근거 없음 [추정]. probe_i:53은 CP4 안에서 코어를 지나며 정보가 덜 꺼내진다는 것이고, CP4 인코더 가중치가 낫다는 근거는 아님. probe_i:68-72의 무작위 초기화는 인코더·코어 전체를 새로 만든 망이고, 해석 리포트는 이를 가설로 설명함 [확인: probe_i:79]. 어느 경우든 코어를 새로 학습하면 CP4 행동 머리 가중치는 맞지 않음 |
| 5 | 세계 모델 형태(2.1절) | 구조화 엔티티 명시 정답 + 잠재 다음 상태 | 관측이 엔티티 단위, 측정 가능한 정답 |
| 6 | 상위 시간 단위(2.2절): 고정 주기 / 매크로·사건 단위 | 기본안 없음(동등) | 고정 주기에 부정 근거가 있고, 이를 피할 근거를 찾지 못함 |
| 7 | 계획 사용 시점(2.3절) | 학습 때만 먼저, 실전 탐색은 지연 실측 뒤 | 실전 경로 불변, 지연 허용치 미정 |
| 8 | privileged로 학습한 belief 추정값을 실전 입력·채점에 쓸까요? | 쓰지 않음(학습 안에서만) | [모델 기반 학습 조사][mb_survey] 7절 4번 기존 기본안과 같음. 2026-11-09 개정은 학습 정답까지만 다룸 |
| 9 | OpenBW 스냅샷 rollout용 브리지 작업을 할까요? | 하지 않음. 실제 판 Dyna + T0 강제 재생 측정만 | 기록된 걸림돌 미해결, 실전에 못 씀(2.5절) |
| 10 | 실전 결정 하나에 더해도 되는 지연은? | CUDA 기준 p99 ≤ 1프레임(약 42 ms). 그 전에 CP4 SC:R 실게임 지연을 실측 | 기존 기본안(미확정) [확인: mb_survey:199] |
| 11 | 12-02 "Iron 갈래를 멈춤"이 세계 모델 학습 데이터로 Iron 판을 쓰는 것까지 포함하나요? 분기 판·probe 판도 넣을까요? | 포함하지 않는 것으로 보고 넣는다(동역학 정답으로만, 모방 목표에는 안 씀) | 그 결정이 모방 학습 결과에 대한 것이었다는 해석은 [추정]이다 [확인: timeline:932]. 판 수는 필요 기준으로 [운영 기록: data-size-by-need] |
| 12 | 단계별 관문(3절)의 판정 문턱 | 문턱 없이 숫자만으로 단계 1을 보고한 뒤 정함 | 오늘 probe와 같은 방식 [확인: probe:32] |
| 13 | 단계 3에 같은 실제 판 예산의 모델 프리 RL 대조를 둘까요? | 둔다 | 모델 기반이 낫다는 RTS 근거가 확인 범위에 없고, MOBA Dyna 원문에도 대조가 없음(2.0절). 대조가 없으면 결과를 해석할 수 없음 |
| 14 | 단계 3에서 ④를 실제 판으로 갱신(Dyna)할 때 ①②(인코더·코어)도 함께 갱신할까요? ④만 / ①②④ 함께 | 기본안 없음(선택지) | ④만이면 ⑤의 입력 z가 고정되지만 새 정보가 기존 잠재 안에서만 들어감. 함께면 잠재가 새 판에 맞춰지지만 ⑤의 입력 z가 학습 중에 움직임. 두 방식을 합친 선례 없음 [추정](2.5절) |

- 정해진 뒤의 절차:
  - 새 spec은 03x·04x·05x의 빈 번호로 쓴다. 후보는 035~039·048·049·056~059다 [추정: README 목록에서 빠진 번호].
  - 바뀔 기존 spec은 [001][s001]·[032][s032]·[041][s041]·[042][s042]·[050][s050]이다. 9번이 "한다"면 [011][s011]도 바뀐다.
  - 큰 작업이라 Plan 모드 승인을 받는다 [확인: AGENTS.md Spec Driven 6].

## 8. 출처

### 8.1 외부 문헌
- MuZero https://arxiv.org/abs/1911.08265 · Sampled MuZero https://arxiv.org/abs/2104.06303 · Gumbel MuZero https://iclr.cc/virtual/2022/poster/6418 · MuZero Unplugged https://arxiv.org/abs/2104.06294
- EfficientZero V2 https://arxiv.org/abs/2403.00564 · TD-MPC2 https://arxiv.org/abs/2310.16828 · UniZero https://arxiv.org/abs/2406.10667 · DreamerV3 https://arxiv.org/abs/2301.04104 · Dreamer 4 https://arxiv.org/abs/2509.24527
- IRIS https://arxiv.org/abs/2209.00588 · 개선 TWM https://arxiv.org/abs/2502.01591 · DIAMOND https://arxiv.org/abs/2405.12399 · Genie https://arxiv.org/abs/2402.15391 · JOWA https://arxiv.org/abs/2410.00564
- MOBA Dyna(구조화 세계 모델) https://arxiv.org/abs/2610.08033 · StarWM https://arxiv.org/html/2602.14857v2
- Director https://arxiv.org/abs/2206.04114 · THICK https://cgumbsch.github.io/blog/thick · HWM https://arxiv.org/abs/2604.03208 · Hi-LeWM https://arxiv.org/abs/2607.12547 · 계층 세계 모델 한계 https://arxiv.org/abs/2406.00483 · TAP https://arxiv.org/abs/1808.07784 · ASI https://arxiv.org/abs/1808.04768
- Asymmetric actor-critic https://arxiv.org/abs/1710.06542 · Baisero·Amato https://arxiv.org/abs/2105.11674 · Learning by Cheating https://arxiv.org/abs/1912.12294 · Scaffolder https://arxiv.org/abs/2405.14853 · Informed Dreamer https://arxiv.org/abs/2306.11488 · PIGDreamer https://arxiv.org/abs/2508.02159
- ReBeL https://arxiv.org/abs/2007.13544 · Ataraxos https://arxiv.org/abs/2511.07312 · Generals.io https://arxiv.org/abs/2606.23348
- Defogger https://arxiv.org/abs/1812.00054 · CherryPi 빌드 선택 https://arxiv.org/abs/1811.08568 · Liu 추상 순방향 모델 https://arxiv.org/abs/1903.00715 · Pang https://arxiv.org/abs/1809.09095 · TStarBots https://arxiv.org/abs/1809.07193
- NaiveMCTS https://arxiv.org/abs/1710.04805 · Barriga 2017 https://arxiv.org/abs/1709.03480 · Puppet Search https://ojs.aaai.org/index.php/AIIDE/article/view/12779 · MCTSCD https://arxiv.org/abs/1812.11371 · Portfolio Greedy https://www.cs.mun.ca/~dchurchill/publications/pdf/combat13.pdf
- microRTS RAISocketAI https://arxiv.org/abs/2402.08112 · MBPO https://arxiv.org/abs/1906.08253 · Objective mismatch https://arxiv.org/abs/2002.04523
- AlphaStar Unplugged https://arxiv.org/abs/2308.03526 · AlphaStar 블로그 https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
- Pluto GitHub README https://github.com/tscmoo/pluto · PLUTO_README(대회 출품 설명) https://davechurchill.ca/starcraft/cog/results/2026/PLUTO_README.txt · CoG 2026 결과 https://davechurchill.ca/starcraft/cog/results/2026/
- UAlbertaBot https://github.com/davechurchill/ualbertabot/wiki · Stardust https://github.com/bmnielsen/Stardust · PurpleWave https://github.com/dgant/PurpleWave · FAP https://www.satirist.org/ai/starcraft/blog/archives/334-a-first-look-at-the-FastAPproximation-combat-simulator.html · MCRS https://www.satirist.org/ai/starcraft/blog/archives/707-MCRS-and-TorchCraftAI.html
- "이번에 대조"로 표시한 값(MOBA Dyna 표 5·판 수·모델 프리 대조 없음, Defogger 표 2, Ataraxos 상대 선수, Pluto README 두 개)은 리뷰 반영 때 원문을 다시 읽어 확인했다.

### 8.2 내부 문서 약칭

| 약칭 | 경로 |
|---|---|
| jepa_planning | [docs/report/plan/2026_11_11_14_56_jepa_planning.md][jepa_planning] |
| model2 | [docs/report/plan/2026_11_09_22_18_model2.md][model2] |
| cp1rl | [docs/report/release/2026_11_08_13_35_checkpoint1_rl.md][cp1rl] |
| checkpoint3_4 | [docs/report/release/2026_11_27_21_37_checkpoint3_4.md][cp34] |
| probe, probe_i | [이해도 측정][probe], [이해도 측정 해석][probe_i] |
| mb_survey | [docs/report/survey/2026_12_03_00_07_model_based_survey.md][mb_survey] |
| iron, iron_mass | [docs/report/experiment/2026_11_30_14_07_iron_teacher.md][iron], [docs/report/experiment/2026_12_02_00_49_iron_mass.md][iron_mass] |
| leak_fix | [docs/report/experiment/2026_11_17_20_08_teacher_leak_fix.md][leak_fix] |
| m2b_scaleup | [docs/report/experiment/2026_11_20_10_33_m2b_scaleup.md][m2b] |
| ctx_t2 | [docs/report/experiment/2026_11_30_05_06_ctx_t2.md][ctx_t2] |
| context_length | [docs/report/bench/2026_11_29_11_32_context_length.md][context_length] |
| m2b_value_head | [docs/report/investigation/2026_11_21_09_22_m2b_value_head.md][value_head] |
| m3_remote, m7_scr | [docs/report/milestone/2026_10_16_12_28_m3_remote.md][m3_remote], [docs/report/milestone/2026_10_23_00_16_m7_scr_bridge.md][m7_scr] |
| dataset_stats | [docs/report/survey/2026_10_20_12_52_dataset_stats.md][dataset_stats] |
| bench_cuda, torch_vs_burn | [docs/report/bench/2026_10_20_14_44_bench_cuda.md][bench_cuda], [docs/report/bench/2026_10_23_18_30_torch_vs_burn.md][torch_vs_burn] |
| timeline | [docs/timeline.md][timeline] |
| spec | [000][s000], [001][s001], [011][s011], [012][s012], [021][s021], [030][s030], [031][s031], [047][s047], [051][s051], [053][s053], [060][s060] |
| 코드·설정 | `crates/uranium-env/src/features/schema.rs`, `bridge/openbw/include/uranium_bridge.h`, `crates/uranium-match/src/branch.rs`, `python/uranium/model/{net,encoders,core,heads,value,auxiliary,variants}.py`, `python/uranium/diag/planning/{pred,dump}.py`, `config/bc_m2b_teacher_t2.toml`(CP4 학습 설정) |
| git 밖 | `third_party/openbw/bwgame.h`, `third_party/bwapi/bwapi/OpenBWData/BW/BWData.cpp`, `local/work/understand_probe/STATUS.md`(상대 관점 재생 도구), 입력 노트 `local/work/wm_arch/` |
| 운영 기록 | 저장소 밖 사용자 운영 메모(장비 상태·사용 규칙, 단일 가중치 원칙, 데이터 양 원칙). 저장소 문서에 같은 내용이 있으면 그 문서를 함께 적음 |

[mb_survey]: 2026_12_03_00_07_model_based_survey.md
[dataset_stats]: 2026_10_20_12_52_dataset_stats.md
[probe]: ../investigation/2026_12_03_10_30_understanding_probe.md
[probe_i]: ../investigation/2026_12_03_12_26_understanding_probe_interpretation.md
[value_head]: ../investigation/2026_11_21_09_22_m2b_value_head.md
[jepa_planning]: ../plan/2026_11_11_14_56_jepa_planning.md
[model2]: ../plan/2026_11_09_22_18_model2.md
[cp1rl]: ../release/2026_11_08_13_35_checkpoint1_rl.md
[cp34]: ../release/2026_11_27_21_37_checkpoint3_4.md
[iron]: ../experiment/2026_11_30_14_07_iron_teacher.md
[iron_mass]: ../experiment/2026_12_02_00_49_iron_mass.md
[leak_fix]: ../experiment/2026_11_17_20_08_teacher_leak_fix.md
[m2b]: ../experiment/2026_11_20_10_33_m2b_scaleup.md
[ctx_t2]: ../experiment/2026_11_30_05_06_ctx_t2.md
[context_length]: ../bench/2026_11_29_11_32_context_length.md
[bench_cuda]: ../bench/2026_10_20_14_44_bench_cuda.md
[torch_vs_burn]: ../bench/2026_10_23_18_30_torch_vs_burn.md
[m3_remote]: ../milestone/2026_10_16_12_28_m3_remote.md
[m7_scr]: ../milestone/2026_10_23_00_16_m7_scr_bridge.md
[timeline]: ../../timeline.md
[s000]: ../../spec/2026_10_15_22_24_000-overview.md
[s001]: ../../spec/2026_10_15_22_24_001-system-architecture.md
[s011]: ../../spec/2026_10_15_22_24_011-bridge-openbw.md
[s012]: ../../spec/2026_10_15_22_24_012-bridge-remastered.md
[s021]: ../../spec/2026_10_15_22_24_021-opponent-pool.md
[s030]: ../../spec/2026_10_15_22_24_030-observation.md
[s031]: ../../spec/2026_10_15_22_24_031-action-space.md
[s032]: ../../spec/2026_10_15_22_24_032-model-architecture.md
[s041]: ../../spec/2026_10_15_22_24_041-imitation-learning.md
[s042]: ../../spec/2026_10_15_22_24_042-rl-training.md
[s047]: ../../spec/2026_11_29_15_10_047-iron-teacher-data.md
[s050]: ../../spec/2026_10_15_22_24_050-evaluation.md
[s051]: ../../spec/2026_11_12_12_39_051-branch-games.md
[s053]: ../../spec/2026_11_18_08_58_053-planning-predictor-data.md
[s060]: ../../spec/2026_10_15_22_24_060-infra.md
