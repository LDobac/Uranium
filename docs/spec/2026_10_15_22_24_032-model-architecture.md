# 032 — Model Architecture (PyTorch)

- **Status**: Approved (2026-10-15, **2027-01-01 개정(사용자 확인 2027-01-01 K667)**: R28 ③ 예외, 단계 ② `--init`에서 학습 안 된 상상 머리만 크기를 바꿔 새로 시작. **2026-12-30 개정 2(사용자 결정 K643)**: §6 `URANIUM_TRAIN_GRAPH_TRIM` 동작을 바꿈(재개 뒤 처음 나온 EMA 목표 인코더 모양 뒤 순환 참조 정리, 새 모양·새 그래프 update 끝에 정리와 빈 예약 반환), 기본 `off` 그대로. **2026-12-30 개정(사용자 결정 K641)**: §6 `URANIUM_TRAIN_GRAPH_TRIM`(구간 그래프를 새로 만든 update 끝에 빈 예약 반환) 추가, 기본 `off`. **2026-12-29 개정 2(사용자 확인 2026-12-29)**: §6 `URANIUM_LOC_ROWS`(2단계 BC 손실의 위치 헤드를 쓰는 행만 계산) 되살림, 기본 `off`. **2026-12-29 개정(사용자 결정 K632·K633)**: §6 3차 스위치 묶음과 4차 8개를 1단계 학습 CUDA 기본 켬(`URANIUM_TRAIN_WGRAD_SEGMENTS=4`, `URANIUM_TRAIN_TERMS_ONCE`·`URANIUM_TRAIN_PREFETCH`는 `off`), 2단계·ROCm·추론 그대로. **2026-12-28 개정(사용자 확인 2026-12-28)**: §6 1단계 학습 4차 최적화 스위치, 기본 `off` → 실제 크기 시험 통과 뒤 1단계 CUDA 학습 기본 `on`. **2026-12-24 개정(사용자 확인 2026-12-24 K613)**: §6 `act` 선택 인자 `generator`·`lengths` 기록(코드 동작 그대로), 학습 구간 CUDA 그래프: 시작·재개·기울기 항 점검 update도 그래프로 기울기 계산. **2026-12-19 개정 2(K588 범위, 코디네이터 지시 2026-12-19)**: 032-R37 `core.gru_form`(N0 "split"·N1 "dreamer"·N2 "x") 추가, ⑥ 선별 → 짧은 학습 순서와 선별 기준·켜는 칸과 대조 칸 기준선(K585·K587)·표본 섞기 칸 판정(K590), AC26 ②③, §2.5·§4. **2026-12-19 개정(사용자 확인 2026-12-19 K588, 사용자 결정 2026-12-18: 코어 정규화를 근본 대책으로)**: 032-R37 코어 정규화 설정 `[net] core.gru_norm`(GRU 게이트 사전활성 x·h 쪽 LayerNorm)·`core.inp_norm`(u LayerNorm), 기본 끔·끄면 비트 같음, 032-R5 비상 장치 `[train] mem_grad_clip`(g 끊는 경계에서 느린 기억 기울기 레인별 노름 자르기, 자르기 비율 학습 로그), AC22 ⑧, AC26, §1·§2.5·§4. 키 이름·LayerNorm 범위(게이트 3개 한 번에)·c 1e-3 포함 개정 전부 사용자 확인(K588), 근거 [조사](../report/investigation/2026_12_18_23_30_belief_lp_grad_explosion.md). **2026-12-05 개정(전면, 세계 모델 기반 새 구조)**: 새 인코더(유닛 4층×384·지도 CNN·scatter·gather·묶음 풀·SimNorm 1024), 빠른 기억 GRU 4096 + 느린 기억 transformer(128토큰·8 step 쓰기), 머리 입력 `[g, r]`, Delay 머리·전략 z·바깥 LSTM·`win_open`·옛 구조 스위치 삭제, 학습 critic 하나, 크기 숫자 상한 없음, 학습은 Windows CUDA 학습 호스트만·ROCm은 추론만, 중단 후 재개. 세계 모델 035, belief 036, 탐색 037과 경계. 2026-12-01까지의 개정 이력은 git 이전 판. **2026-12-16 개정(사용자 결정 2026-12-16)**: 032-R5 칸별 g 기울기 구간 경계 끊기(기본 끔, `belief_s` 칸만 16 step, 그 칸 update 445에서 재개), AC22 ⑦, R5·AC22 ③의 "구간 사이"를 "창 사이"로 바로잡음. 기본 끔·설정 이름 `[train] g_grad_cut`·지문 제외는 코디네이터 확정(2026-12-19), 칸 축 판정 제외는 코디네이터 기본안(미확정). **2026-12-15 개정 3(사용자 결정 2026-12-15)**: §6 2단계 학습(`train2`) CUDA 그래프 기본 켬(끄는 설정 유지), 2차 최적화 스위치 기본 끔 유지(측정 결과). 같이 켜는 개체 패딩 64는 코디네이터 기본안(미확정, 측정 조건과 같게). 단계 ② 최악 모양 GPU 메모리 TBD(단계 ② 준비 학습 전 측정). **2026-12-15 개정 2(사용자 확인 2026-12-15)**: 032-R31 ⑧ 부분별 LayerNorm 설정 `summary.part_norm`(기본 끔, 짧은 비교 구조 칸 전용, affine 없음·파라미터 0, concat 입력 그대로), §2.4, §4, AC21 ⑧, AMB-032-17 Resolved. **2026-12-15 개정(사용자 확인 2026-12-15, K551)**: 실제 step 기억 읽기 질문 입력 g 기울기 끊음(032-R32 ②, §2.5, AC22 ⑥, 근거 [조사](../report/investigation/2026_12_15_02_49_cmpbase_grad_overflow.md)), 상상 step 읽기도 같게(032-R32 ④)·끄는 설정 없음은 코디네이터 결정(K559, 사용자에게 보고), 순전파·설정 지문·체크포인트 그대로. **2026-12-14 개정(사용자 확인 2026-12-14)**: 032-R31 ⑤ SimNorm 앞 LayerNorm(TD-MPC2와 같음, 인코더 +2,048), AC21 ⑦. **2026-12-11 정정**: 저해상 줄기 CNN 예비 조건 삭제, AC8 기울기 시험 기준 TF32 끈 상태, 중립 묶음 질문 2·폭 128·d_map 512 확정, `[net]` `world`·`belief` 하위 표 추가)
- **Related**: [030](2026_10_15_22_24_030-observation.md), [031](2026_10_15_22_24_031-action-space.md), [033](2026_10_15_22_24_033-reward.md), [034](2026_10_15_22_24_034-action-table.md), 035 세계 모델, 036 belief, 037 탐색, [041](2026_10_15_22_24_041-imitation-learning.md), [042](2026_10_15_22_24_042-rl-training.md), [048](2026_12_05_08_06_048-six-frame-shard.md) 데이터 변환(2프레임 원본)·step 길이·shard 형식, [060](2026_10_15_22_24_060-infra.md), [061](2026_10_15_22_24_061-shared-storage.md)

## Purpose
정책·가치 네트워크의 인코더·코어·실제 step 정책 머리·학습 critic을 PyTorch로 정의. 학습은 Windows CUDA 학습 호스트, 추론은 Windows CUDA 학습 호스트와 Linux ROCm 추론 호스트. 입력 계약 [030](2026_10_15_22_24_030-observation.md), 액션 구조 [031](2026_10_15_22_24_031-action-space.md)·[034](2026_10_15_22_24_034-action-table.md).

## Scope & Non-goals
- 범위: 인코더(관측 → x, 머리용 유닛 토큰 E·지도 특징), 코어(빠른 기억 GRU + 느린 기억), 실제 step 정책 머리, 학습 critic, 추론 상태·체크포인트·최적화 원칙.
- 범위 밖:
  - 035 세계 모델: 세계 모델 머리·손실·펼침, 상상 step 머리 입출력·크기, 탐색 잎 가치(세계 모델 승·패·무 출력), 세계 모델 행동 입력의 "행동 모름" 벡터(인코더 직전 행동 입력의 "모름" 값은 032 §2.3), belief 표본 조건 입력, EMA 정답 인코더, 관측 요약 복원.
  - 036 belief: belief 정답·디코더·표본·품질 지표.
  - 037 탐색(MCTS).
  - 048: 변환·레이블·shard·학습 때 C++ feature 계산.
  - 손실 가중·학습 단계: 041·042(세계 모델·belief 손실은 035·036).

## 확정 사항
| 항목 | 결정 |
|---|---|
| 정책 구조 | 단일 end-to-end 정책(AMB-032-1). 실전 거시 결정은 탐색으로 고름(037) |
| 매치업 | 단일 공유 모델 + 상대 종족 임베딩(AMB-032-2) |
| 전략 조건 z | 없음(2026-12-04 재결정, AMB-032-3) |
| 시간 축 코어 | 빠른 기억 GRU(상태 4096) + 느린 기억 transformer(128토큰, 8 step마다 쓰기)(2026-12-04 재결정, AMB-032-4·6) |
| 관계 학습 | 유닛 transformer + 거리 bias |
| 크기 | 숫자 상한 없음(032-R2) |
| 수치 출처 | 이 spec에 없는 수치는 Checkpoint 4 값 승계, 새 항목은 짧은 탐색 뒤 사용자 확인 |

## 1. 전체 구조
```
entity_* ─► 임베딩 ─► Linear(→384) = E0 ─┬─► scatter Linear(384→32) → 칸 평균 [B,32,128,128]
                                        │
spatial[B,26,128,128] ⊕ scatter ─► 지도 CNN ─► S8[B,128,8,8], skips{64²,32²,16²}
                                        │
E0 + gather Linear(128→384)(S8[유닛 8×8 칸]) ─► 유닛 transformer 4층×384(거리 bias) ─► E[B,N,384]
E ─► 묶음 풀(아군·적·중립 학습 질문 어텐션) ⊕ log(1 + 묶음 토큰 수) ─► p
S8 ─► 지도 요약 Linear(8192→d_map) ─► m
scalar, scalar_cat ─► ScalarEncoder ─► c[B,512]
[p, m, c] ─► Linear(→1024) ─► LayerNorm ─► SimNorm ─► x_t[B,1024]
느린 기억 M(최대 128 × 1024) ─► 읽기(질문 g_{t−1}) ─► r_t[B,1024]
[x_t; r_t] ─► Linear(2048→1024) (─► LayerNorm, inp_norm) = u_t ─► GRU(→4096, 게이트 사전활성 LayerNorm, gru_norm) ─► g_t
8 step마다: Linear(4096→1024)(g) ─► M에 쓰기(FIFO, 새 토큰만 계산)
s_t = [g_t, r_t](5120) ─► s'_t = s_t + Linear(u_t)(core_skip) ─► 정책 머리(자기회귀): 1 ActionType ─► 2 Queued ─► 3 Selected(≤12) ─► 4 TargetUnit | 5 Location(128², S8·skip)
                                       └─► critic(학습 전용, ⊕ privileged 383)
s_t ─► 세계 모델·belief·상상 step 머리(035·036)
```

## 2. 모듈 상세

### 2.1 유닛 인코더
- 입력: `Emb(234,64)[unit_type] ⊕ Emb(3,8)[owner] ⊕ Emb(190,32)[order] ⊕ Emb(A,16)[last_action] ⊕ entity_cont(F_c, 030 §1·§2)` → `Linear(→384)` = E0. `last_action`은 "모름" 값 허용(§2.3).
- 지도 gather: `E0 += Linear(128→384)(S8[:, :, 유닛 8×8 칸])`. 유닛 8×8 칸 = `entity_cell`의 128² 좌표 ÷ 16.
- Transformer: 4층, d 384, 12 head(head 차원 32), FFN 4배(1536), pre-LayerNorm, GELU, dropout `entity.dropout`(BC·세계 모델 학습 0.1, RL 0, Checkpoint 4 승계), padding key 마스크.
- 거리 bias: 층마다 attention logit에 `bias[l, h, bucket(i,j)]`. bucket = (같은 소유자 2) × (픽셀 거리 log bucket 16) = 32. 표 4층 × 12 head × 32. 직접 작성 커널(`attn_bias`, 032-R13).
- 출력: `E[B,N,384]`(선택·대상 머리, `bypass`, 묶음 풀).

### 2.2 지도 인코더
- scatter: `Linear(384→32)(E0)`(gather 전)를 `entity_cell`에 scatter-add, 칸별 개수로 나눔 → [B,32,128,128].
- stem: concat(spatial, scatter) → `Conv3x3(58→32)` @128².
- 다운샘플: 128²→64²(64ch) → 32²(64ch) → 16²(128ch) → 8²(128ch). 64²·32²·16² 출력은 skip(위치 머리).
- bottleneck: ResBlock×2 @8²×128 → `S8`.
- 블록 형태: Checkpoint 3 형태(032-R22).
- 학습 메모리 부족은 모델 불변 방법(나눠 재계산·작은 형식 공급 등, 032-R19)으로만. 저해상 줄기 CNN 없음.
- 출력: `S8`(gather·지도 요약·위치 머리), skip(위치 머리).

### 2.3 스칼라 인코더
- 연속값: `MLP(F_s → 512 → 512)`(ReLU). F_s는 030 §4 폭.
- 범주: enemy_race `Emb(4,32)`, map_family `Emb(M,16)`, start_loc `Emb(8,8)`.
- 출력: concat → `Linear(→512)` = `c`. `c`는 ActionType GLU 게이트 문맥으로도 씀.
- 전략 조건 z 입력 없음.
- 직전 행동 입력(§2.1 `last_action`, 030 §4 직전 액션)은 학습되는 "모름" 값 허용(Iron 출처 step 등, 030·035).

### 2.4 관측 요약 x
- 묶음 풀: 아군·적·중립 묶음마다 학습 질문 벡터의 masked attention(대상은 `entity_mask` 안 그 묶음 토큰, 빈 묶음은 0) + 개수 항 `log(1 + 묶음 토큰 수)`. 아군·적 묶음 질문 4개, 아군·적 묶음 풀 출력 합 512(Checkpoint 4 승계). 중립 묶음 질문 2개, 출력 폭 128.
- 지도 요약: `S8` 펼침(8192) → `Linear(8192→d_map)`. d_map 512.
- 결합: `[묶음 풀, 지도 요약, c] → Linear(→1024) → LayerNorm → SimNorm` = x. SimNorm = 8칸 묶음마다 softmax. LayerNorm(1024, 학습 scale·bias, eps 1e-5) = TD-MPC2 `NormedLinear`와 같은 순서(사용자 확인 2026-12-14): 로짓이 커져 묶음이 one-hot으로 포화하는 것 방지. 파라미터 +2,048.
- 부분별 정규화 설정 `summary.part_norm`(032-R31 ⑧, 기본 끔, 짧은 비교 구조 칸 전용): 켜면 `[LN(묶음 풀), LN(지도 요약), LN(c)] → Linear(→1024) → LayerNorm → SimNorm`, 부분 LN은 affine 없음(파라미터 0). 학습 뒤 지도 요약·`c` 몫이 커져(기제 추정) 묶음 풀의 개수 정보가 x에서 거의 안 읽힘(cmp-base ckpt-1221 탐침: 보이는 적 수 R² 묶음 풀 0.85, x 0.04), 학습 안 한 가상 실험에서 부분별 LN으로 0.65(판 단위 분할), 근거 [조사](../report/investigation/2026_12_15_14_46_encoder_part_info.md).
- x는 그 step 관측만의 함수. 코어 상태·느린 기억·이전 step 출력을 입력으로 받지 않음.
- 스칼라 토큰(`ctx_token`) 없음.
- 세계 모델 정답용 EMA 사본·정답 계산 dropout 끔·관측 요약 복원 손실은 035.

### 2.5 코어
- 상태(판마다): 빠른 기억 `g[B,4096]`, 느린 기억(토큰 최대 128, 토큰별·층별 입력 층마다 최대 128 × 1024), 결정 카운터 `n`, 유효 토큰 수.
- step t(결정 1회):
  1. 읽기: `r_t` = 질문 `Linear(4096→1024)(g_{t−1})`로 느린 기억 토큰에 교차 어텐션 1회(16 head). 질문 입력 `g_{t−1}`로는 기울기를 보내지 않음(질문 가중치·기억 k·v·읽은 내용으로는 흐름, 사용자 확인 2026-12-15, 근거: 이 경로 증폭으로 1,024 step 역전파 기울기가 f32를 넘음 [조사](../report/investigation/2026_12_15_02_49_cmpbase_grad_overflow.md)). 상상 step 읽기도 같음(코디네이터 결정 2026-12-15, K559).
  2. 코어 입력: `u_t = Linear(2048→1024)([x_t; r_t])`. `core.inp_norm` 켬이면 그 뒤 LayerNorm(1024)(032-R37).
  3. `g_t = GRU(u_t, g_{t−1})`(1층, 상태 4096). `core.gru_norm` 켬이면 `core.gru_form`에 따라 게이트 사전활성 LayerNorm(x·h 따로, x 쪽만, 또는 DreamerV3 GRU, 032-R37).
  4. 쓰기: 8 step마다 `Linear(4096→1024)(g_t)`를 새 토큰으로 씀.
  5. 출력: `s_t = [g_t, r_t]`(5120).
- 느린 기억 transformer: d_m 1024, 4층, 16 head(head 차원 64), FFN 4배(4096), 슬롯 위치 임베딩 128 × 1024(나이 기준).
  - 쓰기 FIFO: 128칸이 차면 가장 오래된 토큰을 밀어냄.
  - 인과: 새 토큰만 계산, 옛 토큰의 층별 입력은 그대로(밀어내기 뒤에도 다시 계산하지 않음).
  - 기억 쪽 기울기 끊기는 구간 경계에서만: 앞 펼침 구간에서 쓴 토큰·층별 입력은 상수, 구간(T 1,024) 안에서는 쓰기·읽기로 기울기가 흐름(읽기 질문 입력 g 제외, 위 1.).
- 리셋: 판 시작 때 g 0, 느린 기억 빈 칸, n 0.
- 상상 step: x 자리에 세계 모델 예측 x̂(035)를 넣어 같은 step 계산(읽기·GRU·8 step 쓰기 포함). 상상 운용·탐색 노드의 루트 느린 기억 공유는 035·037.
- 장기 정보(적 건물 기억, 관측된 적 최대 수, 정찰 기록)는 관측(030)에서도 명시적으로 유지.

### 2.6 실제 step 정책 머리
- 입력: `s'_t`(5120, 투영 없이 그대로), `E`, `S8`·skip, `c`. 머리 내부 폭 d_h·d_ar은 `[net] heads`(Checkpoint 4 값 승계). 토큰 폭 384와 머리 폭 차이는 머리 쪽 선형층.

| # | Head | 구조 | 출력 | `ar` 갱신 |
|---|---|---|---|---|
| 1 | ActionType | `Linear(5120→d_h)` → ResMLP×2 → GLU(gate=c) → `Linear(d_h→A)` | a | `ar = Linear(s'→d_ar) + Linear(onehot(a)→d_ar) + u` |
| 2 | Queued | `MLP(d_ar→64→2)`, `uses_queued=false`면 0 고정 | q | `ar += Emb(2,d_ar)[q]` |
| 3 | Selected | key=`Linear(E→64)`, END key 1개. query `GRUCell(64)`(초기값 `Linear(ar→64)`). 고른 유닛 마스크, `max_select` 도달 시 END만. 건물 규칙(034-R7). 최대 12 step | sel ⊆ N | `ar += Linear(64→d_ar)(mean key[sel])` |
| 4 | TargetUnit | `Linear(ar→64)` · key(`Linear(E→64)`, 3과 별도). 3에서 고른 유닛 제외(034-R9, §5) | u | 종료 |
| 5 | Location | `Linear(ar→16·8·8)` reshape ⊕ S8 → ConvT 업샘플 8²→16²→32²→64²→128²(skip concat) → `Conv1x1→1` | 128² logits | 종료 |

- Delay 머리 없음(지연 출력 삭제, 031).
- 4와 5는 `target` 종류에 따라 하나만([034](2026_10_15_22_24_034-action-table.md)). 마스크는 034 표로 GPU gather(§5).
- ActionType GLU: `x_a = ReLU(x_a) ⊙ σ(Linear(c))` 뒤 `Linear(d_h→A)`가 로짓.
- `core_skip`(032-R23): `s'_t = [g_t, r_t] + Linear(1024→5120)(u_t)`(0 초기화). 정책 머리·critic 입력은 `s'`, 세계 모델·belief 입력은 `[g, r]`.
- `bypass`(032-R21): 질문 `q = Linear([s', c, s_raw] → 256)`, K = `Linear(384→256)(E)`, V = `Linear(384→256)(E)`, 8 head × 32, 유닛 축 masked softmax(대상 `entity_mask` 안 전부, 빈 집합 0). 출력 `u = Linear([어텐션 출력, s_raw] → d_h)`, 가중치·bias 0 초기화, ActionType GLU 출력과 `ar`에 더함. `s_raw` = 030 §4의 시간 2, 자원 3(미네랄·가스·`supply_used`), 관측된 적 유닛 타입별 최대 동시 관측 수 전부(정규화 뒤 값).
- 상상 step 머리(`[g, r]`만 읽는 별도 정책 머리): 입출력·크기·학습은 035.
- 선택 상한 12기(031 AMB-031-7).

### 2.7 학습 critic
- 입력: 실제 step은 `s'`(5120) ⊕ privileged(010 `PrivilegedSummary`로 만든 383, 학습 전용). 상상 step은 privileged 자리에 세계 모델이 예측한 적 상태(035, 042).
- belief 표본 벡터는 critic 입력 아님(세계 모델만, 035).
- 구조: MLP. 층·폭은 `[net] critic`(어림 약 5M). 출력: 선형 회귀 값 하나(스칼라).
- 쓰임: 학습 전용(단계 ② 함께 학습, 상상 RL critic, 041·042). `act()`·추론 graph에 없음.
- 보상·목표: 033·041·042. 탐색 잎 가치는 별도 머리 없이 세계 모델 승·패·무 출력(035).
- privileged가 정책 머리로 가는 경로 없음(032-R11).

## 3. Requirements
| ID | 요구사항 |
|---|---|
| 032-R1 | **MUST** PyTorch(`python/uranium/model`). 모델 코드는 장치 무관, 실행 시 `torch.device`로 고름. 학습은 Windows CUDA 학습 호스트(CUDA 빌드)만. 추론은 Windows CUDA 학습 호스트와 Linux ROCm 추론 호스트(ROCm 빌드 `cuda` 장치). 기준 구현·단위 테스트 CPU. ROCm 역전파 경로는 요구하지 않음. 직접 작성 커널: 학습 전용 커널은 CUDA만(순수 PyTorch 기준 구현·gradcheck·끄는 설정 유지), 추론 경로 커널은 한 소스로 CUDA·HIP 빌드(기준 구현·끄는 설정 유지)(060-R1) |
| 032-R2 | **MUST** 모델 크기 숫자 상한 없음. 정한 펼침 길이 T(032-R5)로 Windows CUDA 학습 호스트에서 학습이 돌면 채택. 인코더 크기는 짧은 비교(4층×384 기준, 4층×512, 6층×512는 4층×512가 기준보다 나을 때만)로 확정, 거리 bias는 유지(bias 끔 칸 없음, 사용자 확인 2026-12-13), 결과는 사용자 확인: TBD(M9). 큰 칸이 메모리에 안 들어가면 재계산 구간을 8 step부터 줄여 맞추고 그 칸 시간은 따로 보고 |
| 032-R3 | **MUST** 헤드는 자기회귀. 학습은 teacher forcing(레이블 액션 주입), 추론은 샘플값 주입 |
| 032-R4 | **MUST** 모든 헤드에 마스크. 마스크된 logit `-1e9`. 샘플링 결과는 항상 마스크를 만족 |
| 032-R5 | **MUST** 코어 상태는 판 시작에 리셋(g 0, 느린 기억 빈 칸, 카운터 0). 학습 펼침 길이 T 1,024 step(한 창). 창 사이 g·느린 기억 상태를 이어 받고 기울기만 끊음. 배치 칸마다 판 하나를 순서대로(레인 4, 누적 없음, 041). step 실행과 시퀀스 실행 결과가 같음(허용 오차, 8 step 쓰기·FIFO 경계 포함). 창 안 g 기울기 구간 끊기: 칸별 설정으로 창 안 재계산 구간(041-R2) 경계마다 GRU 상태 g의 기울기만 끊을 수 있음. 느린 기억 기울기는 창 끝까지 유지, 순전파·손실 그대로, 끄면 이 설정이 없던 코드와 비트 같음(032-AC22 ⑦). 사용자 결정 2026-12-16: GRU 이전 상태 경로로 커진 기울기 폭발의 대책으로 채택, 터진 칸(지금 `belief_s`)에만 16 step 경계마다, `belief_s`는 update 445 체크포인트에서 이어 돌림(update 1~445 끔, 446부터 16), 근거 [조사](../report/investigation/2026_12_16_20_24_belief_s_grad_explosion.md). 코디네이터 확정(2026-12-19): 기본 끔(단계 ②는 `g_grad_cut` 16·`mem_grad_clip` 0.001로 켬, 사용자 결정 2026-12-31 K647, 041-R2), 설정 `[train] g_grad_cut`(0 = 끔, 값 = 끊는 간격 step, 실행 재계산 구간의 배수, 구간 8이면 16 = 두 구간마다), 설정 지문 제외(바꿔도 재개 허용, 041-R40). 코디네이터 기본안(미확정): 짧은 비교 칸 축 판정 제외. 느린 기억 기울기 자르기(사용자 확인 2026-12-19 K588, 사용자 결정 2026-12-18: 코어 정규화와 함께 켜는 비상 장치): g를 끊는 경계마다 앞 구간으로 넘기는 느린 기억 h 기울기를 레인별 L2 노름(토큰·층·채널 전부) c 이하로 줄임(방향 유지, c 이하인 레인은 그대로). 설정 `[train] mem_grad_clip`(0 = 끔, c > 0은 `g_grad_cut` 켬 필요, 설정 지문·칸 축 판정 제외, 끄면 이 설정이 없던 코드와 비트 같음). update마다 학습 로그 `mem_clip`(잘린 경계×레인 비율 `frac`, 최대 노름/c `max_ratio`, 경계×레인 수 `rows`). 근거: 재생에서 g 기울기 16 step 끊기로 못 막은 창(belief_l 389, belief_prepend 301·307)이 c 1e-4로 건너뛰기 노름 1e3(041-R3) 아래(14.3·49.8·5.73), 건강 창은 한 번도 안 걸림(base·belief_s, 여유 약 12배), [조사](../report/investigation/2026_12_18_23_30_belief_lp_grad_explosion.md). c 1e-3(사용자 확인 2026-12-19 K588, belief_prepend 건강 창 311 최대 1.35e-4의 약 7배, 터진 세 창도 문턱 아래 64.5·46.9·5.83), 정규화 켠 구조에서는 짧은 학습 로그로 다시 봄 |
| 032-R6 | **MUST** 체크포인트에 가중치(EMA 인코더 사본 035, 느린 critic(EMA) 사본 042 포함), `UraniumNetConfig`, feature 스키마 버전, action 스키마 버전([034](2026_10_15_22_24_034-action-table.md)), 정규화 통계. 형식 061-R10(가중치 safetensors). 로드는 두 버전이 현재와 같아야 함. 옛 구조 체크포인트(Checkpoint 1~4)는 로드하지 않음. 재개 항목은 032-R36 |
| 032-R7 | **MUST** 추론은 batch B개 게임 동시 처리. 엔티티는 배치 내 최대 N으로 동적 패딩 |
| 032-R8 | **MUST** 정밀도. Windows CUDA 학습 호스트: 학습·추론 bf16 혼합(행렬곱·conv bf16 autocast, 마스터 가중치·옵티마이저 상태·손실·log-softmax·softmax 누적·critic 출력 f32, 손실 스케일링 없음, 수치 문제 모듈만 f32로 되돌리고 기록). Linux ROCm 추론 호스트: 추론 f32. 체크포인트는 f32 가중치. 정밀도는 `meta.json`·`devices.jsonl`(061-R15)에 기록. GPU 계산은 비결정적일 수 있음(032-R19). 비트 단위 재현은 CPU에서만 판정(061-AC1) |
| 032-R9 | **MUST** `act()`는 헤드 5개의 샘플링을 한 번의 GPU forward 안에서(Gumbel-max), CPU 왕복 없음. 탐색(037)은 `act()` 밖 |
| 032-R10 | **MUST** joint log-prob와 엔트로피는 `action_table`상 사용된 헤드만 합산 |
| 032-R11 | **MUST** privileged는 학습 중에만: critic 입력(032-R34), 세계 모델 조건 입력(학습 때 privileged 정답, 실전은 belief 표본, 035), 세계 모델 정답(privileged 변화, 035), belief 정답(036). 인코더·코어·정책 머리의 입력이 되지 않음. `act()` 시그니처는 privileged를 받지 않음. 추론 입력은 자기 시야 그대로(010-R5, 030-R2). 학습 신호로 가중치에 영향을 주는 것은 허용 |
| 032-R12 | **MUST** Selected 머리 BC 레이블은 정규 순서(entity index 오름차순) 시퀀스 + END |
| 032-R13 | **MUST** 거리 bias의 유닛 인코더 역전파 시간은 정방향의 5배 이내(Windows CUDA 학습 호스트). 구현 방식 자유(gather, one-hot matmul, bucket별 사전 합산, attention과 bias를 합친 직접 작성 커널). 직접 작성 커널 `attn_bias`는 CUDA 학습·추론 + HIP 추론(HIP 역전파 없음). 결과는 같은 수식(float 반올림·GPU atomic 순서 차이만, 032-R19) |
| 032-R14 | **MUST** 추론(C++ 배치 묶기 층 슬롯, 001-R6)은 세션마다 고정 슬롯. 추론 서버의 Python 추론 루프가 코어 상태(g, 느린 기억 토큰별·층별 입력, 카운터, 유효 토큰 수)를 GPU `[capacity, …]` 텐서에 보관. 소켓·배치 묶기는 C++. C++ 배치 묶기 층(001-R6)은 슬롯 열림·닫힘을 배치와 함께 알림. 요청이 모인 행만 `select_rows`로 꺼내 `act`, `scatter_rows`로 되돌림. 세션 시작 때 슬롯 리셋(032-R5). 배치 결과 = 세션별 결과(허용 오차), 세션 사이 상태 섞임 없음 |
| 032-R15 | **MUST** `act()` 샘플링 모드: 확률적(temp 1), 결정론적(temp 0 = 헤드마다 argmax). 평가 모드 규칙은 050-R1. `ActOutput`은 joint log-prob과 헤드별 log-prob [B,5]. RL actor는 behaviour log-prob로 기록(042) |
| 032-R16 | **MUST** 추론 서버 가중치 교체(실행 중, 다음 배치부터 적용, 응답마다 정책 버전). 세션은 자기 슬롯 코어 상태를 host 데이터로 읽고 되살림(상태 되살리기 요청, 051-R4). 한 작업 안 처리 순서: 리셋 → 되살리기 → 상태 읽기 → act. 모양이 다르면 오류. host 내보내기는 g, 느린 기억 토큰별·층별 입력, 카운터, 유효 마스크. 가중치 교체·되살리기 때 각 층 K/V는 저장된 층별 입력에서 새 가중치로 다시 계산(층별 입력은 그대로, 캐시 유무와 출력 같음, 허용 오차). CPU에서 `state()` → `set_state()` → `state()` 왕복과 그 뒤 `act` 출력 비트 일치 |
| 032-R17 | (삭제 2026-12-05: 코어를 GRU + 느린 기억으로 확정, LSTM·GTrXL 비교 없음) |
| 032-R18 | (삭제 2026-12-05: `win_open` 항복 머리 제거, 진 판은 끝까지 둠) |
| 032-R19 | **MUST** 최적화 원칙. ① 모델 동작 불변, 같은 수식의 빠른 구현만: 커널 융합·직접 작성 커널, gather, CUDA/HIP graph 캡처, torch.compile, 느린 기억 K/V 캐시(032-R16), 레인 그룹 재구성, 메모리 재계산(인코더 + belief 재계산, 16 step 구간) 등. ② 결과 차이는 float 반올림, bf16 혼합(032-R8), GPU atomic 순서, dropout 난수열 배치 차이까지만. ③ 모델 구조·머리 방식(Selected 순차 선택 포함)·관측 해상도·거리 bias·dropout 비율·손실·하이퍼파라미터·추론 저정밀도(FP8·INT8)는 원칙 밖, 바꾸려면 사용자 결정. ④ 학습 설정은 Windows CUDA 학습 호스트 메모리에서 최악 모양(T 1,024·최대 N)으로 학습돼야 채택. 추론 메모리는 060-R3. ⑤ 채택 전 AC1·AC8, 짧은 학습 loss 곡선(기준과 잡음 범위 안), 속도·메모리 측정을 리포트에. ⑥ BC·세계 모델·belief 학습, RL·상상 RL learner(042) 모두 같은 원칙. ⑦ 학습 시간은 이 원칙 안에서 할 수 있는 최대로 줄임(학습 시간 상한 없음) |
| 032-R20 | (삭제 2026-12-05: 옛 구조 변형 스위치 비교 종료, 새 구조로 대체) |
| 032-R21 | **MUST** 머리 우회로 `bypass`(고정 구조, §2.6). ① ActionType 머리가 질문 `[s', c, s_raw]`로 E에 교차 어텐션, 0 초기화 출력 투영(입력 `[어텐션 출력, s_raw]`) 결과를 GLU 출력과 `ar`에 더함. ② 학습 전 출력 투영 출력은 0. ③ 빈 엔티티 집합에서 교차 어텐션 출력 0, CUDA graph 캡처에서 재컴파일 없음. ④ d_b 256·8 head × 32, `s_raw` = 시간 2·자원 3·관측된 적 유닛 타입별 최대 동시 관측 수 전부 |
| 032-R22 | **MUST** 지도 CNN 블록은 Checkpoint 3 형태로 고정(스위치 없음). ① stem `ReLU(GN(Conv))`, 다운샘플 `ReLU(GN(Conv stride2))`, ResBlock `x + Conv(ReLU(GN(Conv(ReLU(GN(x))))))`, 다운샘플 conv 바로 뒤 블록 `x + Conv(ReLU(GN(Conv(x))))`. ② 채널 C인 층은 `GroupNorm(C / 16, C)`(그룹당 16채널, affine, eps 1e-5, scale 1·bias 0 초기화). ③ 블록 끝 ReLU 없음. |
| 032-R23 | **MUST** 코어 skip `core_skip`(고정 구조, §2.6). `s' = [g, r] + Linear(1024→5120)(u_t)`, 0 초기화. 정책 머리·critic 입력은 `s'`, 세계 모델·belief 입력은 `[g, r]` |
| 032-R24 | (삭제 2026-12-05: `aux_priv`·`aux_jepa` 삭제, 세계 모델 손실(035)·belief 손실(036)이 대신) |
| 032-R25 | (삭제 2026-12-05: 옛 구조 진단. 죽은 채널 통계 대상 `s_pool` 없음, pre-activation에서 음수는 정상) |
| 032-R26 | (삭제 2026-12-05: GroupNorm 스위치, 032-R22에 합침) |
| 032-R27 | (삭제 2026-12-05: 끝 ReLU 스위치, 032-R22에 합침) |
| 032-R28 | **MUST** `[net]` 크기 표. ① 학습 설정 TOML `[net]`의 하위 표 `entity`·`spatial`·`scalar`·`summary`·`core`·`memory`·`heads`·`critic`이 `UraniumNetConfig`의 같은 이름 절 값을, `world`·`belief`가 세계 모델(035 Interfaces: `hidden`·`recon_hidden`)·belief(036 Interfaces: `size`·`tokens`·`cond`) 크기 설정 값을 정함. 없는 표·키는 코드 기본값(이 spec 값). ② 엄격 파서: 모르는 하위 표·키, 타입 오류, 0 이하 정수(목록 원소 포함), [0, 1) 밖 `entity.dropout`, 정한 값 밖 문자열(`belief.size`·`tokens`·`cond`)은 시작 오류. `input`(관측 크기, 030)은 받지 않음. ③ 새 run은 `[net]` 크기로 만듦. `--init`·`--resume`·run 재개에서 체크포인트 meta(061-R10) 크기와 다르면 오류. 예외(사용자 확인 2027-01-01 K667): 단계 ②의 `--init`에서만, 1단계 체크포인트와 `heads.imagine_hidden`만 다르면 상상 머리만 새로 초기화(`train.seed`). 1단계에서 학습되지 않은 머리일 때만: 체크포인트 optimizer의 파라미터 목록에 머리가 있고 상태가 없음을 확인, 아니면 시작 오류. 나머지 이름·모양은 엄격히 대조. `entity.dropout`은 크기가 아님: `[net]`이 주고 체크포인트 값과 다르면 시작 오류, 안 주면 체크포인트 값. ④ 추론 서버·RL·평가는 체크포인트 meta에서 크기를 읽음. RL 설정에 `[net]`이 있으면 시작 오류. ⑤ 설정 지문(041-R10)에 넣지 않고 크기 일치는 ③으로 지킴 |
| 032-R29 | (삭제 2026-12-05: 패치 공간 경로 삭제, 지도 인코더는 CNN) |
| 032-R30 | (삭제 2026-12-05: GTrXL 기억 늘려 받기 삭제, 코어 교체) |
| 032-R31 | **MUST** 인코더(§2.1~§2.4). ① 유닛 transformer 4층×384·12 head(head 차원 32)·거리 bias(소유 같음 2 × log 거리 16). ② 지도 CNN(32 → 64·64·128·128, 128² → 8², 블록 형태 032-R22), 위치 머리 skip. 학습 메모리 부족은 모델 불변 방법(032-R19)으로만. ③ 결합: 유닛 임베딩 scatter → 지도 CNN → `S8` gather(유닛 8×8 칸)를 유닛 입력에 더함 → 유닛 transformer. ④ 스칼라 `MLP(F_s→512→512)` + 범주 임베딩. 직전 행동 입력은 학습되는 "모름" 값 허용. ⑤ 요약: 아군·적·중립 묶음별 학습 질문 어텐션 풀 + `log(1 + 토큰 수)` + 지도 요약 + `c` → `Linear(→1024)` → LayerNorm(학습 scale·bias) → SimNorm(8칸 묶음 softmax) = x(TD-MPC2와 같음, 사용자 확인 2026-12-14). ⑥ x는 그 step 관측만의 함수(코어·느린 기억 되먹임 없음). ⑦ 출력: x(1024), 유닛 토큰 E, 지도 특징(`S8`·skip). 인코더 출력 중 잠재 예측 대상은 x만(035). ⑧ 부분별 정규화 설정(짧은 비교 구조 칸 전용, 사용자 결정 2026-12-15): `[net] summary.part_norm`(bool, 기본 `false`, 키 이름은 코디네이터 기본값). 끔 = ⑤ 그대로(파라미터·state_dict 키·출력 비트 같음, 키를 안 준 설정의 설정 지문 그대로). 켬 = concat에 들어가는 세 텐서 그대로(묶음 풀 643 = 아군·적 풀 512 + 중립 128 + 개수 항 3을 한 덩어리, 지도 요약 = `Linear(8192→512)` 출력, `c` 512 = ReLU 뒤, 자리는 사용자 결정 2026-12-15)마다 따로 LayerNorm(affine 없음(사용자 결정 2026-12-15), eps 1e-5 = ⑤와 같음) → concat → ⑤의 `Linear(→1024)` → LayerNorm → SimNorm. 새 파라미터 없음(scale·bias는 뒤 `Linear`가 흡수), 켬/끔의 state_dict 키 같음. EMA 인코더 사본(035)도 같은 계산. 켬/끔은 체크포인트 meta `net_config`에 남고, 다른 값의 체크포인트로 `--init`·`--resume`·run 재개는 meta 대조로 시작 오류(032-R28 ③과 같은 규칙, 가중치 모양으로는 못 가림), 추론·평가·관문 도구는 meta에서 읽음(032-R28 ④). 본 학습(단계 ①) 기본값은 바꾸지 않음, 채택은 짧은 비교 판정 뒤 사용자 결정 |
| 032-R32 | **MUST** 코어(§2.5). ① 빠른 기억 GRU 1층, 상태 4096, 입력 `Linear(2048→1024)([x_t; r_t])`. ② 느린 기억 transformer: 토큰 1024·4층·16 head(head 차원 64)·FFN 4배·슬롯 위치 임베딩 128 × 1024(나이 기준), 128토큰, 8 step마다 g로 한 토큰 쓰기, FIFO + 새 토큰만 계산(토큰별·층별 입력 저장). 읽기는 직전 g 질문 교차 어텐션 1회, 질문 입력 g로는 기울기 끊음(질문 `Linear` 가중치는 학습, 사용자 확인 2026-12-15). 기억 쪽 기울기 끊기는 구간 경계에서만. ③ 출력 `s_t = [g_t, r_t]`. ④ 상상 step은 x 자리에 세계 모델 예측 x̂를 넣어 같은 계산(8 step마다 상상 g로 쓰기, 읽기 질문 입력 기울기 끊음 포함, 코디네이터 결정 2026-12-15 K559) |
| 032-R33 | **MUST** 실제 step 정책 머리(§2.6). ① 입력 `s'_t`(5120)를 투영 없이 그대로. 유닛 토큰 폭 차이는 머리 쪽 선형층. ② 머리 5개(ActionType·Queued·Selected·TargetUnit·Location), Delay 머리 없음. ③ `core_skip`·`bypass` 유지. ④ 상상 step용 `[g, r]`만 읽는 머리는 따로 두고 입출력·크기는 035 |
| 032-R34 | **MUST** 학습 critic(§2.7). ① 입력 `s'` ⊕ privileged 383(상상 step은 privileged 자리에 세계 모델이 예측한 적 상태, 042), MLP(어림 약 5M). belief 표본 벡터는 입력 아님. 출력: 선형 회귀 값 하나(스칼라). ② 학습 전용, `act()`·추론 graph에 없음. ③ 탐색 잎 가치는 별도 머리 없이 세계 모델 승·패·무 출력 P(승) − P(패)(035). ④ 항복 판단 머리 없음 |
| 032-R35 | **MUST** 경계. 032는 인코더·코어·정책 머리·critic. 세계 모델 머리·손실·펼침·상상 step 머리·"행동 모름" 입력·표본 조건·EMA 정답 인코더·관측 요약 복원은 035, belief 정답·디코더·표본·품질 지표는 036, 탐색은 037. 032가 내보내는 것: x(정답·상상 입력), `[g, r]`(세계 모델·belief 입력), E·지도 특징(세계 모델 첫 step 행동 벡터), 코어 step 함수(상상 step용, 032-R32 ④) |
| 032-R36 | **MUST** 중단 후 재개. ① 학습(단계 ①~⑤·짧은 비교) 체크포인트에 모델·옵티마이저·EMA 인코더·느린 critic(EMA) 사본·학습률 일정 위치·데이터 로더 위치(셔플 순서 포함)·난수 상태·레인별 이어받는 g·느린 기억 상태. ② 이어서 학습하면 같은 지점에서 끊지 않은 학습과 같은 손실 곡선·같은 가중치: CPU 비트 일치(032-AC25), GPU는 032-R19 범위. 저장 형식·위치는 061 |
| 032-R37 | **MUST** 코어 정규화 설정(사용자 확인 2026-12-19 K588, 사용자 결정 2026-12-18). ① `[net] core.gru_norm`(bool, 기본 `false`): 켜면 빠른 기억 GRU의 게이트 사전활성 `W_x u + b_x`와 `W_h g + b_h`(각 3 × hidden, r·z·후보 게이트를 한 번에)에 따로 LayerNorm(학습 scale·bias, eps 1e-5) 뒤 게이트 계산(Ba 등 LayerNorm RNN 형태). `[net] core.gru_form`(기본 `"split"`, `gru_norm` 켬일 때만 다른 값 허용, K588 범위 안 코디네이터 지시 2026-12-19)으로 형태 고름: `"split"`(N0) = 위 x·h 쪽 따로 LayerNorm, `"x"`(N2) = x 쪽 `W_x u + b_x`만 LayerNorm·h 쪽 정규화 없음, `"dreamer"`(N1) = DreamerV3 GRU(2023 공개 구현과 같은 식): `p = LayerNorm(W [g; u])`(편향 없는 Linear 하나, LayerNorm eps 1e-3·학습 scale·bias), p를 reset·cand·update 순으로 나눠 `r = σ(reset)`, `c = tanh(r ⊙ cand)`, `k = σ(update − 1)`, `g_t = k ⊙ c + (1 − k) ⊙ g_{t−1}`(가중치 초기화는 이 저장소 기본 Linear 초기화, DreamerV3 원 초기화와 다름). 정책 머리 Selected 질문 GRU에는 없음. ② `[net] core.inp_norm`(bool, 기본 `false`): 켜면 `u_t = LayerNorm(Linear([x_t; r_t]))`(1024, 학습 scale·bias, eps 1e-5), GRU·`core_skip`·상상 step 모두 이 u. ③ 끔 = 지금 구조(파라미터 이름·모양·수, 출력·학습 결과 비트 같음, 키를 안 준 설정의 설정 지문 그대로). `gru_form` 키를 안 준 설정 = `"split"`(이전 체크포인트 meta도 같음). ④ 켬/끔·`gru_form`은 체크포인트 meta `net_config`에 남고 다른 값으로 `--init`·`--resume`·재개는 시작 오류(032-R28 ③과 같은 규칙), 추론·평가는 meta에서 읽음. ⑤ 근거: 기울기 폭발 칸에서 GRU가 포화 고정점에서 풀리면 역전파가 step마다 1.09~1.57배 커지고 게이트 사전활성 크기가 칸·시기마다 크게 다름(포화 영역 z 사전활성 중앙값 base 1222 14.3, 초기 창 2.8~4.9), 기억 읽기 r이 정규화 없이 GRU 입력으로 들어감, [조사](../report/investigation/2026_12_18_23_30_belief_lp_grad_explosion.md). ⑥ 선별 → 짧은 학습 → 통과 뒤 남은 칸에 켬(K588). N0 짧은 학습(`config/compare/belief_l_corenorm.toml`)은 update 185부터 폭발(구간 안 증폭, GRU 야코비안 최대 특이값 2~3.6, z ≈ 0.5로 포화 없음, [조사](../report/investigation/2026_12_18_23_30_belief_lp_grad_explosion.md) 6.1절). 선별: N1(`belief_l_corenorm_n1.toml`)·N2(`belief_l_corenorm_n2.toml`)를 belief_l 설정·같은 seed로 update 0~200, 25 update마다 체크포인트 다음 실제 데이터 창 하나를 CPU f32로 재생해 GRU 야코비안 최대 특이값·포화 비율·게이트 열림 기록(조사 작업 스크립트, 결과·위치는 [조사](../report/investigation/2026_12_18_23_30_belief_lp_grad_explosion.md)), 학습 로그의 노름·건너뛰기와 함께 봄. 야코비안이 정규화 없는 건강 창 수준(1.0~1.1)에 가장 가까운 변형을 고름. 두 변형 모두 200 전에 폭발(건너뛰기)하면 고르지 않고 보고 뒤 멈춤. 고른 변형으로 짧은 학습(update 0~700, 칸별 첫 폭발 구간 300~566 = belief_l 300, belief_prepend 301, belief_s 440, belief_cross5 566)이 통과하면 남은 칸 설정에 그 변형(`gru_norm`·`gru_form`)·`inp_norm`·`[train] mem_grad_clip` 켬. 선별 run을 같은 설정으로 이어 700까지 돌린 것은 0부터 돌린 것과 같음(재개 비트 같음, AC25). 통과 기준: update 0~700 건너뛰기 0, 자르기 전 노름 최대 1e3 미만, 손실이 원래 belief_l update 0~299보다 나쁘지 않음. 통과 못 하면 결과 보고 뒤 멈춤. 켜는 칸(코디네이터 지시 2026-12-19, K585·K587): 대조 칸 `base_corenorm`(base 설정·같은 seed + 정규화, `[train]` `g_grad_cut` 16·`mem_grad_clip` 0.001, 띄우는 때는 코디네이터 지시), `mix50`, 조건부 `mix25`(mix50이 정답 조건을 절반 허용 넘게 나쁘게 할 때, K590)·`belief_prepend`(`belief_cross5` 기각 때 처음부터). 이 칸들의 판정 기준선은 옛 base가 아니라 `base_corenorm`(`cells.toml` `ref`). 코어 정규화 키(`core.gru_norm`·`gru_form`·`inp_norm`)는 `g_grad_cut`·`mem_grad_clip`처럼 칸 축 판정에서 빼되, 기준선과 다르면 `compare check` 오류(ref 칸은 `g_grad_cut`·`mem_grad_clip`도 같아야 함). 조합 칸(대조 칸이 있을 때): `base_corenorm` 설정 위에 승자들의 축 변경만(각자 기준선 대비, 판정 제외 키 뺌) 얹고 `base_corenorm`과 비교 — 승자의 ref가 base든 `base_corenorm`이든 같음. 옛 base 대비로 채택된 승자(`belief_cross5`·`enc_partnorm` 등)가 정규화 모델에서도 이득인지는 이 조합 칸 판정에서 함께 확인. 표본 섞기 칸 판정(K590): 주 지표 = 같은 체크포인트 안 '표본 조건 − 정답 조건 명시 정답 손실' 차, 이 차가 대조 칸 `base_corenorm`의 같은 차보다 잡음 폭을 넘게 작음(두 차의 차를 판 단위 짝 부트스트랩 구간으로, 표본 조건처럼 부트스트랩만) + 정답 조건 주 지표(명시 정답 손실·belief NLL) 각각 나빠지는 폭(대조 칸 대비 값) ≤ 표본 조건 명시 정답 손실 개선 폭(대조 칸 대비 줄어든 값)의 절반. mix25는 mix50이 절반 허용을 넘겨 정답 조건을 나쁘게 할 때(또는 중간 멈춤). 짧은 칸 결과는 하한으로 읽음(판정 표 note). 사용자 결정 K590(2026-12-19). 표본 조건 개선이 없으면(개선 ≤ 0) 허용 0 → 정답 조건이 조금이라도(잡음 폭 안이어도) 나빠지면 절반 허용 넘음으로 보고 mix25를 띄움(확정: K590 "허용 = 표본 개선의 절반"과 사용자 확인 12-14 K532 "mix50이 정답 조건 주 지표를 나쁘게 할 때 mix25"에서 바로 따라 나옴, 나빠지는 폭은 K590대로 잡음 없이 값으로). 재현 잡음 폭은 옛 `base`·`base_rt` 값을 그대로 씀 — 정규화 모델의 잡음 폭은 아직 안 잼(한계). `belief_prepend` 재실행은 새 run·결과 폴더(옛 폭발 run 결과는 옮긴 뒤). 안 돌리는 칸(`enc6x512`·`w_recon01`·`w_recon1`)은 기존 조건 그대로, `w_belief2`는 `when = "dropped"`(칸 정의·이유 K586 남김, 남은 칸·조합 대기에서 빠짐, 표에 '뺌(K586)') |

## 4. 파라미터 예산 (어림)
| 부품 | 어림(M) |
|---|---|
| 인코더 | 19.7 |
| EMA 인코더 사본(학습 안 함, 035) | 19.7 |
| GRU | 62.9 |
| 코어 입력 투영 `[x; r] → 1024` | 2.1 |
| 느린 기억(쓰기·위치·4층·읽기) | 62.1 |
| 실제 step 정책 머리 | 12.0 |
| 학습 critic | 5.3 |
| 느린 critic(EMA) 사본(학습 안 함, 042) | 5.3 |

- 어림은 머리 입력 4096 가정의 값(머리 입력 5120 반영 전). SimNorm 앞 LayerNorm(2026-12-14)은 인코더·EMA 사본 각 +2,048, 어림 값 그대로. 부분별 정규화 켬(032-R31 ⑧)은 affine 없음이라 파라미터 변화 0. 코어 정규화 켬(032-R37)은 코어 입력 +2,048, GRU는 `gru_form` "split" +49,152·"x" +24,576·"dreamer" +0(편향 2개 대신 LayerNorm scale·bias). 인코더 크기 확정(032-R2) 뒤 다시 계산: TBD(M9).
- 세계 모델·belief·상상 step 머리 크기는 035·036.

## 5. 마스크 파이프라인
- CPU(feature 추출, 048)가 계산: `type_mask[B,A]`, `unit_cap[B,N,K]`, `loc_class_mask[B,L,128,128]`([030](2026_10_15_22_24_030-observation.md), [034](2026_10_15_22_24_034-action-table.md))
- GPU 상수: `action_table` 텐서 `select_cap[A]`, `target_cap[A]`, `loc_class[A]`, `max_select[A]`, `uses_*[A]`, `self_target[A]`(034-R9)
- GPU에서 헤드 진행 중 샘플된 a로 gather:
  - `sel_mask = gather(unit_cap, select_cap[a]) ∧ is_self ∧ entity_mask`. Selected step마다 고른 유닛·건물 규칙(034-R7) 추가. 건물 여부는 엔티티별 `is_building`(떠 있는 건물·벙커·터렛 포함)
  - `tgt_mask = gather(unit_cap, target_cap[a]) ∧ entity_mask ∧ ¬(sel ∧ ¬self_target[a])`. `sel`은 3번 머리가 이번 step에 고른 유닛 집합(샘플·teacher forcing 같음, 034-R9). 남는 대상이 없는 행은 원래 마스크, executor가 거부(031-R4)
  - `loc_mask = gather(loc_class_mask, loc_class[a])`

## 6. 학습·추론 인터페이스
```python
@dataclass
class UraniumNetConfig:
    ...

class UraniumNet(nn.Module):
    def encode(self, obs: ObsBatch) -> Encoded: ...
    def core_step(self, x: Tensor, s: State) -> tuple[Tensor, State]: ...
    def core_seq(self, x: Tensor, s0: State) -> tuple[Tensor, State]: ...
    def act(self, obs: ObsBatch, state: State, temp: float = 1.0, generator: torch.Generator | None = None, lengths=None) -> ActOutput: ...
    def forward_seq(self, obs: ObsBatch, labels: ActionBatch, s0: State, t: int) -> SeqOutput: ...
    def critic(self, s: Tensor, priv: PrivBatch) -> Tensor: ...
    def select_rows(s: State, rows: Tensor) -> State: ...
    def scatter_rows(s: State, rows: Tensor, sub: State) -> State: ...
    def state_to_host(s: State) -> HostState: ...
    def state_from_host(h: HostState) -> State: ...
```
- `encode`: x(1024)·E·지도 특징. `core_step`(추론·상상) / `core_seq`(학습 [B,T]) 출력은 `[g, r]`.
- `act`: 추론 1 step, 샘플링 GPU 안(Gumbel-max), temp 0 = argmax(032-R9·R15). joint log-prob, 헤드별 log-prob [B,5], 새 상태. critic·privileged 없음.
- `act` 선택 인자(기본 `None`, 2026-12-24 사용자 확인 K613):
  - `generator`: 헤드 5개 Gumbel 표본의 난수 생성기, 모델과 같은 장치. `None` = 그 장치의 기본 생성기. temp 0이면 난수를 뽑지 않아 영향 없음.
  - `lengths`: 행별 유닛 수(호스트 정수 배열 [B], 0~패딩 폭, 유효 유닛은 모두 각 행 앞쪽 그 수만큼의 칸 안). 유닛 transformer를 패딩 없이 계산하는 데만 씀(032-R19: 같은 수식, 반올림만 다름). 쓰는 조건: 평가 모드·기울기 없음·GPU·`URANIUM_ENTITY_PACK=on`·지원하는 모델 모양·3행 이상, 그 밖에는 무시. 조건이 맞는데 커널 빌드·로드가 실패하면 오류(060-R1). 추론 graph는 배열 대신 내부 상수 `pack.FULL`로 전체 폭 계산을 고름(위 조건에 더해 HIP 레인 32·f32·폭 384일 때, 1행부터. 아니면 패딩 포함 기준 구현).
- `forward_seq`: 학습 [B·T 행, b-major], teacher forcing, 헤드별 log-prob·entropy·분포.
- `ObsBatch`·`ActionBatch`·`PrivBatch`는 030 §1 레이아웃 텐서. 호스트 쪽 feature·collate(패딩 포함)는 C++(048), 미리 잡은 pinned 배치 버퍼에 직접 씀.
- 인코더·머리는 B×T를 펼쳐 병렬, 코어만 T를 따라 순차.
- BC: 머리별 CE × 사용 마스크(041). RL: 042. 세계 모델·belief 손실: 035·036.
- 1단계 학습(`train`) 최적화 스위치(032-R19 채택, 2026-12-13 코디네이터 결정 K485): CUDA에서 환경변수가 없으면 `URANIUM_TRAIN_COMPILE=default`·`URANIUM_FEED_HOST=on`, `off` = 기준 구현. 엔티티 attention 커널은 060-R1. 측정 [train_speed_opt1](../report/bench/2026_12_12_22_15_train_speed_opt1.md). 2차 최적화 스위치(K547): `URANIUM_TRAIN_PREFETCH`(다음 창 CPU 준비를 곁 스레드에서, 기본 `off`(12-15 측정: 효과 잡음 수준, 데이터 읽기 병목 때 재측정, [train_defaults_on](../report/bench/2026_12_15_19_17_train_defaults_on.md) 3절)), `URANIUM_TRAIN_EMA_GROUP`(EMA 목표 인코더 행을 개체 수별로 묶어 계산, 기본 `32`), `URANIUM_TRAIN_WGRAD_BATCH`(코어 순차 루프 Linear 가중치 기울기를 구간(레인 × 구간 step 행)마다 `dW = dYᵀX`·`db = ΣdY` 한 번으로, 같은 수식·합 순서·반올림 위치만 다름, 스위치 바꿔 재개 가능, 기본 `on`, 코디네이터 K596), `URANIUM_BELIEF_SELECT`(belief 출력층 열 모으기를 `index_select`로, 역전파가 패딩 열 정렬·직렬 누적 대신 더하기, 앞 값·기울기 값 같음, 스위치 바꿔 재개 가능, 기본 `on`), `URANIUM_TRAIN_COMPILE_ENCODER`(학습 구간 수동 재계산 경로의 인코더도 정적 모양 `torch.compile`, 개체 패딩 켬일 때만, EMA 목표 인코더·기울기 항 점검은 eager, 같은 수식·반올림 위치와 드롭아웃 난수 표본만 다름, 스위치 바꿔 재개 가능, 기본 `on`), `URANIUM_TRAIN_STATE_FORWARD`(학습 구간 수동 재계산 경로의 앞 계산은 인코더·코어 상태만, 손실·머리·belief 표본은 재계산에서 한 번만, 같은 수식·같은 난수, 스위치 바꿔 재개 가능, 기본 `on`), `URANIUM_TRAIN_COMPILE_EMA`(EMA 목표 인코더 묶음 경로도 정적 모양 `torch.compile`, 같은 수식·반올림 위치만 다름, 기본 `on`), `URANIUM_TRAIN_BF16_WEIGHTS`(구간 그래프가 쓰는 bf16 가중치 사본을 update마다 한 번만 만듦, 앞 계산 값 같음·구간 안에서 여러 번 쓰는 가중치의 기울기 합은 bf16, 사용자 결정 K608, 기본 `on`), `URANIUM_TRAIN_WGRAD_SEGMENTS`(코어·세계 모델 머리 Linear 가중치 기울기를 구간 여러 개마다 한 번, 같은 수식·합 순서·반올림 위치만 다름, 기본 `4`), `URANIUM_TRAIN_KEEP_LINEAR`(앞 계산의 코어 Linear 출력을 보관해 재계산에서 다시 씀, 값 같음, 기본 `on`), `URANIUM_TRAIN_ENTITY_SPLIT`(유닛 transformer를 개체 수 순 행 묶음 2·4개로, 묶음마다 자기 폭까지만 패딩, 같은 수식·같은 드롭아웃 마스크·반올림 위치만 다름, 기본 `2`), `URANIUM_TRAIN_COPY_AHEAD`(다음 구간 입력·상태를 복사 스트림에서 미리 올림, 값 같음, 기본 `on`), `URANIUM_ATTN_TC`(2026-12-22 중단 결정을 K607로 다시 재고 채택, 학습 엔티티 attention bf16 tensor core 커널, 060-R1 학습 전용, 확률·점수 기울기 bf16 두 조각 곱으로 fp32 커널과 거의 같은 값, 결정적, 기본 `on`), `URANIUM_BELIEF_TC`(belief 표본 생성 커널의 선형 곱을 bf16 tensor core로, 학습 전용, 난수 같음, 기본 `on`), 모두 스위치 바꿔 재개 가능. `URANIUM_TRAIN_COMPILE_EMA`부터 `URANIUM_BELIEF_TC`까지 추가 근거: 사용자 결정 2026-12-23 K606·K607(코디네이터 전달). `URANIUM_TRITON_BINARY_ONLY`(컴파일된 Triton 커널을 읽을 때 소스·중간 표현 텍스트를 메모리에 두지 않음, 계산 같음, 스위치 바꿔 재개 가능, CUDA 기본 `on`, 사용자 결정 K621), `URANIUM_TRAIN_SPLIT_FLOOR`(`URANIUM_TRAIN_ENTITY_SPLIT`의 좁은 행 묶음 폭을 최소 192로 올림, 전체 폭이 192보다 클 때만, 전체 폭·계산 경로 그대로, 구간 그래프 모양 수를 줄여 카드 메모리 절약, 같은 수식·같은 드롭아웃 마스크·반올림 위치만 다름, 스위치 바꿔 재개 가능, 기본 `192`, 사용자 결정 K607, 코디네이터 결정 K625), `URANIUM_BELIEF_LOOP`(belief 표본 커널, 060-R1)는 기본 `fused`. 2차부터 4차까지 스위치의 켬 기본값은 1단계 학습(`train`) CUDA만, 2단계(`train2`)는 끔(`URANIUM_BELIEF_LOOP`은 `torch`), ROCm·추론·관문 기본값은 그대로(사용자 결정 K632·K633, 2026-12-29). 필요한 스위치를 끄면 딸린 기본값도 끔([commands](../guide/commands.md)). 4차 최적화 스위치(사용자 확인 2026-12-28, 실제 크기 시험 통과 2026-12-29 [train_speed_opt4](../report/bench/2026_12_28_19_55_train_speed_opt4.md) 7절, 1단계 학습(`train`) CUDA 기본 켬이고 끄는 값은 남김, 2단계(`train2`)는 실제 크기로 재기 전까지 끔, ROCm·추론 기본값은 그대로, 같은 수식, 스위치 바꿔 재개 가능): `URANIUM_TRAIN_BELIEF_BATCH`(belief 표본을 구간 여러 개 묶음으로 한 번에, 같은 난수, 기본 `4`), `URANIUM_DROP_MASK`(인코더 드롭아웃 마스크 커널, 비트 같음, 060-R1 학습 전용, 기본 `fused`), `URANIUM_FEED_MAP`(지도 비트 펼치기 커널, 비트 같음, CUDA·HIP 한 소스, 기본 `fused`), `URANIUM_TRAIN_MAP_SUMMARY`(뒤집은 판의 지도 요약을 C++에서, 비트 같음, 기본 `host`), `URANIUM_TRAIN_POS_GATHER`(느린 기억 읽기의 상대 위치 색인 역전파 정렬 제거, 합 순서만 다름, 기본 `on`), `URANIUM_TRAIN_EMA_SPAN`(EMA 목표 인코더 행 묶음을 여러 구간에 걸쳐 정렬, 반올림 위치만 다름, 기본 `4`), `URANIUM_TRAIN_TERMS_ONCE`(기울기 항 점검을 앞 계산 한 번으로, 정의 같음, 기본 `off`: 첫 점검 GPU 시험과 실제 크기 점검이 끝나기 전에는 켜지 않음), `URANIUM_TRAIN_WRITE_ROWS`(느린 기억 쓰기에서 쓰는 행만 계산하는 커널, 060-R1 학습 전용, 기본 `on`). `URANIUM_TRAIN_WGRAD_SEGMENTS`에 `16` 추가(기본은 `4`, `16`은 카드 메모리 1.31 GiB 더 씀). `URANIUM_STEM_PAD`(첫 합성곱 입력 채널을 8의 배수로 0 채움)는 개편 때 지워진 구현을 되살림(기본 `on`). `URANIUM_LOC_ROWS`(2단계 학습(`train2`) BC 손실의 위치 헤드를 위치를 쓰는 행만 계산, 같은 수식·반올림 위치만 다름, 개편 때 빠진 연결을 되살림, 기본 `off` = 모든 행(기준 구현), 스위치 바꿔 재개 가능): `exact` = 쓰는 행만(구간 그래프 `off`에서만, 그래프를 켜면 시작 오류), `pow2` = 행 수를 2의 거듭제곱으로 올림. 구간 그래프에서는 BC 행 상한의 1/4(기본안(미확정)) 이상으로 올리고 상한 이상이면 모든 행이라, BC 행 상한 하나에 위치 모양 최대 3개. 기본 켬은 2단계 실제 크기에서 속도와 카드 메모리를 잰 뒤, 빨라지고 메모리 기준 안일 때만. `URANIUM_TRAIN_GRAPH_TRIM`(사용자 결정 K641, 동작은 K643. ① 컴파일한 EMA 목표 인코더가 시작·재개 뒤 처음 보는 모양(행 수 × 개체 폭, 앞부분·유닛 행 따로)을 계산한 묶음이 끝난 직후 Python 순환 참조 정리(`gc.collect`) 한 번, ② 새 모양이나 새 학습 구간 CUDA 그래프가 있던 update가 끝난 뒤 순환 참조 정리와 할당기의 빈 예약 반환 한 번, 둘 다 없는 update에서는 정리·반환 없음, 본 모양의 목록은 체크포인트에 안 넣음, 계산식·난수·순서 그대로, 학습 로그 `graph_trim`에 만든 그래프 수·새 모양과 첫 계산 시간·정리 시간·정리 전후 사용량·반환 전후 예약, 매 update `end_alloc_gib`에 끝난 뒤 사용량, 기본 `off` = 아무것도 안 함(기준 구현), 스위치 바꿔 재개 가능).
- 학습 구간 CUDA 그래프(032-R19, 041-R17): 1단계(`train`)·2단계(`train2`) 모두 CUDA에서 환경변수가 없으면 `URANIUM_TRAIN_GRAPH=on`·`URANIUM_TRAIN_PAD_ENTITIES=64`, `off` = 기준 구현(1단계 K515·K520 [train_cuda_graph](../report/bench/2026_12_13_19_05_train_cuda_graph.md), 2단계 그래프 켬은 사용자 결정 2026-12-15·패딩 64는 코디네이터 기본안(미확정, 측정 조건과 같게): update 33.4 → 17.6 s, [train_defaults_on](../report/bench/2026_12_15_19_17_train_defaults_on.md) 2절). 단계 ② 최악 모양(엔티티 8모양 × 최대 BC 채움) GPU 메모리 미측정, TBD(단계 ② 준비 학습 전 측정); 카드 최대 K514 안은 측정한 모양에서만. 그래프 켬·끔은 같은 수식이라 바꿔 재개 가능, 실행 구간·패딩이 다르면 재개 거부(041-R40). 그래프를 새로 만드는 update(시작·재개·기울기 항 점검): `URANIUM_TRAIN_BF16_WEIGHTS`·`URANIUM_TRAIN_WGRAD_SEGMENTS`·`URANIUM_TRAIN_KEEP_LINEAR`·`URANIUM_TRAIN_ENTITY_SPLIT`·`URANIUM_TRAIN_BELIEF_BATCH`가 모두 꺼져 있으면 그래프 없는 경로로 계산, 하나라도 켜면 그 경로는 기울기가 생기는 파라미터를 알아내는 데만 쓰고 같은 난수로 그래프에서 다시 계산(재개 뒤 첫 update도 끊지 않은 학습과 같은 반올림, 032-R36 ②, 사용자 결정 K613 2026-12-24, [train_speed_opt3](../report/bench/2026_12_23_11_51_train_speed_opt3.md) 4.3절)

## Acceptance Criteria
- 032-AC1: CPU 대비 같은 가중치·입력의 forward 출력(헤드별 log-prob, critic) 차이가 ROCm f32 추론 ≤ 1e-4, CUDA f32(TF32) ≤ 1e-2. CUDA bf16 혼합은 출력 최대 차이 ≤ 0.15, 헤드별 정책 분포 KL 평균 ≤ 1e-3, greedy 액션 일치율 ≥ 95%. pytest `gpu` 마커
- 032-AC2: 추론 B16·N256 1 step p95 지연 실측 기록(판정 없음). 실전 탐색 지연 판정은 037
- 032-AC3: 학습 update 시간·최대 메모리 실측 기록(판정 없음). 학습 메모리 채택 조건은 032-R19 ④
- 032-AC4: 무작위 마스크 10만 건에서 샘플링된 액션이 모두 마스크를 만족
- 032-AC5: `act()` graph에 privileged 텐서·critic·belief 정답·privileged에서 온 조건 입력이 없음(타입 수준 보장 + 테스트)
- 032-AC6: (삭제 2026-12-05: LSTM·GTrXL 인터페이스 교체 시험, 코어 교체)
- 032-AC7: (삭제 2026-12-05: 코어 비교 기록, 032-R17 삭제)
- 032-AC8: backward 정확도는 CPU 대비. 같은 가중치·입력·레이블의 손실 차이가 AC1 허용 오차 안, 파라미터별 gradient 상대 L2(분모는 가장 큰 파라미터 gradient norm의 1e-3 이상)가 CUDA f32(TF32 끈 상태) ≤ 1e-2, CUDA bf16은 중앙값 ≤ 3%·손실 상대 차이 ≤ 1e-3. dropout 0. pytest `gpu` 마커
- 032-AC9: (삭제 2026-12-05: `win_open` 시험, 032-R18 삭제)
- 032-AC10: (삭제 2026-12-05: Burn 전환 검증)
- 032-AC11: (삭제 2026-12-05: 구조 변형 스위치 시험, 032-R20 삭제)
- 032-AC12: (삭제 2026-12-05: 구조 변형 비교 기록)
- 032-AC13: (삭제 2026-12-05: 모델 2 스위치 시험)
- 032-AC14: (삭제 2026-12-05: aux 모듈 시험, 032-R24 삭제)
- 032-AC15: (삭제 2026-12-05: 죽은 채널 통계 시험, 032-R25 삭제)
- 032-AC16: (삭제 2026-12-05: GroupNorm 스위치 시험, 032-R22에 합침)
- 032-AC17: (삭제 2026-12-05: 끝 ReLU 스위치 시험, 032-R22에 합침)
- 032-AC18: CPU 단위 테스트. ① `[net]`이 없으면 코드 기본값 모델. ② 모르는 하위 표·키, 타입 오류, 0 이하 정수, [0, 1) 밖 `entity.dropout`, `input`, RL 설정의 `[net]`은 시작 오류. ③ 크기가 다른 체크포인트, `[net]`이 준 `entity.dropout`이 다른 체크포인트에서 `--init`·`--resume`·run 재개는 오류. ④ 새 run이 `[net]` 크기로 만들어지고 체크포인트 왕복(meta 크기 → 같은 모델) 성립 ⑤ `world`·`belief` 표: 키 값이 세계 모델·belief 모듈 크기로 가고, 모르는 키·정한 값 밖 문자열(`belief.size`·`tokens`·`cond`)·0 이하 정수는 시작 오류, 체크포인트 meta 왕복 성립
- 032-AC19: (삭제 2026-12-05: 패치 경로 시험)
- 032-AC20: (삭제 2026-12-05: 기억 늘려 받기 시험)
- 032-AC21: 인코더(CPU). ① x의 8칸 묶음마다 합 1(SimNorm). ② 같은 관측이면 코어 상태·느린 기억과 무관하게 같은 x. ③ 빈 묶음(예: 적 미관측)은 풀 출력 0, 개수 항 log 1 = 0. ④ scatter는 gather 전 E0에서, gather는 유닛 8×8 칸의 `S8`. ⑤ 거리 bias 커널 출력·기울기가 순수 PyTorch 기준 구현과 같음(CUDA, `gpu` 마커). ⑥ 지도 CNN stem·다운샘플·ResBlock 출력·기울기가 032-R22 식의 순수 PyTorch 기준 구현과 같음. ⑦ SimNorm 입력 = `Linear(→1024)` 출력의 LayerNorm, 그 로짓을 100배 해도 x 묶음 엔트로피 유지(포화 없음). ⑧ 부분별 정규화(032-R31 ⑧). 끔: 파라미터 이름·모양·수, 같은 가중치·입력의 x·E·머리 출력이 이 설정 도입 전 모델과 비트 같음, `[net]`에 키가 없으면 설정 지문 그대로. 켬: 파라미터 이름·모양·수 끔과 같음, x = 세 부분 출력 각각 affine 없는 LayerNorm → concat → `Linear` → LayerNorm → SimNorm의 순수 PyTorch 기준과 같음, x 묶음 합 1, 순전파·역전파, EMA 사본도 같은 계산, 저장 → 재개 왕복, 켬/끔이 다른 체크포인트로 `--init`·`--resume`은 meta 대조로 시작 오류. 학습 경로 기준 구현과 빠른 구현(재계산·graph·compile, 032-R19)의 출력·기울기 같음: CPU에서 되는 범위는 CPU, CUDA graph는 `gpu` 마커
- 032-AC22: 코어(CPU). ① step 실행 = 시퀀스 실행(T 1,024, 8 step 쓰기, 128토큰 FIFO 밀어내기, 구간 경계 포함). ② 판 시작 리셋(g 0, 빈 기억). ③ 창 사이 상태 이어받기와 기울기 끊기(앞 구간 파라미터 gradient 0). ④ 새 토큰만 계산한 결과 = 같은 규칙(FIFO·새 토큰만 계산·층별 입력 유지)의 순수 PyTorch 기준 구현 결과(허용 오차). ⑤ 상상 step에 실제 x를 넣으면 실제 step과 같음. ⑥ 읽기 질문 입력 기울기 끊음: 순전파 출력 비트 불변, 읽기 출력만의 손실에서 g_{t−1} 기울기 0, 질문 가중치 기울기는 있음. 상상 step 읽기도 같음 ⑦ 창 안 g 기울기 구간 끊기(032-R5): 끔 = 설정 없던 코드와 손실·가중치·optimizer 비트 같음, 켬 = 끊는 경계에서 앞 구간으로 넘기는 g 기울기 0·느린 기억 h 기울기 그대로·순전파 손실 같음, 재계산 없음·체크포인트 재계산·수동 재계산 경로의 파라미터 기울기 일치(허용 오차), 항목별 기울기 점검 경로도 같은 규칙, CUDA 그래프 replay = 수동 재계산(GPU, 허용 오차, 끊지 않은 그래프 결과와는 다름) ⑧ 느린 기억 기울기 자르기(032-R5): 끔 = 설정 없던 코드와 비트 같음, c가 모든 노름보다 크면 g 끊기만 켠 결과와 비트 같음, 켬 = 끊는 경계에서 앞 구간으로 넘기는 h 기울기의 레인별 노름 ≤ c·방향 그대로·순전파 손실 같음, 재계산 없음·체크포인트 재계산·수동 재계산 경로 기울기 일치(허용 오차), 항목별 기울기 점검 경로도 같은 규칙, g 끊기 없이 켜면 시작 오류, 학습 로그 `mem_clip`, 재개 비트 같음, CUDA 그래프 replay = 수동 재계산(GPU)
- 032-AC23: 머리·critic(CPU). ① Delay 머리 없음, 헤드별 log-prob [B,5]. ② `bypass`·`core_skip` 출력 투영이 학습 전 0. ③ 마스크(AC4)·privileged 경로 없음(AC5). ④ critic 기울기가 정책 머리 파라미터에 가지 않음. ⑤ 빈 엔티티 집합에서 `bypass` 교차 어텐션 출력 0, CUDA graph 캡처에서 재컴파일 없음(032-R21 ③, `gpu` 마커)
- 032-AC24: 추론 상태(CPU). ① 배치 처리 = 세션별 처리(허용 오차), 세션 사이 섞임 없음. ② `state()` → `set_state()` → `state()` 왕복과 그 뒤 `act` 비트 일치. ③ 가중치 교체·되살리기 뒤 저장된 층별 입력에서 다시 계산한 K/V의 출력 = 같은 층별 입력으로 캐시 없이 계산한 출력(허용 오차)
- 032-AC25: 재개(032-R36). 학습 중간에 프로세스를 죽이고 이어서 돌린 결과가 끊지 않은 결과와 CPU에서 비트 일치(손실 곡선·가중치·옵티마이저 상태). 체크포인트에 032-R36 ① 항목이 모두 있음
- 032-AC26: 코어 정규화(032-R37, CPU). ① 끔: 파라미터 이름·모양·수·값, 같은 입력의 코어 출력·u가 설정 도입 전 식과 비트 같음, 키 없는 옛 `net_config`는 끔으로 읽힘, 엄격 파서(bool 아닌 값 오류). ② 켬: 새 파라미터는 GRU `ln_x`·`ln_h`와 `inp_ln`뿐(초기 scale 1·bias 0), GRU·u 출력이 LayerNorm 식의 순수 PyTorch 기준과 같음, Selected 질문 GRU는 정규화 없음. `gru_form` `"x"`·`"dreamer"`도 파라미터 이름·수와 출력이 위 식의 순수 PyTorch 기준과 같음, 엄격 파서·`gru_norm` 끔이면 오류, 다른 형태 체크포인트는 불일치. ③ gradcheck(f64): GRU 셀(입력·상태·파라미터, 세 형태), u(입력·투영·LayerNorm 파라미터). ④ 켬에서 step 실행 = 시퀀스 실행(AC22 ①), 상상 step에 실제 x = 실제 step(AC22 ⑤), 상상 펼침 = step 기준(035-AC4), 두 설정 따로 켜도 같음. ⑤ 켬 학습: meta 기록, 재개 비트 같음(AC25), 수동 재계산 = 체크포인트 재계산, 켬/끔 다른 체크포인트 재개 거부

## Risks & Open Questions
- **학습 메모리**: 큰 인코더 칸은 재계산 구간을 8 step부터 줄여 맞춤(032-R2). 지도 CNN도 모델 불변 방법(032-R19)으로만 맞춤. 단계 ② 시작 전 메모리·속도 재측정, 넘치면 다시 물음.
- **SimNorm·EMA 정답 붕괴**: 정답 쪽 장치·감시는 035.
- **코어 정규화 효과(032-R37)**: 재생으로는 판정 못 함(구조가 바뀌면 같은 가중치·상태가 없음). 짧은 학습 하나(seed 하나)라 폭발 시점 우연성(칸마다 300~1199)을 못 가림, 폭발 없음 = 안전 증명 아님. 느린 기억 기울기 자르기 c는 손실 크기·구조가 바뀌면 다시 재야 함(절대값).
- **부분별 정규화 기대**: 가상 실험은 학습된 `Linear`를 그대로 둔 것이라 학습 뒤 결과의 예측이 아님. 지도 세부(칸별 아군 수·사분면 시야) 감소는 지도 요약 출력 자체에서도 생겨 이 설정이 겨냥하지 않음.
- **Linux ROCm 추론 호스트 안정성**: ROCm 스택은 공식 지원 밖(트리 밖 커널 패치·직접 빌드 라이브러리). 드문 GPU 멈춤, 리셋 불가로 재부팅 필요. 장비 상세는 리포트.
- **추론 지연**: 128² Location 업샘플과 Selected 12-step 루프가 지연을 지배할 수 있음. 실전 탐색 지연 예산은 037.
