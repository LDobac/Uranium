# 단계 ② 짧은 비교 실행 표

- 상태: 준비(학습 전). 칸 규칙 [041-R37](../../spec/2026_10_15_22_24_041-imitation-learning.md), 반 바퀴 BC 표본 [040-R5](../../spec/2026_10_15_22_24_040-replay-dataset.md) ③, 명령 [commands.md](../../guide/commands.md) "단계 ② 짧은 비교".
- 기계용 표: `config/compare2/cells.toml`, 칸 설정 `config/compare2/<칸>.toml`, 도구 `python -m uranium compare2`(`python/uranium/diag/compare2.py`).

## 1. 고정 목록 (공용 `datasets/replays/build/hashes/`)

- 2026-12-14 22:42~22:47 생성, bc250(1번), 코드 `area2-s2cells` 브랜치, seed 20261214(반 바퀴 BC 표본만 기존 `half_round_seed.txt` 20261205).
- 재현 확인 2026-12-15: master `4fe2aead` 코드로 bc250(1번)에서 같은 명령·seed로 다시 뽑은 다섯 파일 sha256이 아래 공용 사본과 모두 같음.
- 출처: BC = community·personal·scr_ladder·stardata·botgen, 교사 = botgen(사용자 확인 2026-12-15 K554, 041-R37).

| 파일 | 판(줄) | step | sha256 |
|---|---|---|---|
| `compare2_bc_subset.txt` | 2,288 | 10,008,684(사람 BC 출처 학습 몫, stardata 72.7%·community 15.6%·scr_ladder 11.3%·personal 0.3%) | a85adf03b137c5833bef244fd655c73fabc93397a596b8ff598ea11ff22b4065 |
| `compare2_val_subset.txt` | 986 | 4,004,510(BC 출처 검증 몫, 목록 태그 `val-list:3421919c…`) | 3421919caf3f7ab2fc71f39b1f258bb4f9b7d083ac1283a3f0e15bf2ce1908b6 |
| `compare2_mix_subset.txt` | 13,912 | 교사 6,073판 14,184,257 + 대상 맵 사람 7,839판 35,146,883(가능 49,655,523) | 1636482a6436d4e7a4fe10414c76595a33af5c281528d90548d585962d66478b |
| `half_round_bc_units.txt` | 231 | (BC 출처 시험 몫 2,309판의 1/10) | 65470d2adca754c55674647854378b812550e0651b91648af1d469aad677be50 |
| `half_round_bc_units.json` | | 뽑은 출처·seed 기록 | 0af041473afe612bab4a76964f3541c2c196c6a25a2b3e5ca319fa2f8c47386b |

- 비율 칸 사람 부분집합: 모든 `mix` 칸 종족 묶음 모자람 없음, 교사 몫 0.4 → 0.4001, 0.595 → 0.5950(cp4·natural)·0.5957(uniform), 0.75 → 0.7500.

### 2027-01-01 뺄 판 목록
- 맵 사전계산이 없는 판을 단계 ② 학습에서 뺌(사용자 결정 K664, [031](../../spec/2026_10_15_22_24_031-action-space.md) 맵 사전계산). 본 설정(`config/stage2/main.toml`·`round1.toml`)과 모든 칸의 `[data] exclude`, `cells.toml` `common.exclude`. 단계 ① 본 학습 설정은 그대로.
- 가중 칸·비율 칸 부분집합은 이 목록을 넣고 같은 seed 20261214로 다시 뽑아 새 이름으로 씀. 위 표의 옛 두 파일은 남김. 검증 목록은 그대로.

| 파일 | 판(줄) | 내용 | sha256 |
|---|---|---|---|
| `map_missing_exclude.txt` | 43 | 43판 46관점: 학습 몫 40판, 시험 몫 3판, 검증 몫·반 바퀴 표본 0판 | c9b2f1a6f44d611904786444bac7f07f6a99981077191f49a3ea5da94ea7ea92 |
| `compare2_bc_subset_x43.txt` | 2,290 | 10,017,879 step. 옛 목록에 2판이 더해짐 | 11902915bcdd75056b775f8aefc8736e4af4c5a708e4a94d9e7edd94e1921e4b |
| `compare2_mix_subset_x43.txt` | 13,912 | 옛 목록과 같은 내용 | 1636482a6436d4e7a4fe10414c76595a33af5c281528d90548d585962d66478b |

- 옛 부분집합 둘에도 43판은 없었음. 관문·검증은 이 목록을 읽지 않음 → 시험 몫 표본 그대로.

## 2. 칸

| 칸 | 종류 | 항목 | 값 |
|---|---|---|---|
| w025·w050·w100 | bc | 세계 모델 + belief 가중 | 0.25·0.5·1.0 |
| mix_base | mix | 비율 기준 칸(추가, 사용자 확인 2026-12-15 K554) | 교사 몫 59.5%, 종족 비율 Checkpoint 4 상대 비 |
| mix_t40·mix_t75 | mix | 교사 몫 | 40%·75% |
| race_natural·race_uniform | mix | 종족 비율 | 자연·균등 |

- 모든 칸 공통(단계 ① 본 학습과 같은 값): 코어 정규화(`gru_norm`·`gru_form` `dreamer`·`inp_norm`), `belief_mix` 0.5, `g_grad_cut` 16·`mem_grad_clip` 0.001(사용자 결정 2026-12-31 K647).
- 순서: 단계 ① 끝 gate → 가중 칸 3개 → 판정 표로 가중 승자 → `cells.toml` `common.mix_world`와 `mix` 칸 `[stage2] world`를 승자 값으로 → `mix` 칸 5개 → 승자가 둘 이상 기준과 다르면 조합 칸.
- 사용자 확인 2026-12-15(K554): 사람 부분집합 크기 = 모든 `mix` 칸 종족 묶음이 모자라지 않는 가장 작은 크기(5% 단계), 유지 = 세계 모델·belief가 단계 ① 끝 대비 구간이 0보다 위가 아님(나음 포함), 비율 기준 칸 추가, 조합 후보 = 조합 칸 + `mix` 칸 전부, 비율 칸 가중 = 가중 칸 승자. seed 20261214는 기록만.
- 축 ② 칸(`round`)은 DAgger shard 뒤.
