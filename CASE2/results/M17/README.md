# 17. 같은 RoCoF 입력에서 서로 다른 관성에너지 구분

[실행 결과가 포함된 노트북](../../17_same_RoCoF_different_Ek.ipynb) · [모델별 결과](summary.csv) · [M10의 쌍별 예측](M10_details.csv)

기존 CASE2 모의 시험 450건에서 서로 다른 226건을 골라 113쌍을 구성했다. 모든 원본 RoCoF가 달라서 부호가 같고 차이가 0.0001 Hz/s 이내이면서 작은 절댓값의 1% 이내이고 실제 Ek 차이가 20 GW·s 이상인 기록을 매칭했다. 같은 기록은 한 번만 사용했다. 검증 세트 126쌍은 별도로 구성했다. 원본 파형은 수정하지 않았다.

![순서 비교](04_order.png)

| 입력을 통일한 시험 | 순서 정답 | 개별 MAE (GW·s) | 격차 MAE (GW·s) |
|---|---:|---:|---:|
| M0 | 0 (전부 동점) | 26.26 | 40.71 |
| M3 | 104 | 9.46 | 14.34 |
| M5 | 109 | 9.51 | 14.34 |
| M8_Peak2 | 107 | 8.96 | 13.07 |
| M10 | 108 | 9.01 | 13.28 |

M10은 순서 정답률 95.58%로 원래 입력과 같은 수의 쌍을 구분했다. 순서는 M5, 격차 MAE는 M8_Peak2가 수치상 앞섰지만 M10과의 짝지은 95% 구간이 각각 0을 포함했다. 기존 시험 세트에서 만든 부분집합이므로 독립적인 새 계통을 대상으로 한 결과로 해석하지 않는다.

## 시험 데이터 사용법

- [원래 입력](test_original_X.csv)과 [RoCoF 통일 입력](test_equal_X.csv)은 같은 행 번호 id를 사용한다. 통일 입력에서는 RoCoF를 두 값의 평균으로 바꾸고 비율 세 개도 재계산했다. M6은 RoCoF 열을 직접 사용하지 않는다. [columns.csv](columns.csv)에 모델별 입력 열과 순서가 있다.
- [정답](test_y.csv)은 GW·s 단위다. [pairs.csv](pairs.csv)에서 split이 test인 low_id와 high_id를 id로 연결한다. low와 high는 정답의 대소를 나타내므로 id와 함께 학습 입력에서 제외한다. pair는 split 안에서만 고유하다.
- [predictions.csv](predictions.csv)는 시드 5개의 예측 평균으로 판정한다. pred_gap은 실제 Ek가 큰 기록의 예측에서 작은 기록의 예측을 뺀 값이다. gap_AE는 pred_gap과 실제 격차의 절대 차이다. [seed_summary.csv](seed_summary.csv)는 시드마다 먼저 평가한 뒤 평균과 표준편차를 냈다.
- [paired_intervals.csv](paired_intervals.csv)는 모델 지표에서 M10 지표를 뺀 값의 짝지은 부트스트랩 2,000회 결과다. correct는 0~1 비율 차이, 나머지는 GW·s다. [groups.csv](groups.csv)는 시험 쌍, [test_subgroups.csv](test_subgroups.csv)는 원래 시험 450건의 집단별 결과다.
- seed_predictions.npz의 모델별 배열은 시드 2026~2030 × 조건(원본, 통일) × 원본 행 3,000개 순서다. 통일 조건에서 매칭되지 않은 행은 유지했다. 학습 행 예측은 시험 성능 산출에서 제외했다.

재실행하려면 CASE2 환경에서 17번을 위에서부터 실행한다. 학습에는 로컬 data/60s의 전압 PSD, 전압 PSD_M7, 전압 PSD_M6_Optimal, X, y, info, split CSV와 waves.npy, time.npy가 필요하다. 원본 대용량 자료는 이번 커밋에 포함하지 않는다. 11번 저장 예측과 M3, M8_Peak2, M10이 일치해야 평가가 진행된다.
