# CASE2 — RoCoF 외에 관성을 구분할 학습 특징 찾기

**목표** — CASE1에서 RoCoF 하나로는 관성에너지를 거의 추정하지 못했다(R² ≈ 0.1). 외란 크기 ΔP를 모르는 조건에서 관성 차이를 드러내는 특징을 측정 모선(6410) 파형에서 찾아, `rocof_all.csv`에 한 열씩 추가하며 학습 결과를 비교한다.

현재 상태: 특징 추가 전 단계. 데이터 정제를 마쳤고, 첫 후보(회복 기울기)의 측정 가능성과 RoCoF 자체의 판별력을 확인했다.

---

## 1. 데이터

| 항목 | 내용 |
|---|---|
| 원본 | PSS/E 시뮬레이션 9개 배치, 21,979런 (CASE1과 같음) |
| 정제 | 물리 검증 FAIL 4,601런, 외란 미적용 38런, 중복 3런 제외 → **17,337런** (검증 내용: [루트 README 7절](../README.md#7-학습-데이터셋-검증-2026-12-16)) |
| 분할 | case 비율 유지, 70:15:15 → train 12,135 / val 2,601 / test 2,601. 섞기 시드 42, 분할 시드 2026 |
| 추가 열 | `grade`(PASS/WARN), WARN 사유 4개, 생성 규칙 범위 표시 2개(`flag_forbidden_base`, `flag_dH_below_m40`) |
| 정답 | `E_kin_target_MWs` (외란 직후 온라인 동기기의 Σ H·MBASE) |
| 측정 창 | 외란 전 1 s + 외란 후 4 s, 1/120 s 간격 |

생성 코드: [`build_clean_dataset.py`](build_clean_dataset.py). 데이터 파일은 계통 정보(모선 번호, 외란 크기)가 들어 있어 올리지 않는다.

> **기준선은 다시 재야 한다.** 정제 1차(FAIL만 제외, 17,378런)에서 RoCoF 단독 CatBoost는 test MAE 22,969 MW·s, R² 0.093이었다. 현재 분할은 그 뒤 41런을 더 뺐으므로, 특징 추가 실험의 첫 단계에서 같은 실행으로 기준선을 다시 계산한다([`VALIDATION_RULES.md`](../VALIDATION_RULES.md) 4.1절).

---

## 2. 후보 1 — nadir와 회복 기울기: 현재 데이터로는 측정 불가

nadir에서 원래 주파수 또는 안정 주파수로 회복하는 속도를 특징으로 쓰려 했다. 정제된 17,337런의 파형에서 nadir 시각과 회복 비율을 쟀다.

| 지표 | COI 주파수 | 모선 6410 |
|---|---:|---:|
| nadir 시각 중앙값 (외란 후) | 3.39 s | 3.53 s |
| 시뮬레이션 끝까지 아직 하강 중 | **30.8 %** | 약 33 % |
| nadir 이후 1 % 이상 되돌아온 런 (nadir 확인 가능) | 59.4 % | 62.3 % |
| 끝(외란 후 4 s)까지의 회복 비율 중앙값 | 2.4 % | 5.0 % |
| nadir에서 50 % 이상 회복 | **1.3 %** | 6.6 % |

| 외란 종류 | 런 수 | nadir 확인 가능 (모선 6410) |
|---|---:|---:|
| load_step | 9,961 | 79.3 % |
| gen_trip | 4,200 | 58.9 % |
| re_trip | 747 | 36.3 % |
| load_ramp | 1,024 | 13.3 % |
| line_gen_trip | 688 | 3.5 % |
| dual_gen_trip | 717 | **0.1 %** |

![nadir 시각과 회복 비율](plots/data_check/fig4_nadir_recovery.png)

**판단**
- 시뮬레이션이 외란 후 4 s에서 끝나서, 회복 구간은 거의 기록되지 않았다. 회복은 조속기 응답이 지배하며 수 초~수십 초가 걸린다.
- nadir 값도 약 40 %의 런에서는 진짜 nadir가 아니라 "4 s 시점의 주파수"다. 큰 외란일수록 nadir에 닿지 않으므로, nadir가 있는 런만 쓰면 쉬운 런만 남는 편향이 생긴다.
- nadir·회복 특징을 쓰려면 시뮬레이션 종료 시각을 외란 후 20~30 s 이상으로 늘려 데이터를 다시 만들어야 한다.
- 현재 창에서 쓸 수 있는 대안: 고정 시점(외란 후 1·2·3·4 s)의 Δf, 기울기 감소 시점, 구간별 기울기 비율.

코드: [`analysis/nadir_recovery_check.py`](analysis/nadir_recovery_check.py)

---

## 3. RoCoF가 관성 크기를 얼마나 구분하는가

가설: 특정 시점의 RoCoF를 보면 관성이 큰지 작은지 정도는 판별할 수 있다.

RoCoF(t)는 모선 6410 주파수를 Savitzky-Golay 필터(창 0.2 s, 2차)로 미분한 순시 기울기다. 각 case 안에서 Ek 하위 1/3(관성 낮음)과 상위 1/3(관성 높음)을 |RoCoF|만으로 가르는 능력을 AUC로 쟀다. AUC는 0.5면 무작위, 1이면 완벽한 구분이다.

### 3.1 case별 판별력 — 외란 후 0~0.5 s RoCoF

| case | 런 수 | AUC (ΔP 모름, 실사용 조건) | AUC (ΔP를 비슷하게 맞춤, 분석용) | 가장 잘 구분하는 시점 (ΔP 모름) |
|---|---:|---:|---:|---|
| 1 cont_inertia | 1,187 | 0.74 | 0.99 | 3.0 s (0.84) |
| 2 regional_inertia | 1,524 | 0.58 | 0.80 | 3.6 s (0.69) |
| 3 pq_zip_load | 1,586 | 0.71 | 0.98 | 1.1 s (0.87) |
| 4 multi_area_dist | 2,017 | 0.60 | 0.88 | 3.6 s (0.66) |
| 5 gen_trip | 1,165 | **0.83** | **1.00** | 2.2 s (0.89) |
| 6 multicase_random | 2,930 | 0.62 | 0.87 | 3.3 s (0.69) |
| 7 unit_decommit_ibr | 1,611 | 0.68 | 0.91 | 0.13 s (0.74) |
| 8 gov_beta_load_diversity | 1,805 | 0.61 | 0.73 | 0.5 s (0.65) |
| 9 ramp_and_multi_contingency | 1,705 | 0.67 | 0.74 | 0.13 s (0.68) |
| 10 realistic_digital_twin | 1,807 | 0.67 | 0.80 | 0.16 s (0.69) |

"ΔP를 맞춤"은 case 안에서 |ΔP|가 40~60 백분위인 런만 쓴 결과다. 실계통에서는 ΔP를 모르므로 분석용이다.

![RoCoF와 Ek의 관계 (색 = |ΔP|)](plots/rocof_by_case/fig2_rocof_vs_ek_by_case.png)

- **ΔP를 알면 가설이 맞다.** 색이 같은 점(ΔP가 비슷한 런)끼리 보면 Ek가 클수록 |RoCoF|가 작다. case 1·3·5는 거의 완벽하게 갈린다(AUC 0.98~1.00). 스윙 방정식 RoCoF = f₀·ΔP / (2·Ek) 그대로다.
- **ΔP를 모르면 판별력이 약하다(AUC 0.58~0.83, 중앙값 약 0.67).** ΔP의 폭(약 9배)이 Ek의 폭(약 1.8배)보다 훨씬 넓어서, RoCoF가 큰 이유가 "관성이 작아서"인지 "외란이 커서"인지 구분되지 않는다.

### 3.2 어느 시점의 RoCoF를 읽어야 하는가

![시점별 판별력](plots/rocof_by_case/fig3_auc_by_time.png)

- 판별력은 외란 직후 0.1~0.3 s에서 가장 높다.
- 외란 후 약 1.5 s에는 0.5(무작위)까지 떨어진다. 관성 낮은 런과 높은 런의 진동 위상이 엇갈려 곡선이 교차하는 시점이다.

### 3.3 case별 대표 곡선

외란 크기를 비슷하게 맞춘 런에서 관성 구간별 RoCoF 중앙값:

![case별 대표 RoCoF 곡선](plots/rocof_by_case/fig1_rocof_curves_by_case.png)

case마다 Ek·|ΔP|가 중앙값에 가장 가까운 런 1개씩을 겹친 그림:

![case별 대표 런 RoCoF 겹침](plots/rocof_by_case/fig4_rocof_overlay.png)

- 대표 런 10개의 Ek는 194~214 GW·s로 서로 비슷하다. 그래서 이 그림은 관성 차이보다 외란 종류·위치에 따른 곡선 모양 차이를 보여 준다.
- Ek 순서와 초기 RoCoF 크기 순서가 맞지 않는다. Ek가 가장 큰 case 7의 RoCoF(−0.030 Hz/s)가 가장 가파르고, Ek가 가장 작은 case 3은 −0.018 Hz/s다. 관성 차이가 작을 때는 ΔP와 외란 위치의 영향이 더 크다.
- case 1 대표 런은 2 s 이후 모선 국부 진동이 ±0.1 Hz/s까지 커진다. 물리 검증 기준(진폭 증가 3배)은 넘지 않아 PASS로 남았다.

코드: [`analysis/plot_rocof_by_case.py`](analysis/plot_rocof_by_case.py), [`analysis/plot_rocof_overlay.py`](analysis/plot_rocof_overlay.py). 판별력 표: [`analysis/results/rocof_auc_by_case.csv`](analysis/results/rocof_auc_by_case.csv)

---

## 4. 결론

1. **회복 기울기와 nadir는 현재 데이터(외란 후 4 s)로는 특징으로 쓸 수 없다.** 쓰려면 종료 시각을 20~30 s 이상으로 늘려 다시 생성해야 한다.
2. **"RoCoF 값으로 관성 크기를 판별한다"는 생각은 ΔP를 알 때만 성립한다.** 실사용 조건에서 관성 낮은 런과 높은 런을 하나씩 뽑으면, RoCoF만으로 둘을 맞게 가르는 확률이 67 % 정도다(AUC 중앙값). RoCoF를 읽는 시점을 바꿔도 크게 나아지지 않는다.
3. 따라서 다음 특징은 **ΔP 크기와 무관하게 관성에 반응하는 것**이어야 한다.

## 5. 다음 단계

- [ ] 현재 분할에서 RoCoF 단독 기준선을 시드 5개로 다시 계산
- [x] 후보: 모선 주파수의 **전기기계 진동 주파수**. 60초 데이터에서 측정해 특징 `osc_peak_Hz`로 추가했다. case 1·3·5에서 Ek와 순위상관 −0.91~−0.95, case 7~10에서 −0.36~−0.56. 자세한 내용은 [`PSD_ANALYSIS.md`](PSD_ANALYSIS.md)
- [ ] 후보: 고정 시점 Δf(외란 후 1~4 s), 기울기 감소 시점, 0~0.5 s 대 0.5~1 s 기울기 비율
- [ ] 후보: 전압 크기·위상각 변화와 주파수 변화의 비율 (ΔP 크기를 상쇄하는 비율 특징)
- [ ] 특징마다 [`VALIDATION_RULES.md`](../VALIDATION_RULES.md) 4절 절차(한 번에 하나, 시드 반복, 부트스트랩 신뢰구간, 그룹 분할)로 비교

## 파일

| 파일 | 내용 |
|---|---|
| [`build_clean_dataset.py`](build_clean_dataset.py) | 등급·제외 사유 부착, 정제, 70:15:15 분할 |
| [`analysis/nadir_recovery_check.py`](analysis/nadir_recovery_check.py) | nadir·회복 지표 측정 |
| [`analysis/plot_physics_check.py`](analysis/plot_physics_check.py) | 정제 데이터 물리 점검 그림 (`plots/data_check/`) |
| [`analysis/plot_rocof_by_case.py`](analysis/plot_rocof_by_case.py) | case별 RoCoF 곡선·판별력 그림 |
| [`analysis/plot_rocof_overlay.py`](analysis/plot_rocof_overlay.py) | case별 대표 런 RoCoF 겹침 그림 |
| [`PSD_ANALYSIS.md`](PSD_ANALYSIS.md) | 60초 데이터 PSD 분석과 진동 모드 peak 주파수 특징 |
| [`analysis/plot_psd_random_60s.py`](analysis/plot_psd_random_60s.py) | case별 무작위 3런 파형·PSD 그림 (`plots/psd/`) |
