"""
CASE2 정제 데이터셋 생성

1) data/rocof_all.csv (21,979런)에 물리 검증 등급(PASS/WARN/FAIL)과 WARN 사유 열을 붙인다.
   검증 결과: inertia_ml_scenarios/data/validation/validation_runs_graded.csv
   (inertia_ml_scenarios/validate_dataset.py, DATASET_GENERATION_RULES.md 3절)
2) 규칙 위반 런을 제외하고(VALIDATION_RULES.md 2절) 섞은 뒤, case_name 비율을 유지해
   train/val/test = 70:15:15로 나눈다. 제외 사유는 exclude_reason 열과 excluded_runs.csv에 남긴다.
     X1 FAIL                : 물리 검증 FAIL (전압 붕괴, 발산, 에너지 보존·라벨 위반)
     X2 duplicate           : V10 배치 간 중복 지문 — 나중 배치의 런을 제외
     X3 disturbance_missing : V3 방향 불일치 + |P_IMBAL(t0+)|/|ΔP| < 0.5 — 외란 미적용, delta_mw 신뢰 불가
   제외하지 않고 표시만 하는 열(생성 규칙상 앞으로 만들지 않는 범위, 물리적으로는 정상):
     flag_forbidden_base : 운전점 7.5/8.0/8.5
     flag_dH_below_m40   : 관성 변화 eff_dH_pct < -40 %
3) 직전 분할 파일은 data/data_cleanup/<BACKUP_NAME>/ 으로 옮겨 보존한다.
"""
import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = r"D:\grid-inertia-learning\CASE2"
DATA = os.path.join(BASE, "data")
VALID = r"D:\grid-inertia-learning\inertia_ml_scenarios\data\validation\validation_runs_graded.csv"

SHUFFLE_SEED = 42
SPLIT_SEED = 2026
VAL_RATIO, TEST_RATIO = 0.15, 0.15
BACKUP_NAME = "split_v1_fail_excluded"
MANIFESTS = r"D:\grid-inertia-learning\inertia_ml_scenarios\data\out\batch_2026*_N[0-9][0-9][0-9]*\scenario_manifest.csv"

# ------------------------------------------------------------------ 1) 등급 붙이기
df = pd.read_csv(os.path.join(DATA, "rocof_all.csv"), encoding="utf-8-sig")
val = pd.read_csv(VALID, encoding="utf-8-sig")

# 배치 키 맞추기: rocof의 batch "20261207_101745_N2500runs" <-> 검증의 "batch_20261207_101745_multi6cases_N2500"
df["_bk"] = df["batch"].str.split("_N").str[0]
val["_bk"] = val["batch"].str.replace("batch_", "", regex=False).str.split("_multi").str[0]
val = val.rename(columns={
    "V3_fail": "warn_direction",        # V3 외란 방향 불일치 (ΔP 미적용 의심)
    "V4_fail": "warn_imbalance_ratio",  # V4 초기 불평형 / ΔP 비율 이상
    "V7_fail": "warn_oscillation",      # V7b 진동 증가 (FAIL로 분류된 발산은 이미 제외)
    "V10_dup": "warn_duplicate",        # V10 배치 간 중복 지문
})
flags = ["warn_direction", "warn_imbalance_ratio", "warn_oscillation", "warn_duplicate"]
df = df.merge(val[["_bk", "out_file", "grade", "imb_ratio"] + flags], on=["_bk", "out_file"], how="left", validate="1:1")
df = df.drop(columns="_bk")
assert df["grade"].notna().all(), "검증 결과와 연결되지 않은 런이 있음"
# WARN 사유는 WARN 런에만 의미가 있으므로 PASS 런은 False로 정리
raw_dir, raw_dup = df["warn_direction"].astype(bool), df["warn_duplicate"].astype(bool)
for c in flags:
    df[c] = df[c].astype(bool) & (df["grade"] == "WARN")

# 생성 규칙 범위 표시 (manifest의 eff_dH_pct 사용)
import glob
man = pd.concat([pd.read_csv(m, encoding="utf-8-sig", usecols=["out_file", "eff_dH_pct"])
                 .assign(_bk=os.path.basename(os.path.dirname(m)).replace("batch_", "").split("_multi")[0])
                 for m in glob.glob(MANIFESTS)])
df["_bk"] = df["batch"].str.split("_N").str[0]
df = df.merge(man, on=["_bk", "out_file"], how="left", validate="1:1").drop(columns="_bk")
assert df["eff_dH_pct"].notna().all()
df["flag_forbidden_base"] = df["base_case"].isin([7.5, 8.0, 8.5])
df["flag_dH_below_m40"] = df["eff_dH_pct"] < -40
df = df.drop(columns="eff_dH_pct")

# 제외 사유 (여러 개면 ';'로 연결)
reasons = pd.DataFrame({
    "FAIL": df["grade"] == "FAIL",
    "duplicate": raw_dup,
    "disturbance_missing": raw_dir & (df["imb_ratio"] < 0.5),
})
df["exclude_reason"] = reasons.apply(lambda r: ";".join(k for k, v in r.items() if v), axis=1)
df = df.drop(columns="imb_ratio")  # P_IMBAL 파생값: 입력 누수 열이므로 데이터셋에 남기지 않음

df.to_csv(os.path.join(DATA, "rocof_all_graded.csv"), index=False, encoding="utf-8-sig")
print("등급 분포(전체):", df["grade"].value_counts().to_dict())

# ------------------------------------------------------------------ 2) FAIL 제외, 섞기, 분할
ex = df[df["exclude_reason"] != ""]
ex[["batch", "out_file", "case_name", "base_case", "grade", "exclude_reason"]].to_csv(
    os.path.join(DATA, "excluded_runs.csv"), index=False, encoding="utf-8-sig")
print("제외 사유:", ex["exclude_reason"].value_counts().to_dict())
clean = df[df["exclude_reason"] == ""].sample(frac=1, random_state=SHUFFLE_SEED).reset_index(drop=True)
clean.to_csv(os.path.join(DATA, "rocof_clean_shuffled.csv"), index=False, encoding="utf-8-sig")
print("제외 후:", clean.shape, clean["grade"].value_counts().to_dict())

train, tmp = train_test_split(clean, test_size=VAL_RATIO + TEST_RATIO,
                              stratify=clean["case_name"], shuffle=True, random_state=SPLIT_SEED)
val_, test = train_test_split(tmp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
                              stratify=tmp["case_name"], shuffle=True, random_state=SPLIT_SEED)

# ------------------------------------------------------------------ 3) 기존 분할 보존 후 저장
backup = os.path.join(DATA, "data_cleanup", BACKUP_NAME)
os.makedirs(backup, exist_ok=True)
for name in ["train", "val", "test"]:
    sub = os.path.join(DATA, f"{name}_data")
    old = os.path.join(sub, f"{name}.csv")
    if os.path.exists(old) and not os.path.exists(os.path.join(backup, f"{name}.csv")):
        shutil.move(old, os.path.join(backup, f"{name}.csv"))
for name, part in [("train", train), ("val", val_), ("test", test)]:
    sub = os.path.join(DATA, f"{name}_data")
    os.makedirs(sub, exist_ok=True)
    part.to_csv(os.path.join(sub, f"{name}.csv"), index=False, encoding="utf-8-sig")
    print(f"{name:5s}: {len(part):6d}행 ({len(part) / len(clean):.1%})  WARN {int((part.grade == 'WARN').sum())}")

# ------------------------------------------------------------------ 확인
ratio = pd.DataFrame({n: p["case_name"].value_counts(normalize=True)
                      for n, p in [("train", train), ("val", val_), ("test", test)]})
print(ratio.round(3).to_string())
keys = lambda p: set(zip(p["batch"], p["out_file"]))
assert not (keys(train) & keys(val_) or keys(train) & keys(test) or keys(val_) & keys(test))
print("세트 간 중복 없음")
