"""
정제 데이터셋(17,337런)의 주파수 nadir와 회복 구간 측정 가능성 확인

입력 : inertia_ml_scenarios/data/csv/all_scenarios_*.csv (원본 .out을 변환한 시계열)
       CASE2/data/rocof_clean_shuffled.csv (정제본 키 목록)
출력 : CASE2/analysis/results/nadir_recovery_runs.csv (런별 지표)
       CASE2/analysis/results/waveforms.npz             (그림용 시계열, 외란 이후)

지표 (bus = FREQ_6410, coi = FREQ_COI, 단위 Hz 편차)
  nadir_t      : 외란 후 주파수가 외란 방향으로 가장 멀리 간 시각 [s]
  nadir_Hz     : 그 시점 편차 [Hz]
  reached      : nadir 이후 0.2 s 이상 데이터가 있고, 끝값이 nadir에서 5 % 이상 되돌아옴
  rec_frac     : (nadir - 끝값) / nadir. 1이면 원래 주파수까지 회복
  t_rec50      : nadir 이후 편차가 nadir의 50 % 이하로 줄어드는 데 걸린 시간 [s] (없으면 NaN)
  slope_end    : 끝 0.5 s 기울기 [Hz/s]. 0에 가까우면 준정상 상태
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = r"D:\grid-inertia-learning"
SRC = os.path.join(ROOT, "inertia_ml_scenarios", "data", "csv")
CLEAN = os.path.join(ROOT, "CASE2", "data", "rocof_clean_shuffled.csv")
OUT = os.path.join(ROOT, "CASE2", "analysis", "results")
T0, EPS, F0, TEND = 1.0, 1e-3, 60.0, 5.0
USE = ["out_file", "time", "FREQ_6410", "FREQ_COI", "VOLT_6410"]

os.makedirs(OUT, exist_ok=True)
clean = pd.read_csv(CLEAN, encoding="utf-8-sig")
keep = set(zip(clean.batch, clean.out_file))


def metrics(t, f):
    s = np.sign(f[np.argmax(np.abs(f))]) or 1.0           # 외란 방향 (하락이면 -1)
    k = int(np.argmax(s * f))
    nadir, end = f[k], f[-1]
    rec = (nadir - end) / nadir if nadir != 0 else np.nan
    after = np.abs(f[k:]) <= 0.5 * abs(nadir)
    t50 = t[k:][after][0] - t[k] if after.any() else np.nan
    tail = t >= TEND - 0.5
    return {"nadir_t": t[k] - T0, "nadir_Hz": nadir, "end_Hz": end, "rec_frac": rec,
            "reached": (t[-1] - t[k] >= 0.2) and rec >= 0.05, "t_rec50": t50,
            "slope_end": np.polyfit(t[tail], f[tail], 1)[0]}


rows, wf = [], {"key": [], "fcoi": [], "fbus": [], "volt": []}
tgrid = None
for path in sorted(glob.glob(os.path.join(SRC, "all_scenarios_2*_N*runs.csv"))):
    tag = os.path.basename(path).replace("all_scenarios_", "").replace(".csv", "")
    buf = None

    def handle(f, g):
        global tgrid
        if (tag, f) not in keep:
            return
        g = g.drop_duplicates("time", keep="last")
        g = g[g.time >= T0 - EPS]
        t = g.time.to_numpy()
        fb, fc = g.FREQ_6410.to_numpy() * F0, g.FREQ_COI.to_numpy() * F0
        r = {"batch": tag, "out_file": f}
        for name, x in [("bus", fb), ("coi", fc)]:
            r.update({f"{name}_{k}": v for k, v in metrics(t, x).items()})
        rows.append(r)
        if tgrid is None:
            tgrid = t - T0
        wf["key"].append(f"{tag}|{f}")
        wf["fcoi"].append(fc.astype(np.float32))
        wf["fbus"].append(fb.astype(np.float32))
        wf["volt"].append(g.VOLT_6410.to_numpy(np.float32))

    for ch in pd.read_csv(path, usecols=USE, chunksize=800_000, encoding="utf-8-sig"):
        if buf is not None:
            ch = pd.concat([buf, ch])
        last = ch.out_file.iloc[-1]
        buf, done = ch[ch.out_file == last], ch[ch.out_file != last]
        for f, g in done.groupby("out_file", sort=False):
            handle(f, g)
    for f, g in buf.groupby("out_file", sort=False):
        handle(f, g)
    print("done", tag, len(rows))

df = pd.DataFrame(rows)
assert len(df) == len(clean), (len(df), len(clean))
df.to_csv(os.path.join(OUT, "nadir_recovery_runs.csv"), index=False, encoding="utf-8-sig")
lens = {len(x) for x in wf["fcoi"]}
assert len(lens) == 1, f"시간 격자가 런마다 다름: {lens}"
np.savez_compressed(os.path.join(OUT, "waveforms.npz"), t=tgrid, key=np.array(wf["key"]),
                    fcoi=np.vstack(wf["fcoi"]), fbus=np.vstack(wf["fbus"]), volt=np.vstack(wf["volt"]))

m = df.merge(clean[["batch", "out_file", "dist_type"]], on=["batch", "out_file"])
for n in ["bus", "coi"]:
    print(f"\n===== {n} ===== runs={len(m)}")
    print("nadir 시각 분위 5/25/50/75/95 [s]:", m[f"{n}_nadir_t"].quantile([.05, .25, .5, .75, .95]).round(2).tolist())
    print("nadir 이후 회복 확인(reached): %.1f%%" % (m[f"{n}_reached"].mean() * 100))
    print("회복 비율 분위 5/50/95:", m[f"{n}_rec_frac"].quantile([.05, .5, .95]).round(3).tolist())
    print("50%% 회복 도달: %.1f%%" % (m[f"{n}_t_rec50"].notna().mean() * 100))
    print("끝 0.5 s |기울기| 분위 50/95 [Hz/s]:", m[f"{n}_slope_end"].abs().quantile([.5, .95]).round(4).tolist())
    print(m.groupby("dist_type").agg(nadir_t=(f"{n}_nadir_t", "median"), reached=(f"{n}_reached", "mean"),
                                     rec_med=(f"{n}_rec_frac", "median"), rec50=(f"{n}_t_rec50", lambda x: x.notna().mean()))
          .round(3).to_string())
