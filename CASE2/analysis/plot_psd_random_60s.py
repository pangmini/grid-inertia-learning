"""
case별 무작위 3런의 주파수 PSD (60초 데이터) — 눈으로 비교하기용

데이터 : data/60s/waves.npy, time.npy, info.csv  (01_merge_60s_rocof_vs_ek.ipynb의 '파일 병합' 셀 출력)
신호   : FREQ_6410 (pu 편차) × 60 × 1000 → mHz, 외란 후 0~60 s (fs 120 Hz)
PSD    : 선형 추세 제거 → Hann 창 → periodogram. 기록 60 s라 해상도 약 0.017 Hz
그림   : case마다 한 줄. 왼쪽 = 시간 파형, 오른쪽 = PSD (log-log, 모든 case 같은 축)
실행   : CASE2 폴더에서  python analysis/plot_psd_random_60s.py [seed]
         seed를 바꾸면 다른 3런이 뽑힌다 (기본 0)
출력   : plots/psd/psd_random3_60s_seed{seed}.png
         analysis/results/psd_random3_60s_seed{seed}.csv (뽑힌 런 목록)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
N_PICK = 3
F_LO, F_HI = 0.05, 5.0                       # PSD 표시 구간 [Hz]

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "60s"
FIG = ROOT / "plots" / "psd"
RES = ROOT / "analysis" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#257de0", "#f47230", "#2a9d5c"]

info = pd.read_csv(DATA / "info.csv", encoding="utf-8-sig", dtype={"gen_id": str})
waves = np.load(DATA / "waves.npy", mmap_mode="r")
t = np.load(DATA / "time.npy").astype(float) - 1.0          # 외란 시각을 0초로
fs = 1.0 / float(np.median(np.diff(t)))
post = t >= -1e-3                                           # 외란 후 0~60 s

info["case_no"] = info["case_name"].str.extract(r"case(\d+)_")[0].astype(int)
picks = (info.groupby("case_no").sample(N_PICK, random_state=SEED)
         .sort_values(["case_no", "E_kin_target_MWs"]))


def freq_mhz(i):
    return waves[i, :, 0].astype(float) * 60 * 1e3          # pu 편차 -> mHz


rows = []
fig, axes = plt.subplots(10, 2, figsize=(14, 30), gridspec_kw={"width_ratios": [1, 1.2]})
for (c, g), (ax_t, ax_p) in zip(picks.groupby("case_no"), axes):
    for k, (i, r) in enumerate(g.iterrows()):
        x = freq_mhz(i)[post]
        f, p = periodogram(detrend(x, type="linear"), fs=fs, window="hann", scaling="density")
        band = (f >= F_LO) & (f <= F_HI)
        label = (f"Ek {r.E_kin_target_MWs / 1e3:.0f} GW·s | {r.dist_type} {r.applied_dP_MW:+.0f} MW")
        ax_t.plot(t[post], x, color=COLORS[k], lw=1.0, label=label)
        ax_p.loglog(f[band], p[band], color=COLORS[k], lw=1.1)
        rows.append({"case_no": c, "batch": r.batch, "out_file": r.out_file, "dist_type": r.dist_type,
                     "applied_dP_MW": r.applied_dP_MW, "E_kin_target_MWs": r.E_kin_target_MWs})
    ax_t.axhline(0, color="#1f2328", lw=0.7)
    ax_t.set_xlim(0, 60)
    ax_t.set_ylabel("Δf [mHz]")
    ax_t.set_title(f"case {c}  {g.case_name.iloc[0].split('_', 1)[1]}", loc="left", fontsize=10)
    ax_t.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax_p.set_xlim(F_LO, F_HI)
    ax_p.set_ylabel("PSD [mHz²/Hz]")
    ax_p.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_p.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))

# PSD는 모든 case가 같은 y축을 쓰도록 맞춘다 (case 사이 비교용)
lo = min(a.get_ylim()[0] for a in axes[:, 1])
hi = max(a.get_ylim()[1] for a in axes[:, 1])
for a in axes[:, 1]:
    a.set_ylim(lo, hi)
axes[-1, 0].set_xlabel("외란 후 시간 [s]")
axes[-1, 1].set_xlabel("주파수 [Hz]")
fig.suptitle(f"모선 6410 주파수 편차 — case별 무작위 {N_PICK}런 (seed {SEED}), 왼쪽 파형 · 오른쪽 PSD (0~60 s)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.985))

out_png = FIG / f"psd_random3_60s_seed{SEED}.png"
fig.savefig(out_png, dpi=110)
pd.DataFrame(rows).to_csv(RES / f"psd_random3_60s_seed{SEED}.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).drop(columns=["batch", "out_file"]).to_string(index=False))
print("saved:", out_png)
