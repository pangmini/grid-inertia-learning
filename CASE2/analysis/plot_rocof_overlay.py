"""
case별 대표 런 1개씩의 RoCoF 곡선을 한 그래프에 겹쳐 그림

대표 런 : case 안에서 주파수가 내려가는 런(rocof_6410 < 0) 중
          Ek와 |ΔP|의 백분위 순위가 둘 다 중앙(50 %)에 가장 가까운 런
RoCoF(t): 모선 6410 주파수[Hz]를 Savitzky-Golay(창 0.2 s, 2차)로 미분 [Hz/s]
출력    : CASE2/plots/rocof_by_case/fig4_rocof_overlay.png, analysis/results/rocof_overlay_runs.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = r"D:\grid-inertia-learning\CASE2"
RES = os.path.join(ROOT, "analysis", "results")
FIG = os.path.join(ROOT, "plots", "rocof_by_case")
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
# 6색 고정 순서 + 선 모양으로 10개 구분 (색만으로 구분하지 않음)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})

d = pd.read_csv(os.path.join(ROOT, "data", "rocof_clean_shuffled.csv"), encoding="utf-8-sig")
W = np.load(os.path.join(RES, "waveforms.npz"))
t = W["t"]
dt = float(np.median(np.diff(t)))
pos = pd.Series(range(len(W["key"])), index=W["key"])

reps = []
for c, g in d.groupby("case_name"):
    g = g[g.rocof_6410_Hz_s < 0].copy()
    g["score"] = (g.E_kin_target_MWs.rank(pct=True) - 0.5).abs() + (g.delta_mw.abs().rank(pct=True) - 0.5).abs()
    reps.append(g.sort_values("score").iloc[0])
reps = pd.DataFrame(reps)
reps["case_no"] = reps.case_name.str.extract(r"case(\d+)").astype(int)[0]
reps = reps.sort_values("E_kin_target_MWs").reset_index(drop=True)      # 범례를 Ek 작은 순으로
reps[["case_name", "batch", "out_file", "dist_type", "delta_mw", "E_kin_target_MWs", "rocof_6410_Hz_s"]].to_csv(
    os.path.join(RES, "rocof_overlay_runs.csv"), index=False, encoding="utf-8-sig")

show = (t >= 0.1) & (t <= 3.9)
fig, ax = plt.subplots(figsize=(16, 7))
ax.axvspan(0.0, 0.5, color="#f3f4f6", lw=0, zorder=0)
ax.text(0.25, 0.99, "CASE1 RoCoF 창\n(외란 후 0~0.5 s)", transform=ax.get_xaxis_transform(), ha="center", va="top",
        fontsize=8.5, color=MUTED)
for i, r in reps.iterrows():
    k = pos[f"{r.batch}|{r.out_file}"]
    rr = savgol_filter(W["fbus"][k].astype(float), 25, 2, deriv=1, delta=dt)
    ax.plot(t[show], rr[show], color=COLORS[i % 6], ls="-" if i < 6 else "--", lw=2,
            label=f"case {r.case_no:<2d} {r.dist_type:<13s}  Ek {r.E_kin_target_MWs / 1e3:5.1f} GW·s   "
                  f"ΔP {r.delta_mw:+6.0f} MW   RoCoF(0~0.5 s) {r.rocof_6410_Hz_s:+.4f}")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlim(0, 4)
ax.set_xlabel("외란 후 시간 [s]")
ax.set_ylabel("모선 6410 RoCoF [Hz/s]")
ax.set_title("case별 대표 런의 RoCoF — 각 case에서 Ek와 |ΔP|가 중앙값에 가장 가까운 주파수 하강 런 1개",
             loc="left", color=INK, fontsize=11)
leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5, title="범례: Ek 작은 순", title_fontsize=8.5,
                prop={"family": "Malgun Gothic", "size": 8.5})
leg.get_frame().set_edgecolor(GRID)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_rocof_overlay.png"))
print(reps[["case_no", "dist_type", "E_kin_target_MWs", "delta_mw", "rocof_6410_Hz_s"]].to_string(index=False))
