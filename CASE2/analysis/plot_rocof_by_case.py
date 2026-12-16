"""
시나리오(case)별 대표 RoCoF 곡선과 '관성 큼/작음' 판별력

입력 : CASE2/data/rocof_clean_shuffled.csv, CASE2/analysis/results/waveforms.npz
출력 : CASE2/plots/rocof_by_case/fig1~fig3.png, CASE2/analysis/results/rocof_auc_by_case.csv

정의
  RoCoF(t)   : 모선 6410 주파수[Hz]를 Savitzky-Golay(창 0.2 s, 2차)로 미분한 순시 기울기 [Hz/s]
  방향 RoCoF : RoCoF(t) × 외란 방향 부호. 양수 = 60 Hz에서 멀어지는 쪽
               (방향 부호 = 데이터셋의 rocof_6410_Hz_s 부호, 파형만으로 계산되는 값)
  관성 구간  : case 안에서 Ek 하위 1/3 = 낮음, 상위 1/3 = 높음
  ΔP 맞춤   : case 안에서 |ΔP|가 40~60 백분위인 런만 (분석용. 실계통에서는 ΔP를 모름)
  AUC        : |방향 RoCoF|만으로 '관성 낮음'과 '관성 높음'을 가르는 능력. 0.5 = 무작위, 1 = 완벽
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.metrics import roc_auc_score

ROOT = r"D:\grid-inertia-learning\CASE2"
RES = os.path.join(ROOT, "analysis", "results")
FIG = os.path.join(ROOT, "plots", "rocof_by_case")
os.makedirs(FIG, exist_ok=True)
LOW, MID, HIGH = "#f47230", "#9aa3ae", "#257de0"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})

d = pd.read_csv(os.path.join(ROOT, "data", "rocof_clean_shuffled.csv"), encoding="utf-8-sig")
W = np.load(os.path.join(RES, "waveforms.npz"))
t = W["t"]
dt = float(np.median(np.diff(t)))
pos = pd.Series(range(len(W["key"])), index=W["key"])
d["w"] = pos.loc[d.batch + "|" + d.out_file].to_numpy()
R = savgol_filter(W["fbus"].astype(float), window_length=25, polyorder=2, deriv=1, delta=dt, axis=1)
sign = np.sign(d.rocof_6410_Hz_s.to_numpy())
sign[sign == 0] = 1
Rdir = R[d.w.to_numpy()] * sign[:, None]          # d의 행 순서와 맞춘 방향 RoCoF
show = (t >= 0.1) & (t <= 3.9)                     # 미분 창이 외란 시점·끝에 걸리는 구간 제외
d["Ek_GWs"] = d.E_kin_target_MWs / 1e3
d["absdp"] = d.delta_mw.abs()

cases = sorted(d.case_name.unique(), key=lambda s: int(s.split("_")[0][4:]))
label = {c: c.split("_", 1)[0].replace("case", "case ") + "  " + c.split("_", 1)[1] for c in cases}
d["tier"] = ""
d["dp_match"] = False
for c in cases:
    m = d.case_name == c
    q1, q2 = d.loc[m, "Ek_GWs"].quantile([1 / 3, 2 / 3])
    d.loc[m, "tier"] = np.where(d.loc[m, "Ek_GWs"] <= q1, "low", np.where(d.loc[m, "Ek_GWs"] >= q2, "high", "mid"))
    lo, hi = d.loc[m, "absdp"].quantile([0.4, 0.6])
    d.loc[m, "dp_match"] = d.loc[m, "absdp"].between(lo, hi)


def auc(mask, x):
    lab = d.loc[mask, "tier"]
    sel = lab.isin(["low", "high"]).to_numpy()
    y = (lab[sel] == "low").astype(int)
    return roc_auc_score(y, x[mask.to_numpy()][sel]) if y.nunique() == 2 else np.nan


# ---------------------------------------------------------------- fig1 case별 대표 RoCoF 곡선 (ΔP 맞춤)
fig, axes = plt.subplots(2, 5, figsize=(17, 7), sharex=True)
for ax, c in zip(axes.flat, cases):
    m = (d.case_name == c) & d.dp_match
    for tier, col, lw in [("high", HIGH, 2), ("mid", MID, 1.4), ("low", LOW, 2)]:
        mm = (m & (d.tier == tier)).to_numpy()
        if mm.sum() < 5:
            continue
        lo, med, hi = np.percentile(Rdir[mm][:, show], [25, 50, 75], axis=0)
        if tier != "mid":
            ax.fill_between(t[show], lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(t[show], med, color=col, lw=lw)
    ax.axhline(0, color=INK, lw=0.8)
    lo, hi = d.loc[d.case_name == c, "absdp"].quantile([0.4, 0.6])
    ax.set_title(label[c], loc="left", fontsize=9.5, color=INK)
    ax.text(0.98, 0.97, f"|ΔP| {lo:.0f}~{hi:.0f} MW\nn={int(m.sum())}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
for ax in axes[1]:
    ax.set_xlabel("외란 후 시간 [s]")
for ax in axes[:, 0]:
    ax.set_ylabel("방향 RoCoF [Hz/s]\n(+ = 60 Hz에서 멀어짐)")
hs = [plt.Line2D([], [], color=HIGH, lw=2), plt.Line2D([], [], color=MID, lw=1.4), plt.Line2D([], [], color=LOW, lw=2)]
fig.legend(hs, ["관성 높음 (case 안 상위 1/3)", "중간", "관성 낮음 (하위 1/3)"], loc="upper right", ncol=3, frameon=False)
fig.suptitle("그림 1. case별 대표 RoCoF 곡선 — 모선 6410, 외란 크기를 비슷하게 맞춘 런(|ΔP| 40~60 백분위)의 중앙값, 띠는 25~75%",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(FIG, "fig1_rocof_curves_by_case.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig2 RoCoF(1.0~1.5 s) 대 Ek, |ΔP|로 색칠
fig, axes = plt.subplots(2, 5, figsize=(17, 7))
for ax, c in zip(axes.flat, cases):
    m = d.case_name == c
    sc = ax.scatter(d.loc[m, "Ek_GWs"], d.loc[m, "rocof_6410_Hz_s"].abs(), c=d.loc[m, "absdp"], cmap="Blues",
                    vmin=0, vmax=d.absdp.quantile(0.98), s=5, lw=0)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(label[c], loc="left", fontsize=9.5, color=INK)
    a_all = auc(m, d.rocof_6410_Hz_s.abs().to_numpy())
    a_dp = auc(m & d.dp_match, d.rocof_6410_Hz_s.abs().to_numpy())
    ax.text(0.02, 0.03, f"AUC {a_all:.2f} (ΔP 모름)\nAUC {a_dp:.2f} (ΔP 맞춤)", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
for ax in axes[1]:
    ax.set_xlabel("정답 Ek [GW·s]")
for ax in axes[:, 0]:
    ax.set_ylabel("|RoCoF| 외란 후 0~0.5 s [Hz/s] (로그)")
fig.colorbar(sc, ax=axes, label="|ΔP| [MW]", shrink=0.8, pad=0.01)
fig.suptitle("그림 2. RoCoF 값과 관성의 관계 — 색이 같은(ΔP가 비슷한) 점끼리는 Ek가 클수록 |RoCoF|가 작다",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.savefig(os.path.join(FIG, "fig2_rocof_vs_ek_by_case.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig3 시점별 판별력 (AUC)
rows = []
tt = np.where(show)[0][::3]
for c in cases:
    m = d.case_name == c
    for k in tt:
        x = np.abs(Rdir[:, k])
        rows.append({"case": c, "t": t[k], "auc_no_dp": auc(m, x), "auc_dp_matched": auc(m & d.dp_match, x)})
A = pd.DataFrame(rows)
summary = pd.DataFrame({
    "case": cases,
    "n": [int((d.case_name == c).sum()) for c in cases],
    "auc_rocof_0to0.5s_no_dp": [auc(d.case_name == c, d.rocof_6410_Hz_s.abs().to_numpy()) for c in cases],
    "auc_rocof_0to0.5s_dp_matched": [auc((d.case_name == c) & d.dp_match, d.rocof_6410_Hz_s.abs().to_numpy()) for c in cases],
    "best_t_no_dp": [A[A.case == c].sort_values("auc_no_dp").t.iloc[-1] for c in cases],
    "best_auc_no_dp": [A[A.case == c].auc_no_dp.max() for c in cases],
})
summary.round(3).to_csv(os.path.join(RES, "rocof_auc_by_case.csv"), index=False, encoding="utf-8-sig")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for c in cases:
    s = A[A.case == c]
    a1.plot(s.t, s.auc_no_dp, color=MUTED, lw=1, alpha=0.8)
    a2.plot(s.t, s.auc_dp_matched, color=MUTED, lw=1, alpha=0.8)
for a, col, ti in [(a1, "auc_no_dp", "(a) ΔP를 모를 때 (실사용 조건)"), (a2, "auc_dp_matched", "(b) 외란 크기를 맞췄을 때 (분석용)")]:
    med = A.groupby("t")[col].median()
    a.plot(med.index, med.values, color=HIGH, lw=2.5, label="10개 case 중앙값")
    a.axhline(0.5, color=INK, lw=0.8, ls="--")
    a.set_ylim(0.3, 1.02)
    a.set_xlabel("RoCoF를 읽는 시점 (외란 후 s)")
    a.set_title(ti, loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, loc="lower right")
a1.set_ylabel("AUC: |RoCoF|로 관성 낮음/높음 구분")
a1.text(0.01, 0.99, "회색 = case별, 점선 0.5 = 무작위 추측", transform=a1.transAxes, va="top", fontsize=8.5, color=MUTED)
fig.suptitle("그림 3. 어느 시점의 RoCoF가 관성 크기를 가장 잘 구분하는가 — 모선 6410, 각 case 안의 하위 1/3 대 상위 1/3",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(FIG, "fig3_auc_by_time.png"))
plt.close(fig)

print(summary.round(3).to_string(index=False))
print("\n시점별 AUC 중앙값 (ΔP 모름):", A.groupby("t").auc_no_dp.median().round(3).iloc[::6].to_dict())
print("시점별 AUC 중앙값 (ΔP 맞춤):", A.groupby("t").auc_dp_matched.median().round(3).iloc[::6].to_dict())
