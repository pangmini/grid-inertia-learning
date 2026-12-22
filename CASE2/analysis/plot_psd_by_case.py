"""
case별 대표 3런(관성 낮음·중간·높음)의 주파수 PSD

대표 런 : case 안에서 가장 많은 외란 종류이면서 |ΔP|가 40~60 백분위인 런 중
          Ek가 10·50·90 백분위에 가장 가까운 런 (외란 크기를 맞추고 관성만 다르게)
신호    : 모선 6410 주파수 편차 [mHz], 외란 후 0~4 s (481점, 120 Hz)
          선형 추세 제거 → Hann 창 → 주기도(periodogram), 표시용 0 채움 nfft=4096
해상도  : 기록 길이 4 s → 주파수 해상도 1/4 s = 0.25 Hz. 0.25 Hz 아래는 구분되지 않는다.
출력    : CASE2/plots/psd/fig1_psd_by_case.png, fig2_waveforms_of_psd_runs.png
          CASE2/analysis/results/psd_representative_runs.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.signal import periodogram, detrend

ROOT = r"D:\grid-inertia-learning\CASE2"
RES = os.path.join(ROOT, "analysis", "results")
FIG = os.path.join(ROOT, "plots", "psd")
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
fs = 1.0 / float(np.median(np.diff(t)))
pos = pd.Series(range(len(W["key"])), index=W["key"])
win = (t >= 0.0) & (t <= 4.0)

cases = sorted(d.case_name.unique(), key=lambda s: int(s.split("_")[0][4:]))
reps = []
for c in cases:
    g = d[d.case_name == c]
    ty = g.dist_type.value_counts().index[0]
    g = g[g.dist_type == ty]
    lo, hi = g.delta_mw.abs().quantile([0.4, 0.6])
    g = g[g.delta_mw.abs().between(lo, hi)]
    for tier, q in [("low", 0.1), ("mid", 0.5), ("high", 0.9)]:
        target = g.E_kin_target_MWs.quantile(q)
        r = g.loc[(g.E_kin_target_MWs - target).abs().idxmin()].copy()
        r["tier"] = tier
        reps.append(r)
reps = pd.DataFrame(reps)


def psd(row):
    x = W["fbus"][pos[f"{row.batch}|{row.out_file}"]][win].astype(float) * 1e3      # mHz
    f, p = periodogram(detrend(x, type="linear"), fs=fs, window="hann", nfft=4096, scaling="density")
    return f, p, x


peaks = []
fig, axes = plt.subplots(2, 5, figsize=(17, 7.2), sharex=True)
for ax, c in zip(axes.flat, cases):
    sub = reps[reps.case_name == c]
    for _, r in sub.iterrows():
        f, p, _ = psd(r)
        band = (f >= 0.25) & (f <= 5)
        fpk = f[band][np.argmax(p[band])]
        peaks.append({"case_name": c, "tier": r.tier, "peak_Hz": fpk})
        col = {"low": LOW, "mid": MID, "high": HIGH}[r.tier]
        ax.semilogy(f, p, color=col, lw=1.8 if r.tier != "mid" else 1.3,
                    label=f"Ek {r.E_kin_target_MWs / 1e3:.0f} GW·s, 정점 {fpk:.2f} Hz")
    ax.axvspan(0, 0.25, color="#f3f4f6", lw=0, zorder=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))
    ax.set_xlim(0, 5)
    r0 = sub.iloc[0]
    ax.set_title(f"case {c.split('_')[0][4:]}  {c.split('_', 1)[1]}", loc="left", fontsize=9.5, color=INK)
    ax.text(0.98, 0.97, f"{r0.dist_type}, |ΔP| 약 {sub.delta_mw.abs().mean():.0f} MW", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
for ax in axes[1]:
    ax.set_xlabel("주파수 [Hz]")
for ax in axes[:, 0]:
    ax.set_ylabel("PSD [mHz² / Hz]")
hs = [plt.Line2D([], [], color=c, lw=2) for c in (LOW, MID, HIGH)]
fig.legend(hs, ["관성 낮음 (Ek 10 백분위)", "중간 (50)", "관성 높음 (90)"], loc="upper right", ncol=3, frameon=False)
fig.suptitle("모선 6410 주파수 편차의 PSD — case별 대표 3런 (같은 외란 종류, 비슷한 |ΔP|), 외란 후 0~4 s, "
             "회색 구간(< 0.25 Hz)은 해상도 미만", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(FIG, "fig1_psd_by_case.png"))
plt.close(fig)

# 같은 런의 시간 파형 (스펙트럼을 해석하기 위한 참고)
fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True)
for ax, c in zip(axes.flat, cases):
    for _, r in reps[reps.case_name == c].iterrows():
        _, _, x = psd(r)
        col = {"low": LOW, "mid": MID, "high": HIGH}[r.tier]
        ax.plot(t[win], x, color=col, lw=1.6 if r.tier != "mid" else 1.1)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title(f"case {c.split('_')[0][4:]}  {c.split('_', 1)[1]}", loc="left", fontsize=9.5, color=INK)
for ax in axes[1]:
    ax.set_xlabel("외란 후 시간 [s]")
for ax in axes[:, 0]:
    ax.set_ylabel("주파수 편차 [mHz]")
fig.legend(hs, ["관성 낮음", "중간", "관성 높음"], loc="upper right", ncol=3, frameon=False)
fig.suptitle("PSD에 쓴 대표 런의 시간 파형 — 모선 6410", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(FIG, "fig2_waveforms_of_psd_runs.png"))
plt.close(fig)

out = reps[["case_name", "tier", "dist_type", "delta_mw", "E_kin_target_MWs", "batch", "out_file"]].merge(
    pd.DataFrame(peaks), on=["case_name", "tier"])
out.to_csv(os.path.join(RES, "psd_representative_runs.csv"), index=False, encoding="utf-8-sig")
print(out[["case_name", "tier", "dist_type", "delta_mw", "E_kin_target_MWs", "peak_Hz"]].round(2).to_string(index=False))
