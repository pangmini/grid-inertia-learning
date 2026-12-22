"""
60 s 배치(batch60_20261217_103311)의 진동 판정 확인용 파형

  그림 A: 대표 모드 0.1~0.3 Hz, 감쇠비 25 % 이상 (느린 추세가 모드로 잡힌 것으로 의심)
  그림 B: 대표 모드 0.1~0.3 Hz, 감쇠비 15 % 미만 (실제 느린 진동 의심, ACCEPT_FLAG 포함)
  그림 C: 대표 모드 0.42 Hz 이상 (비교용 전기기계 진동)

열 구성 (런마다 한 행)
  (1) 모선 6410·COI 주파수 편차, 0~60 s
  (2) 모선 - COI 주파수 차 (국부·지역 간 진동)
  (3) COI 주파수를 0.1 Hz 고역 통과(2차 Butterworth, 양방향)한 신호 — 검수기가 본 것과 같은 성격의 신호
출력: CASE2/plots/osc60/figA~C.png (src/osc60/에도 복사)
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = r"D:\grid-inertia-learning"
SC = os.path.join(ROOT, "inertia_ml_scenarios")
MAN = os.path.join(SC, "data", "out", "batch60_20261217_103311_multi10cases_N1500", "scenario_manifest.csv")
CSV = os.path.join(SC, "data", "csv_60s", "all_scenarios_60s_20261217_103311_N1500runs.csv")
FIG = os.path.join(ROOT, "CASE2", "plots", "osc60")
SRC = os.path.join(ROOT, "src", "osc60")
os.makedirs(FIG, exist_ok=True)
os.makedirs(SRC, exist_ok=True)
BUS, COI, DIFF, HP = "#257de0", "#f47230", "#00b894", "#6b7280"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})

m = pd.read_csv(MAN, encoding="utf-8-sig")
m = m[m.osc_amplitude_small == 0]
low_hi_z = m[(m.osc_f1_Hz <= 0.31) & (m.osc_zeta1 >= 0.25)]
low_lo_z = m[(m.osc_f1_Hz <= 0.31) & (m.osc_zeta1 < 0.15)]
high = m[m.osc_f1_Hz >= 0.42]


def pick_spread(df, n, col):
    """col 값이 고르게 퍼지도록 n개 선택."""
    df = df.sort_values(col).reset_index(drop=True)
    return df.iloc[np.linspace(0, len(df) - 1, n).round().astype(int)]


groups = {
    "A": ("그림 A. 대표 모드 0.1~0.3 Hz · 감쇠비 25 % 이상 (69런 중 4)", pick_spread(low_hi_z, 4, "osc_zeta1")),
    "B": ("그림 B. 대표 모드 0.1~0.3 Hz · 감쇠비 15 % 미만 (31런 중 4, ACCEPT_FLAG 2 포함)",
          pd.concat([low_lo_z[low_lo_z.inspect_verdict == "ACCEPT_FLAG"].nsmallest(2, "osc_zeta1"),
                     pick_spread(low_lo_z[low_lo_z.inspect_verdict == "ACCEPT"], 2, "osc_f1_Hz")])),
    "C": ("그림 C. 비교용: 대표 모드 0.42 Hz 이상 (213런 중 3, Ek 낮음·중간·높음)", pick_spread(high, 3, "E_kin_target_MWs")),
}
want = set(pd.concat([g for _, g in groups.values()]).out_file)

# 5 GB CSV에서 필요한 런만 읽기
parts = []
for ch in pd.read_csv(CSV, usecols=["out_file", "time", "FREQ_6410", "FREQ_COI", "VOLT_6410"],
                      chunksize=2_000_000, encoding="utf-8-sig"):
    sub = ch[ch.out_file.isin(want)]
    if len(sub):
        parts.append(sub)
W = pd.concat(parts)
assert set(W.out_file) == want, want - set(W.out_file)

sos = None
for key, (title, sel) in groups.items():
    n = len(sel)
    fig, axes = plt.subplots(n, 3, figsize=(16, 2.6 * n + 0.8), sharex=True)
    for i, (_, r) in enumerate(sel.iterrows()):
        g = W[W.out_file == r.out_file].drop_duplicates("time", keep="last").sort_values("time")
        t = g.time.to_numpy() - 1.0
        post = t >= 0
        fb, fc = g.FREQ_6410.to_numpy() * 60e3, g.FREQ_COI.to_numpy() * 60e3       # mHz
        fs = 1.0 / np.median(np.diff(t[post]))
        if sos is None:
            sos = butter(2, 0.1, btype="highpass", fs=fs, output="sos")
        hp = sosfiltfilt(sos, fc[post])
        a1, a2, a3 = axes[i]
        a1.plot(t, fb, color=BUS, lw=1.1, label="모선 6410")
        a1.plot(t, fc, color=COI, lw=1.4, label="COI")
        a2.plot(t, fb - fc, color=DIFF, lw=1)
        a3.plot(t[post], hp, color=HP, lw=1)
        for a in (a1, a2, a3):
            a.axhline(0, color=INK, lw=0.6)
            a.set_xlim(-1, 60)
        f2 = "" if pd.isna(r.osc_f2_Hz) else f", 2차 {r.osc_f2_Hz:.2f} Hz/ζ {r.osc_zeta2 * 100:.0f}%"
        a1.set_title(f"run {r.run_index}  {r.case_name.split('_')[0]} {r.dist_type}  sav{r.base_case}  "
                     f"ΔP {r.delta_mw:+.0f} MW  Ek {r.E_kin_target_MWs / 1e3:.0f} GW·s",
                     loc="left", fontsize=8.5, color=INK)
        a2.set_title(f"대표 모드 {r.osc_f1_Hz:.3f} Hz, ζ {r.osc_zeta1 * 100:.1f}%{f2}  [{r.inspect_verdict}]",
                     loc="left", fontsize=8.5, color=INK)
        a1.set_ylabel("Δf [mHz]")
        if i == 0:
            a1.legend(loc="lower right", fontsize=8, frameon=False)
            a3.set_title("COI, 0.1 Hz 고역 통과 [mHz]", loc="left", fontsize=8.5, color=INK)
            a2.set_title(a2.get_title(loc="left") + "\n모선 - COI [mHz]", loc="left", fontsize=8.5, color=INK)
    for a in axes[-1]:
        a.set_xlabel("외란 후 시간 [s]")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(FIG, f"fig{key}_osc60_{ {'A': 'lowf_overdamped', 'B': 'lowf_lightdamped', 'C': 'highf_reference'}[key]}.png")
    fig.savefig(path)
    plt.close(fig)
    shutil.copy(path, SRC)
    print(key, list(sel.run_index), "->", os.path.basename(path))
