"""
정제 데이터셋(17,337런) 물리 법칙 점검 그림

입력 : CASE2/data/rocof_clean_shuffled.csv
       inertia_ml_scenarios/data/validation/validation_runs_graded.csv
       CASE2/analysis/results/{nadir_recovery_runs.csv, waveforms.npz}  (nadir_recovery_check.py 결과)
출력 : CASE2/plots/data_check/fig1~fig5.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = r"D:\grid-inertia-learning"
RES = os.path.join(ROOT, "CASE2", "analysis", "results")
FIG = os.path.join(ROOT, "CASE2", "plots", "data_check")
os.makedirs(FIG, exist_ok=True)
F0 = 60.0
BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})

clean = pd.read_csv(os.path.join(ROOT, "CASE2", "data", "rocof_clean_shuffled.csv"), encoding="utf-8-sig")
V = pd.read_csv(os.path.join(ROOT, "inertia_ml_scenarios", "data", "validation", "validation_runs_graded.csv"),
                encoding="utf-8-sig")
clean["bk"] = clean.batch.str.split("_N").str[0]
V["bk"] = V.batch.str.replace("batch_", "", regex=False).str.split("_multi").str[0]
d = clean.merge(V.drop(columns=["batch", "case_name", "base_case", "dist_type", "delta_mw", "E_kin_target_MWs", "grade"]),
                on=["bk", "out_file"], how="left", validate="1:1")
assert len(d) == len(clean) and d.swing_ratio.notna().sum() > 0
nr = pd.read_csv(os.path.join(RES, "nadir_recovery_runs.csv"), encoding="utf-8-sig")
d = d.merge(nr, on=["batch", "out_file"], validate="1:1")
W = np.load(os.path.join(RES, "waveforms.npz"))
t = W["t"]
idx = pd.Series(range(len(W["key"])), index=W["key"])
d["w"] = idx.loc[d.batch + "|" + d.out_file].to_numpy()
P, Wn = d.grade == "PASS", d.grade == "WARN"
N = len(d)


def note(ax, text):
    ax.text(0.01, 0.99, text, transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=MUTED)


# ---------------------------------------------------------------- fig1 외란 종류별 주파수 파형
types = ["gen_trip", "dual_gen_trip", "line_gen_trip", "re_trip", "load_step", "load_ramp"]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
rng = np.random.default_rng(0)
for ax, ty in zip(axes.flat, types):
    sub = d[d.dist_type == ty]
    F = W["fcoi"][sub.w.to_numpy()]
    for i in rng.choice(len(F), size=min(60, len(F)), replace=False):
        ax.plot(t, F[i], color=MUTED, lw=0.5, alpha=0.35)
    lo, med, hi = np.percentile(F, [5, 50, 95], axis=0)
    ax.fill_between(t, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(t, med, color=BLUE, lw=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title(f"{ty}  (n={len(sub):,})", fontsize=10, color=INK, loc="left")
    ax.set_xlim(-0.05, 4.0)
for ax in axes[1]:
    ax.set_xlabel("외란 후 시간 [s]")
for ax in axes[:, 0]:
    ax.set_ylabel("COI 주파수 편차 [Hz]")
fig.suptitle("그림 1. 외란 종류별 COI 주파수 파형 — 회색: 무작위 60런, 파랑: 중앙값과 5~95% 범위", x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_waveforms_by_type.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig2 스윙 방정식과 외란 방향
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
s = d.swing_ratio.notna()
for m, c, lab in [(P & s, BLUE, "PASS"), (Wn & s, ORANGE, "WARN")]:
    a1.scatter(d.E_kin_target_MWs[m] / 1e3, d.Ek_dyn_MWs[m] / 1e3, s=4, color=c, alpha=0.35, lw=0, label=f"{lab} (n={int(m.sum()):,})")
lim = np.array([d.E_kin_target_MWs.min(), d.E_kin_target_MWs.max()]) / 1e3
a1.plot(lim, lim, color=INK, lw=1)
a1.plot(lim, lim * 1.1, color=INK, lw=0.8, ls="--")
a1.plot(lim, lim * 0.9, color=INK, lw=0.8, ls="--")
a1.set_xlabel("정답 라벨 Ek [GW·s]")
a1.set_ylabel("스윙 방정식으로 역산한 Ek_dyn [GW·s]")
a1.set_title("(a) 라벨 정합: Ek_dyn = f0·P_IMBAL / (2·dF_COI/dt)", loc="left", fontsize=10, color=INK)
r = d.swing_ratio[s]
note(a1, f"실선 y=x, 점선 ±10%   비율 중앙값 {r.median():.3f}, 5~95% {r.quantile(.05):.3f}~{r.quantile(.95):.3f}\n"
         f"스윙 비율을 계산하지 못한 런 {int((~s).sum()):,}건")
a1.legend(loc="lower right", frameon=False, markerscale=3)

for m, c, lab in [(P, BLUE, "PASS"), (Wn, ORANGE, "WARN")]:
    a2.scatter(d.p_imb_t0_mw[m], d.dfcoi_100ms_hz[m] * 1e3, s=4, color=c, alpha=0.35, lw=0, label=lab)
a2.axhline(0, color=INK, lw=0.8)
a2.axvline(0, color=INK, lw=0.8)
a2.set_xlabel("외란 직후 불평형 P_IMBAL(t0+) [MW]  (+: 발전 > 부하)")
a2.set_ylabel("외란 후 0~100 ms COI 주파수 변화 [mHz]")
a2.set_title("(b) 외란 방향: 불평형 부호 = 주파수 변화 부호", loc="left", fontsize=10, color=INK)
wrong = int((np.sign(d.p_imb_t0_mw) * np.sign(d.dfcoi_100ms_hz) < 0).sum())
note(a2, f"2·4사분면(부호 반대) {wrong}건 / {N:,}건")
a2.legend(loc="lower right", frameon=False, markerscale=3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_swing_and_direction.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig3 경계값 분포
fig, ax = plt.subplots(1, 4, figsize=(15, 4))
items = [
    (d.bound_ratio_max, 1.2, "자유낙하 상한 대비 최대 비율", "(a) 에너지 보존: Δf ≤ 자유낙하 상한"),
    (d.max_df_coi_hz.abs(), 1.0, "최대 |Δf_COI| [Hz]", "(b) 주파수 편차 ≤ 1 Hz"),
    (d.v_min, 0.85, "VOLT_6410 최솟값 [pu]", "(c) 전압 하한 0.85 pu"),
    (d.v_max, 1.15, "VOLT_6410 최댓값 [pu]", "(d) 전압 상한 1.15 pu"),
]
for a, (x, th, xl, ti) in zip(ax, items):
    a.hist(x.dropna(), bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    a.axvline(th, color=ORANGE, lw=2)
    a.set_xlabel(xl)
    a.set_title(ti, loc="left", fontsize=10, color=INK)
    over = int((x > th).sum()) if th != 0.85 else int((x < th).sum())
    note(a, f"주황선 기준, 위반 {over}건")
ax[0].set_ylabel("런 수")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_bounds.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig4 nadir 시각과 회복 비율
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
bins = np.linspace(0, 4.05, 55)
a1.hist(d.coi_nadir_t, bins=bins, color=BLUE, alpha=0.85, label="COI", edgecolor="white", linewidth=0.4)
a1.hist(d.bus_nadir_t, bins=bins, histtype="step", color=ORANGE, lw=2, label="모선 6410")
a1.axvline(4.0, color=INK, lw=1, ls="--")
a1.set_xlabel("외란 후 nadir 시각 [s]")
a1.set_ylabel("런 수")
a1.set_title("(a) nadir 시각 — 점선은 시뮬레이션 끝(외란 후 4 s)", loc="left", fontsize=10, color=INK)
end = (d.coi_nadir_t >= 3.95).mean() * 100
note(a1, f"COI nadir가 마지막 0.05 s에 있는 런(아직 하강 중) {end:.1f}%")
a1.legend(frameon=False, loc="center left")
b2 = np.linspace(-0.05, 1.0, 43)
a2.hist(d.coi_rec_frac.clip(-0.05, 1), bins=b2, color=BLUE, alpha=0.85, label="COI", edgecolor="white", linewidth=0.4)
a2.hist(d.bus_rec_frac.clip(-0.05, 1), bins=b2, histtype="step", color=ORANGE, lw=2, label="모선 6410")
a2.axvline(0.5, color=INK, lw=1, ls="--")
a2.set_xlabel("끝(5 s)까지의 회복 비율 = (nadir - 끝값) / nadir")
a2.set_title("(b) 회복 비율 — 1이면 원래 주파수까지 회복", loc="left", fontsize=10, color=INK)
note(a2, f"50% 이상 회복: COI {(d.coi_rec_frac >= .5).mean()*100:.1f}%, 모선 {(d.bus_rec_frac >= .5).mean()*100:.1f}%")
a2.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_nadir_recovery.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig5 단조성: 같은 Ek에서 |ΔP|가 크면 더 깊이 떨어짐
fig, a = plt.subplots(figsize=(7.5, 5))
x = d.p_imb_t0_mw.abs() / (d.E_kin_target_MWs / 1e3)
y = d.max_df_coi_hz.abs()
m = d.p_imb_t0_mw.abs() >= 30
hb = a.hexbin(x[m], y[m], gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
a.set_xlabel("|P_IMBAL(t0+)| / Ek  [MW / GW·s]")
a.set_ylabel("5 s 안 최대 |Δf_COI| [Hz]")
a.set_title("그림 5. 불평형/관성이 클수록 주파수가 더 크게 벗어남", loc="left", fontsize=10, color=INK)
rho = pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman")
note(a, f"|P_IMBAL| ≥ 30 MW, n={int(m.sum()):,}, 스피어만 순위상관 {rho:.3f}")
fig.colorbar(hb, ax=a, label="런 수 (로그)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig5_monotonic.png"))
plt.close(fig)

print("swing_ratio 중앙값", round(r.median(), 4), "±10% 밖", int(((r < .9) | (r > 1.1)).sum()))
print("방향 반대", wrong, " 상한 초과", int((d.bound_ratio_max > 1.2).sum()), " |df|>1", int((y > 1).sum()),
      " V<0.85", int((d.v_min < .85).sum()), " V>1.15", int((d.v_max > 1.15).sum()), " rho", round(rho, 3))
print("방향 반대 런:", d.loc[np.sign(d.p_imb_t0_mw) * np.sign(d.dfcoi_100ms_hz) < 0, ["dist_type", "grade", "p_imb_t0_mw", "dfcoi_100ms_hz", "warn_direction"]].to_string())
