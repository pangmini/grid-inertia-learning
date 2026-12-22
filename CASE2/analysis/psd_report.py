"""Report validation results only. Keep test predictions sealed during feature selection."""
from psd_search import O, X, Y, tr, va, cols, indices, info, base, key, ExtraTreesRegressor, np, pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

screen = pd.read_csv(O / "screen3.csv")
rank = pd.read_csv(O / "top200.csv")
assert len(screen) == screen["mask"].nunique() == 32768
assert rank["mask"].is_unique and rank.MAE.is_monotonic_increasing
assert set(screen["mask"][:128]).issubset(set(rank["mask"]))
winner = int(rank["mask"].iloc[0])
names = [cols[i] for i in indices(winner)]
pd.testing.assert_frame_equal(pd.read_csv(O / ("best_full.csv" if len(rank)==32768 else "best_candidate.csv")),base[key + names],check_exact=False,rtol=1e-12)
print("Evaluated at 200 trees:", len(rank))
print("Selected:", names)
print("Removed:", [n for n in cols if n not in names])
print(rank.iloc[:6,:7].to_string(index=False))
print("Screen winner",screen.iloc[0].to_dict())
print("Screen rank of finalist",screen.index[screen["mask"]==winner][0]+1)
print("M3 and PSD only",rank.loc[rank["mask"].isin([0,32767])].iloc[:,:7].to_string(index=False))

# Per-run absolute errors from each of five independently fitted seeds.
actual = Y[va]
runs = {"Train mean":np.full((5,va.sum()),Y[tr].mean())}
for label,mask in [("M3",32767), ("Candidate",winner)]:
    x=X[:,indices(mask)]
    runs[label]=np.stack([ExtraTreesRegressor(n_estimators=200,random_state=seed,n_jobs=4)
                          .fit(x[tr],Y[tr]).predict(x[va]) for seed in range(2026,2031)])
    assert np.isclose(np.abs(runs[label]-actual).mean(),rank.loc[rank["mask"]==mask,"MAE"].iloc[0])

cases=info.case_name.str.extract(r"case(\d+)_")[0].astype(int).to_numpy()[va]
bycase=pd.DataFrame({"case":cases})
records=[]
for label,pred in runs.items():
    abs_err=np.abs(pred-actual)
    bycase[label]=abs_err.mean(axis=0)
    for seed,e in enumerate(abs_err,2026):
        records.append(dict(model=label,seed=seed,MAE_MWs=e.mean()*1000,RMSE_MWs=np.sqrt(np.mean(e**2))*1000,
                            R2=1-np.mean(e**2)/actual.var(),RelErr_median_pct=np.median(e/actual)*100,
                            RelErr_p95_pct=np.percentile(e/actual,95)*100,over30=(e>30).sum(),within10=(e<=10).sum()))
summary=pd.DataFrame(records)
summary.to_csv(O/"validation_metrics.csv",index=False)
print(summary.groupby("model").mean().round(4).to_string())
bycase=bycase.groupby("case").mean()
bycase["delta"]=bycase.Candidate-bycase.M3
print(bycase.round(3).to_string())
bycase.to_csv(O/"validation_by_case.csv")

fig,axs=plt.subplots(1,2,figsize=(11,5.8),layout="constrained",sharex=True,sharey=True)
fig.suptitle("Voltage PSD feature search   /   Validation, seed 2026",fontsize=15)
for ax,label,count in zip(axs,["M3","Candidate"],[17,len(names)]):
    pred=runs[label][0]
    err=np.abs(pred-actual)
    grid=np.array([130,310])
    ax.fill_between(grid,grid-10,grid+10,color="#def3eb")
    ax.plot(grid,grid,"--",color="#246653",lw=1)
    ax.scatter(actual,pred,c=np.where(err>30,"#cd4c39","#245889"),s=14,alpha=.75)
    ax.set(aspect="equal",xlim=grid,ylim=grid,xlabel="Actual Ek (GW s)",
           title=f"{label}  /  {count} features\nMAE {err.mean():.3f}    Within ±10: {(err<=10).sum()}    Above 30: {(err>30).sum()}")
    ax.grid(alpha=.15)
axs[0].set_ylabel("Predicted Ek (GW s)")
fig.savefig(O/"validation_scatter.png",dpi=150)
