"""Fixed M7 model comparison. Validation ranks models before test scoring."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram, find_peaks
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "data/60s"
O = D / "m7_benchmark/results"
O.mkdir(parents=True, exist_ok=True)
src = D / "전압 PSD.csv"
assert hashlib.sha256(src.read_bytes()).hexdigest() == "70e2e49108afcb8a78917a10806f3bfac7ad27ed4374a9edfaf2549bcaeaf4a7"
base = pd.read_csv(src)
info, labels, split = [pd.read_csv(D / (p+".csv")) for p in ("info","y","split")]
keys = ["batch","out_file"]
assert not base.duplicated(keys).any()
assert all(base[keys].equals(frame[keys]) for frame in (info, labels, split))
assert info.inspect_verdict.isin(["ACCEPT","ACCEPT_FLAG"]).all()
assert (pd.crosstab(info.case_name,split.split)[["train","val","test"]].to_numpy()==[210,45,45]).all()
y = labels.E_kin_target_MWs.to_numpy()/1000
assert np.allclose(y*1000, info.E_kin_target_MWs) and (y>0).all()
sets = {k:np.flatnonzero(split.split.eq(k)) for k in ("train","val","test")}
t = np.load(D/"time.npy").astype(float)-1
pre, post = t < -.001, t >= -.001
fs = 1/np.median(np.diff(t))
waves = np.load(D/"waves.npy", mmap_mode="r")
assert waves.shape[:2]==(len(y),len(t))

def extract_voltage_peaks(
    voltage,
    min_distance=0.05,
    min_ratio=3.0
):

    # 외란 전 평균 대비 전압 변화량
    dv = (
        voltage
        - voltage[:, pre].mean(axis=1, keepdims=True)
    ) * 1000

    # 전압 변화율
    dvdt = np.gradient(
        dv[:, post],
        1 / fs,
        axis=1
    )

    # PSD 계산
    f, P = periodogram(
        detrend(dvdt, axis=1),
        fs=fs,
        window="hann",
        axis=1
    )

    # 탐색 주파수 범위
    band = (f >= 0.4) & (f <= 1.2)

    fb = f[band]
    Pb = P[:, band]

    freq_resolution = fb[1] - fb[0]

    # 포물선 보간
    def refine_peak(row, k):

        if k == 0 or k == len(fb) - 1:
            return fb[k]

        a, b, c = np.log(
            np.maximum(row[k-1:k+2], 1e-300)
        )

        denominator = a - 2*b + c

        if denominator == 0:
            return fb[k]

        shift = 0.5 * (a - c) / denominator

        return fb[k] + shift * freq_resolution

    results = []

    for row in Pb:

        # 첫 번째 Peak
        k1 = np.argmax(row)
        peak1 = refine_peak(row, k1)

        # 대역 내 PSD 중앙값
        median_psd = np.median(row)

        # 국소 최대점 탐색
        peaks, _ = find_peaks(
            row,
            height=min_ratio * median_psd
        )

        # 첫 번째 Peak와 충분히 떨어진 후보만 선택
        candidates = [
            k for k in peaks
            if k != k1
            and abs(refine_peak(row, k) - peak1) >= min_distance
        ]

        # 두 번째 Peak
        if len(candidates) > 0:

            k2 = max(candidates, key=lambda k: row[k])
            peak2 = refine_peak(row, k2)

        else:
            peak2 = np.nan

        results.append([peak1, peak2])

    return np.array(results)

peaks = np.vstack([extract_voltage_peaks(waves[i,:,1].astype(float))
                   for i in np.array_split(np.arange(len(y)),20)])
np.testing.assert_allclose(peaks[:,0],base.osc_peak_V_Hz,rtol=0,atol=1e-6)
X3 = base.drop(columns=keys)
X = X3.copy()
X["osc_peak_V2_Hz"] = np.where(np.isnan(peaks[:,1]),0.,peaks[:,1])
assert X.shape==(3000,18) and np.isfinite(X).all().all()
for name, ids in sets.items():
    print(name,len(ids),"missing P2",np.isnan(peaks[ids,1]).sum(),flush=True)
pd.concat([base[keys],X],axis=1).to_csv(O.parent/"M7.csv",index=False,encoding="utf-8-sig")

def estimators(seed):
    tree = dict(n_estimators=200,n_jobs=4,random_state=seed)
    boost = dict(n_estimators=500,learning_rate=.05,n_jobs=4,random_state=seed)
    return {
        "M3_ExtraTrees":ExtraTreesRegressor(**tree),
        "ExtraTrees":ExtraTreesRegressor(**tree),
        "RandomForest":RandomForestRegressor(**tree),
        "Ridge":make_pipeline(StandardScaler(),Ridge(alpha=1)),
        "SVR":make_pipeline(StandardScaler(),SVR(C=100,epsilon=1)),
        "CatBoost":CatBoostRegressor(iterations=500,depth=6,learning_rate=.05,random_seed=seed,
                                      thread_count=4,verbose=False,allow_writing_files=False),
        "XGBoost":XGBRegressor(**boost,max_depth=5,subsample=.85,colsample_bytree=.9),
        "LightGBM":LGBMRegressor(**boost,num_leaves=31,subsample=.85,subsample_freq=1,
                                 colsample_bytree=.9,verbosity=-1)
    }

members = ["ExtraTrees","CatBoost","XGBoost","LightGBM"]
def predict(train, ids, subset=None):
    runs = {}
    for seed in range(2026,2031):
        out = {"Mean":np.full(len(ids),y[train].mean())}
        for name,model in estimators(seed).items():
            if subset and name not in subset:
                continue
            features = X3 if name=="M3_ExtraTrees" else X
            model.fit(features.iloc[train],y[train])
            out[name]=model.predict(features.iloc[ids])
        if all(k in out for k in members):
            out["Ensemble"]=np.mean([out[k] for k in members],axis=0)
        for k,v in out.items():
            runs.setdefault(k,[]).append(v)
        print("fitted",len(train),seed,flush=True)
    return {k:np.stack(v) for k,v in runs.items()}

rows=[]
def score(name,ids,pred):
    truth=y[ids]
    for k,runs in pred.items():
        for seed,p in enumerate(runs,2026):
            e=np.abs(p-truth)
            rows.append(dict(model=k,split=name,seed=seed,MAE_MWs=e.mean()*1000,
                RMSE_MWs=np.sqrt(np.mean(e**2))*1000,R2=1-np.mean(e**2)/np.var(truth),
                RelErr_median_pct=np.median(e/truth)*100,RelErr_p95_pct=np.percentile(e/truth,95)*100,
                Within10_pct=100*np.mean(e<=10),Over30=(e>30).sum(),Pred_SD=p.std(),True_SD=truth.std()))
    return pd.DataFrame(rows).query("split==@name").groupby("model").mean(numeric_only=True).sort_values("MAE_MWs")

pred=predict(sets["train"],np.arange(len(y)))
np.savez_compressed(O/"predictions.npz",**pred)
def select(ids):
    return {k:p[:,ids] for k,p in pred.items()}
train=score("train",sets["train"],select(sets["train"]))
val=score("val",sets["val"],select(sets["val"]))
winner=val.drop(index=["Mean","M3_ExtraTrees"]).index[0]
print("Validation choice",winner,flush=True)
val.to_csv(O/"validation.csv")
ids=sets["test"]
test=score("test",ids,select(ids))
metrics=pd.DataFrame(rows)
metrics.to_csv(O/"metrics.csv",index=False)
summary=test.copy().drop(columns="seed")
summary["train_MAE"]=train.MAE_MWs/1000
summary["val_MAE"]=val.MAE_MWs/1000
summary["test_MAE"]=test.MAE_MWs/1000
summary["test_SD"]=metrics.query("split=='test'").groupby("model").MAE_MWs.std()/1000
summary["test_RMSE"]=test.RMSE_MWs/1000
summary.to_csv(O/"summary.csv")
print(summary[["train_MAE","val_MAE","test_MAE","test_SD","test_RMSE","R2","Within10_pct","Over30"]].round(4).to_string(),flush=True)
err={k:np.abs(p[:,ids]-y[ids]).mean(axis=0) for k,p in pred.items()}
ix=np.random.default_rng(2026).integers(len(ids),size=(2000,len(ids)))
ci=[]
for k,e in err.items():
    delta=err[winner]-e
    lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
    ci.append([winner,k,delta.mean(),lo,hi])
ci=pd.DataFrame(ci,columns=["candidate","vs","delta","lo","hi"])
ci.to_csv(O/"paired.csv",index=False)
print(ci.round(4).to_string(index=False),flush=True)
case=info.case_name.str.extract(r"case(\d+)_")[0].astype(int).to_numpy()
for label,g in [("case",case),("dist_type",info.dist_type.to_numpy()),("base_case",info.base_case.to_numpy())]:
    table=pd.DataFrame(err).groupby(g[ids]).mean()
    table.to_csv(O/(label+".csv"))
    if label=="case": print(table[["M3_ExtraTrees","ExtraTrees",winner]].round(3),flush=True)
res=pd.DataFrame({k:(p[:,ids]-y[ids]).mean(axis=0) for k,p in pred.items()})
res.groupby(pd.qcut(y[ids],5),observed=True).mean().to_csv(O/"bias.csv")
fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
summary[["val_MAE","test_MAE"]].plot.barh(ax=ax[0],color=["#91b4ce","#06685f"])
ax[0].invert_yaxis()
ax[0].set_xlabel("MAE [GW s]")
p=pred[winner][0,ids]
lim=[min(p.min(),y[ids].min())-5,max(p.max(),y[ids].max())+5]
ax[1].plot(lim,lim,"k--",lw=1)
ax[1].scatter(y[ids],p,s=14,c=np.where(abs(y[ids]-p)>30,"crimson","#16688a"),alpha=.7)
ax[1].set(xlim=lim,ylim=lim,aspect="equal",title=winner+" | Test | Seed 2026",xlabel="Actual Ek [GW s]",ylabel="Predicted Ek [GW s]")
fig.savefig(O/"comparison.png",dpi=150)
subset={"M3_ExtraTrees","ExtraTrees",winner}
if winner=="Ensemble": subset.update(members)
groups=[]
for name,hold in [("case7-10",case>=7),("base6.5",info.base_case.eq(6.5).to_numpy())]:
    test_ids=np.flatnonzero(hold)
    forecast=predict(np.flatnonzero(~hold),test_ids,subset)
    for model,runs in forecast.items():
        groups.append([name,model,len(test_ids),np.abs(runs-y[test_ids]).mean()])
groups=pd.DataFrame(groups,columns=["holdout","model","N","MAE"])
groups.to_csv(O/"groups.csv",index=False)
print(groups.to_string(index=False))

