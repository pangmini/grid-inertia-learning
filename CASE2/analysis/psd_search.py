from pathlib import Path
import os, hashlib, time, sys
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor

D=Path(__file__).resolve().parents[1]/"data"/"60s"
O=D/"psd_search"
O.mkdir(exist_ok=True)
src=D/"전압 PSD.csv"
assert hashlib.sha256(src.read_bytes()).hexdigest()=="70e2e49108afcb8a78917a10806f3bfac7ad27ed4374a9edfaf2549bcaeaf4a7"
key=["batch","out_file"]
base=pd.read_csv(src)
s,y,info=[pd.read_csv(D/(i+".csv")) for i in ["split","y","info"]]
assert all(f[key].equals(base[key]) for f in (s,y,info)) and not base.duplicated(key).any()
assert info.inspect_verdict.isin(["ACCEPT","ACCEPT_FLAG"]).all()
assert np.allclose(info.E_kin_target_MWs,y.E_kin_target_MWs)
assert (pd.crosstab(info.case_name,s.split)[["train","val","test"]].to_numpy()==[210,45,45]).all()
cols=base.columns[2:].tolist()
assert cols[-2:]==["osc_peak_V_Hz","osc_peak_V_prom"] and len(cols)==17
def indices(mask):
    return [j for j in range(15) if mask & (1<<j)]+[15,16]
X=base[cols].to_numpy()
Y=y.E_kin_target_MWs.to_numpy()/1000
assert np.isfinite(X).all() and np.isfinite(Y).all() and (Y>0).all()
tr=(s.split=="train").to_numpy()
va=(s.split=="val").to_numpy()
def evaluate(args):
    mask,n=args
    z=X[:,indices(mask)]
    a,b=z[tr],z[va]
    err=[]
    for seed in range(2026,2031):
        model=ExtraTreesRegressor(n_estimators=n,random_state=seed,n_jobs=1)
        err.append(model.fit(a,Y[tr]).predict(b)-Y[va])
    err=np.array(err)
    mae=np.abs(err).mean(axis=1)
    return [mask,len(indices(mask)),mae.mean(),mae.std(ddof=1),np.sqrt((err**2).mean(axis=1)).mean(),1-(err**2).mean()/Y[va].var(),(np.abs(err)>30).sum(axis=1).mean(),*mae]

def stage(pool,masks,n,label):
    start=time.time()
    path=O/(label+".log")
    rows=[list(map(float,l.split())) for l in path.read_text().splitlines()] if path.exists() else []
    done={int(row[0]) for row in rows}
    jobs=[(m,n) for m in masks if m not in done]
    with path.open("a") as f:
        for row in pool.map(evaluate,jobs,chunksize=8 if n<100 else 1):
            rows.append(row)
            print(*row,file=f,flush=True)
            if len(rows)%(1024 if n<100 else 32)==0:
                print(label,len(rows),round(time.time()-start,1),flush=True)
    wanted=set(masks)
    df=pd.DataFrame([r for r in rows if int(r[0]) in wanted],columns=["mask","count","MAE","SD","RMSE","R2","over30",*range(2026,2031)])
    df["mask"]=df["mask"].astype(int)
    assert set(df["mask"])==set(masks) and not df["mask"].duplicated().any()
    df=df.sort_values(["MAE","count","mask"])
    df["features"]=["|".join(cols[j] for j in indices(m)) for m in df["mask"]]
    if wanted.issuperset(done):
        df.to_csv(O/(label+".csv"),index=False,encoding="utf-8-sig")
    print(df.head(3).to_string(index=False),flush=True)
    return df

if __name__=="__main__":
    print("train mean MAE",abs(Y[va]-Y[tr].mean()).mean(),flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        screen=stage(pool,np.random.default_rng(2026).permutation(32768).tolist(),3,"screen3")
        top=set(screen["mask"].head(128))|{32767,0}
        best=stage(pool,sorted(top),200,"top200")
        candidates=set(top)
        for m in best["mask"].head(8):
            candidates.update(m^(1<<i) for i in range(15))
        final=stage(pool,sorted(candidates),200,"top200")
        base[key+final.features.iloc[0].split("|")].to_csv(O/"best_candidate.csv",index=False,encoding="utf-8-sig")
        # Optional exhaustive 200-tree run reuses completed finalist scores.
        if "--full" in sys.argv:
            full=stage(pool,range(32768),200,"top200")
            base[key+full.features.iloc[0].split("|")].to_csv(O/"best_full.csv",index=False,encoding="utf-8-sig")
