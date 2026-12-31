"""Case 6~10의 ±5% 적중률 평가. CASE3 폴더에서 python case04.py 로 재학습한다."""

import numpy as np
import pandas as pd
from scipy.signal import coherence, periodogram, detrend
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import ExtraTreesRegressor
from peak_cv import load, DIR, OUT, SEEDS
from peak_search import combos, extract

DEST = OUT/'04'
WINDOWS = [(0,5),(5,15),(15,30),(30,60)]
W = [f'{s}_{a}_{b}_{k}' for s in ['dfdt','dVdt'] for a,b in WINDOWS for k in ['center_Hz','relative_power']]
R = [f'recovery_{a}_{b}' for a,b in WINDOWS]
C = ['coh_mean','coh_max','coh_center_Hz','rate_cosine']
BLOCKS = {'W':W,'R':R,'C':C}
COMBS = ['W','R','C','WR','WC','RC','WRC']


def features(ids):
    d=DIR.parent/'CASE2/data/60s'
    waves=np.load(d/'waves.npy',mmap_mode='r')
    t=np.load(d/'time.npy').astype(float)-1
    dt=np.median(np.diff(t))
    post=t>=-.001
    tt=t[post]
    chunks=[]
    for ix in np.array_split(ids, int(np.ceil(len(ids)/100))):
        def delta(k):
            a=waves[ix,:,k].astype(float)
            return (a-a[:,~post].mean(1,keepdims=True))[:,post]
        f=delta(0)*60
        v=delta(1)
        a=np.gradient(f,dt,axis=1)
        b=np.gradient(v,dt,axis=1)
        scale=abs(f).max(1)
        assert np.all(scale>0)
        masks=[(tt>=l-.001)&(tt<h-.001) for l,h in WINDOWS]
        recovery=[abs(f[:,m]).mean(1)/scale for m in masks]
        ff,co=coherence(f,v,fs=1/dt,nperseg=1200,noverlap=600,axis=1)
        keep=(ff>=.399)&(ff<=1.201)
        co=co[:,keep]
        cross=[co.mean(1),co.max(1),(co@ff[keep])/co.sum(1),
               (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))]
        spec=[]
        for z in (a,b):
            for m in masks:
                # 20초보다 긴 창은 같은 간격으로 다시 표본화하지 않고 전체 창을 사용한다.
                # 80개 트리 예비 실험과 동일한 NFFT=2400은 30초 창의 끝을 잘라내므로 보완한다.
                part=z[:,m]
                fq,p=periodogram(detrend(part),fs=1/dt,window='hann',
                                 nfft=max(2400,part.shape[1]),axis=1)
                use=(fq>=.399)&(fq<=1.201)
                pp=p[:,use]
                spec.extend([(pp@fq[use])/pp.sum(1),
                             pp.sum(1)*(fq[1]-fq[0])/(z*z).mean(1)])
        chunks.append(np.column_stack([*spec,*recovery,*cross]))
    df=pd.DataFrame(np.vstack(chunks),columns=W+R+C)
    assert np.isfinite(df).all().all() and df.shape==(len(ids),24)
    return df


def prepare(part):
    x,y,info,m10=load(part)
    ids=info.row_id.to_numpy()
    x=x.join(extract(ids))
    base=combos(x)['BCEHI']
    x=x.join(features(ids))
    settings={'M10':m10,'BCEHI':base}
    for s in COMBS:
        settings['BCEHI+'+s]=base+sum([BLOCKS[k] for k in s],[])
    info=info.assign(case=info.case_name.str.extract(r'case(\d+)')[0].astype(int),Ek=y)
    assert len(base)==24 and len(m10)==20 and len(settings['BCEHI+WRC'])==48
    assert not set(info.columns).intersection(sum(settings.values(),[]))
    return x,info,settings


def run_one(a,b,y,fold,seed):
    z=np.full(len(y),np.nan)
    for k in range(5):
        hold=fold==k
        model=ExtraTreesRegressor(n_estimators=200,random_state=seed,n_jobs=1)
        z[hold]=model.fit(a[~hold],y[~hold]).predict(a[hold])
    return np.r_[z,model.fit(a,y).predict(b)]


def train(workers=7):
    DEST.mkdir(exist_ok=True,parents=True)
    x,info,settings=prepare('train')
    v,valid,other=prepare('val')
    assert settings==other and not set(info.row_id)&set(valid.row_id)
    assert len(info)==2100 and len(valid)==450
    assert (info.groupby('case').size()==210).all() and (valid.groupby('case').size()==45).all()
    assert pd.crosstab(info.case,info.fold).eq(42).all().all()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        jobs=Parallel(n_jobs=workers,verbose=5)(
            delayed(run_one)(x[cols].to_numpy(),v[cols].to_numpy(),info.Ek.to_numpy(),
                             info.fold.to_numpy(),seed) for cols in settings.values() for seed in SEEDS)
    arr=np.stack(jobs).reshape(len(settings),len(SEEDS),-1)
    assert np.isfinite(arr).all()
    for part,rows,mat,ref in [('cv',info,arr[:,:,:len(info)],'final'),
                               ('val',valid,arr[:,:,len(info):],'val_predictions')]:
        preds=dict(zip(settings,mat))
        with np.load(OUT/'03'/(ref+'.npz')) as old:
            for m in ['M10','BCEHI']:
                np.testing.assert_allclose(preds[m],old[m],atol=1e-7,rtol=0)
        np.savez_compressed(DEST/(part+'.npz'),**preds)
        rows.to_csv(DEST/(part+'_rows.csv'),index=False)
    pd.DataFrame([(k,c) for k,cols in settings.items() for c in cols],
                 columns=['model','feature']).to_csv(DEST/'features.csv',index=False)


if __name__=='__main__':
    train()
