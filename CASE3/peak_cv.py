"""CASE3 학습 전용 특징과 공통 교차검증. 사용 예: from peak_cv import load, evaluate"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, detrend, periodogram, sosfiltfilt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold

DIR = Path(__file__).resolve().parent
OUT = DIR / 'results'
PEAK = 'osc_peak_V_Hz'
SEEDS = range(2026, 2031)
RATIOS = ['df1_per_rocof', 'df2_per_rocof', 'df3_per_rocof']
LABELS = {
    'rocof_Hz_s':'초기 RoCoF', 'df_1s_Hz':'1초 주파수 편차', 'df_2s_Hz':'2초 주파수 편차',
    'df_3s_Hz':'3초 주파수 편차', 'df_4s_Hz':'4초 주파수 편차',
    'dV_0s_pu':'외란 직후 전압 변화', 'dV_4s_pu':'4초 전압 변화',
    'dAng_0s_deg':'외란 직후 위상각 변화', 'dAng_1s_deg':'1초 위상각 변화',
    'nadir_Hz':'최대 주파수 편차', 'nadir_t_s':'최대 주파수 편차 도달 시간',
    'dfss_Hz':'정상상태 주파수 편차', 'df4_per_rocof':'4초 편차 / RoCoF',
    'nadir_per_rocof':'최대 편차 / RoCoF', 'dfss_per_rocof':'정상상태 편차 / RoCoF',
    'osc_peak_V_prom':'전압 피크 뚜렷함', 'osc_V_concentration':'전압 피크 집중도',
    'osc_peak_V2_Hz':'전압 두 번째 피크', 'EDR':'전압 진동 에너지 감쇠비',
    'osc_peak_Hz':'주파수 PSD 피크', 'osc_peak_prom':'주파수 피크 뚜렷함',
    'peak_gap':'전압 두 번째 피크 - Peak1', 'freq_minus_volt':'주파수 PSD 피크 - Peak1',
    'df1_per_rocof':'1초 편차 / RoCoF', 'df2_per_rocof':'2초 편차 / RoCoF',
    'df3_per_rocof':'3초 편차 / RoCoF','dfss_per_nadir':'정상상태 편차 / 최대 편차'
}


def load(part='train'):
    if part not in ('train','val'):
        raise ValueError('학습 또는 검증만 허용합니다.')
    d = DIR.parent / 'CASE2' / 'data' / '60s'
    OUT.mkdir(exist_ok=True)
    assert hashlib.sha256((d/'전압 PSD.csv').read_bytes()).hexdigest() == (
        '70e2e49108afcb8a78917a10806f3bfac7ad27ed4374a9edfaf2549bcaeaf4a7')
    split = pd.read_csv(d/'split.csv')
    keys = ['batch', 'out_file']
    assert not split.duplicated(keys).any()
    assert split.split.value_counts().to_dict() == {'train':2100,'val':450,'test':450}
    ids = split.index[split.split.eq(part)].to_numpy()

    def read(name):
        tab = pd.read_csv(d/(name+'.csv'))
        assert tab[keys].equals(split[keys])
        return tab.iloc[ids].reset_index(drop=True)

    meta = read('info')
    assert set(meta.inspect_verdict) <= {'ACCEPT','ACCEPT_FLAG'}
    target = read('y').E_kin_target_MWs.to_numpy()/1000
    np.testing.assert_allclose(target, meta.E_kin_target_GWs, atol=1e-6)
    assert (target>0).all() and np.isfinite(target).all()
    b = read('전압 PSD').drop(columns=keys)
    waves = np.load(d/'waves.npy',mmap_mode='r')
    t = np.load(d/'time.npy').astype(float)-1
    assert waves.shape[:2] == (len(split),len(t))
    fs = 1/np.median(np.diff(t))
    sos = butter(4,[.4,1.2],btype='bandpass',fs=fs,output='sos')
    x = b.assign(osc_V_concentration=np.nan,osc_peak_V2_Hz=read('전압 PSD_M7').osc_peak_V2_Hz,EDR=np.nan)
    # CASE2 11번과 같은 계산, 지정한 분할의 파형만 읽는다.
    for ix in np.array_split(np.arange(len(ids)), 14):
        v = waves[ids[ix],:,1].astype(float)
        dv = (v-v[:,t<-.001].mean(axis=1,keepdims=True))*1000
        rate = np.gradient(dv[:,t>=-.001],1/fs,axis=1)
        f,p = periodogram(detrend(rate,axis=1),fs=fs,window='hann',axis=1)
        band = (f>=.4)&(f<=1.2)
        near = abs(f[band]-x.loc[ix,PEAK].to_numpy()[:,None])<=.05
        x.loc[ix,'osc_V_concentration'] = (p[:,band]*near).sum(1)/p[:,band].sum(1)
        osc = sosfiltfilt(sos,dv,axis=1)
        x.loc[ix,'EDR'] = (osc[:,(t>=5)&(t<15)]**2).mean(1)/(osc[:,(t>=0)&(t<5)]**2).mean(1)
    m10 = list(x)
    x = x.join(read('X')[['osc_peak_Hz','osc_peak_prom']])
    x['peak_gap'] = np.where(x.osc_peak_V2_Hz==0,0,x.osc_peak_V2_Hz-x[PEAK])
    x['freq_minus_volt'] = x.osc_peak_Hz-x[PEAK]
    assert (abs(x.rocof_Hz_s)>1e-12).all() and (abs(x.nadir_Hz)>1e-12).all()
    for i,name in enumerate(RATIOS,1):
        x[name] = abs(x[f'df_{i}s_Hz']/x.rocof_Hz_s)
    x['dfss_per_nadir'] = abs(x.dfss_Hz/x.nadir_Hz)
    assert x.shape==(len(ids),28) and set(x)==set(LABELS)|{PEAK}
    assert len(m10)==20 and np.isfinite(x).all().all()
    fold = np.full(len(ids),-1)
    kf = StratifiedKFold(n_splits=5,shuffle=True,random_state=2026)
    for k,(fit,hold) in enumerate(kf.split(x,meta.case_name)):
        assert not np.intersect1d(fit,hold).size and (fold[hold]==-1).all()
        fold[hold]=k
    assert (np.bincount(fold)==len(ids)//5).all()
    assert (pd.crosstab(meta.case_name,fold)==len(ids)//50).all().all()
    info = meta[['case_name','inspect_verdict','dist_type','base_case']].copy()
    info['row_id'],info['fold'] = ids,fold
    return x,target,info,m10


def evaluate(x,y,info,models,workers=5):
    """모든 설정에 같은 폴드를 적용한다. 행별로 자신을 학습하지 않은 모델만 예측한다."""
    fold = info.fold.to_numpy()
    def one(values,seed):
        z = np.full(len(y),np.nan)
        for k in range(5):
            hold = fold==k
            model = ExtraTreesRegressor(n_estimators=200,random_state=seed,n_jobs=1)
            model.fit(values[~hold],y[~hold])
            z[hold] = model.predict(values[hold])
        return z
    arrays = {name:x[cols].to_numpy() for name,cols in models.items()}
    runs = Parallel(n_jobs=workers,prefer='threads')(
        delayed(one)(arr,seed) for arr in arrays.values() for seed in SEEDS)
    mat = np.array(runs).reshape(len(models),len(SEEDS),len(y))
    assert np.isfinite(mat).all()
    return dict(zip(models,mat))


def metrics(y,pred,mask=None):
    if mask is None:
        mask = np.ones(len(y),bool)
    rows = []
    for name,arr in pred.items():
        err = arr[:,mask]-y[mask]
        mae = abs(err).mean(1)
        rows.append([name,mae.mean(),mae.std(ddof=1),np.sqrt((err**2).mean(1)).mean(),
                     (1-(err**2).mean(1)/y[mask].var()).mean(),
                     100*abs(err/y[mask]).mean(),100*(abs(err/y[mask])<=.1).mean()])
    return pd.DataFrame(rows,columns=['model','MAE','seed_sd','RMSE','R2','MAPE_pct','within10_pct']).set_index('model')


def paired(y,pred,reference):
    """같은 행에서 시드별 절대오차를 평균하고, 그 차이를 행 단위로 재표본한다."""
    loss = np.stack([abs(a-y).mean(0) for a in pred.values()],axis=1)
    delta = loss-loss[:,[list(pred).index(reference)]]
    rng = np.random.default_rng(2026)
    counts = rng.multinomial(len(y),np.ones(len(y))/len(y),size=2000)
    lo,hi = np.quantile(counts@delta/len(y),[.025,.975],axis=0)
    return pd.DataFrame({'delta':delta.mean(0),'lo':lo,'hi':hi},index=list(pred))
