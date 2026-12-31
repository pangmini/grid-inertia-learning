"""CASE3 03번. 예: python peak_search.py (후보 탐색과 상위 조합 재평가)."""

from itertools import combinations
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.signal import detrend, periodogram, savgol_filter
from sklearn.ensemble import ExtraTreesRegressor
from peak_cv import DIR, OUT, LABELS, PEAK, load, metrics, paired, SEEDS

DEST = OUT / '03'
NEW = {
    'r_peak':'RoCoF 피크 주파수', 'r_prom':'RoCoF 피크 뚜렷함',
    'r_conc':'RoCoF 피크 집중도', 'r_entropy':'RoCoF 엔트로피',
    'r_center':'RoCoF 중심 주파수', 'r_width':'RoCoF 대역폭', 'r_power':'RoCoF 대역 전력',
    'v_entropy':'전압 변화율 엔트로피', 'v_center':'전압 변화율 중심 주파수',
    'v_width':'전압 변화율 대역폭', 'v_power':'전압 변화율 대역 전력',
    'f_entropy':'주파수 엔트로피'
}
NAMES = {PEAK:'Peak1', **LABELS, **NEW}


def psd(signal, fs):
    f, p = periodogram(detrend(signal, axis=1), fs=fs, window='hann', axis=1)
    use = (f >= .4) & (f <= 1.2)
    return f[use], p[:,use]


def describe(f, p):
    assert (p.sum(1)>0).all()
    w = p/p.sum(1,keepdims=True)
    center = w @ f
    width = np.sqrt((w*(f-center[:,None])**2).sum(1))
    entropy = -(w*np.log(w.clip(1e-300))).sum(1)/np.log(len(f))
    return entropy, center, width, p.sum(1)*(f[1]-f[0])


def extract(ids):
    d = DIR.parent / 'CASE2/data/60s'
    w = np.load(d/'waves.npy', mmap_mode='r')
    t = np.load(d/'time.npy').astype(float)-1
    keep = t>=-.001
    dt = np.median(np.diff(t))
    assert np.allclose(np.diff(t[keep]),dt,rtol=.001)
    chunks = []
    for ix in np.array_split(np.asarray(ids), 21):
        # 13점 선형회귀의 기울기. 외란 이후 표본만 사용하고 양 끝은 한쪽 창으로 처리한다.
        freq = w[ix,:,0].astype(float)[:,keep]*60
        v = w[ix,:,1].astype(float)
        dv = (v-v[:,t<-.001].mean(1,keepdims=True))*1000
        rocof = savgol_filter(freq,13,1,deriv=1,delta=dt,axis=1,mode='interp')
        f, r = psd(rocof*1000,1/dt)  # mHz/s 기준으로 작은 전력값의 분할 정밀도를 유지한다.
        _, vp = psd(np.gradient(dv[:,keep],dt,axis=1),1/dt)
        _, fp = psd(freq,1/dt)
        peak = f[r.argmax(1)]
        prom = r.max(1)/np.median(r,axis=1)
        conc = (r*(abs(f-peak[:,None])<=.05+1e-12)).sum(1)/r.sum(1)
        chunks.append(np.column_stack([peak,prom,conc,*describe(f,r),*describe(f,vp),describe(f,fp)[0]]))
    a = pd.DataFrame(np.vstack(chunks),columns=list(NEW))
    assert np.isfinite(a).all().all() and (a.std()>0).all()
    return a


def dataset():
    x,y,info,m10 = load()
    a = extract(info.row_id)
    x = x.join(a)
    assert x.shape==(2100,40) and set(x)==set(NAMES)
    return x,y,info,m10

GROUPS = {
    'A': ['rocof_Hz_s','df_1s_Hz','df_2s_Hz','df_3s_Hz','df_4s_Hz'],
    'B': ['nadir_Hz','nadir_t_s','dfss_Hz','dfss_per_nadir'],
    'C': ['df1_per_rocof','df2_per_rocof','df3_per_rocof','df4_per_rocof','nadir_per_rocof','dfss_per_rocof'],
    'D': ['dV_0s_pu','dV_4s_pu','dAng_0s_deg','dAng_1s_deg'],
    'E': ['osc_peak_V_prom','osc_V_concentration','osc_peak_V2_Hz','peak_gap','EDR'],
    'F': ['osc_peak_Hz','osc_peak_prom','freq_minus_volt','f_entropy'],
    'G': ['r_peak','r_prom','r_conc'],
    'H': ['r_entropy','r_center','r_width','r_power'],
    'I': ['v_entropy','v_center','v_width','v_power']
}
TITLES = ['초기 주파수','주파수 회복','RoCoF 비율','전압과 위상각','전압 피크와 감쇠',
          '주파수 PSD','RoCoF 피크','RoCoF 스펙트럼 분포','전압 변화율 스펙트럼 분포']
assert sorted(sum(GROUPS.values(),[]))==sorted([*LABELS,*NEW])


def combos(x):
    sets = {}
    for k in range(len(GROUPS)+1):
        for ids in combinations(GROUPS,k):
            use = {PEAK}|set(sum([GROUPS[j] for j in ids],[]))
            sets[''.join(ids) or 'P'] = [c for c in x if c in use]
    return sets


def single(a,y,fold,trees,seed):
    oof = np.zeros(len(y))
    for k in range(5):
        h = fold==k
        model = ExtraTreesRegressor(n_estimators=trees,random_state=seed,n_jobs=1)
        oof[h] = model.fit(a[~h],y[~h]).predict(a[h])
    return oof


def calculate(x,y,info,sets,trees,seeds,workers=7):
    with parallel_config(backend='loky',inner_max_num_threads=1):
        jobs = Parallel(n_jobs=workers,verbose=0)(
            delayed(single)(x[cols].to_numpy(),y,info.fold.to_numpy(),trees,s)
            for cols in sets.values() for s in seeds)
    mat = np.array(jobs).reshape(len(sets),len(seeds),len(y))
    assert np.isfinite(mat).all()
    return dict(zip(sets,mat))


def screen(x,y,info):
    DEST.mkdir(parents=True,exist_ok=True)
    sets = combos(x)
    pred = calculate(x,y,info,sets,24,[2026])
    results = pd.DataFrame([dict(code=k,features=len(sets[k]),mae=abs(a-y).mean(),
                                 groups=0 if k=='P' else len(k)) for k,a in pred.items()])
    results.sort_values('mae').to_csv(DEST/'screen.csv',index=False)
    np.savez_compressed(DEST/'screen.npz',**{k:v[0] for k,v in pred.items()})
    return results.sort_values('mae')



def shortlist(x,m10,ranking):
    sets=combos(x)
    no_r=ranking[~ranking.code.str.contains('[GH]')].iloc[0].code
    small=ranking[ranking.features<=10].iloc[0].code
    keys=list(dict.fromkeys([*ranking.code.head(6),no_r,small,'ABCDEFGHI']))
    ans={k:sets[k] for k in keys}
    ans['M10']=m10
    ans['P']=[PEAK]
    ans['M10+GH']=m10+GROUPS['G']+GROUPS['H']
    return ans


def final(x,y,info,m10,ranking):
    chosen=shortlist(x,m10,ranking)
    preds=calculate(x,y,info,chosen,200,SEEDS)
    np.savez_compressed(DEST/'final.npz',**preds)
    return report(y,chosen,preds)


def report(y,chosen,preds):
    stats=metrics(y,preds)
    stats['features']=[len(chosen[k]) for k in stats.index]
    stats=stats.join(paired(y,preds,'M10')).sort_values('MAE')
    stats.index.name='code'
    stats.to_csv(DEST/'final.csv')
    return stats


def remove_one(x,y,info,chosen):
    tests={'full':chosen}
    for key in chosen:
        if key!=PEAK:
            tests[key]=[c for c in chosen if c!=key]
    # 학습 부담을 줄인 동일 조건의 사후 비교다.
    preds=calculate(x,y,info,tests,48,[2026,2027,2028])
    tab=metrics(y,preds)
    tab['change']=tab.MAE-tab.loc['full','MAE']
    tab.to_csv(DEST/'remove_one.csv')
    return tab.drop('full').sort_values('change',ascending=False)

if __name__ == '__main__':
    x,y,info,m10 = dataset()
    ranking=screen(x,y,info)
    stats=final(x,y,info,m10,ranking)
    print(stats)
    print(remove_one(x,y,info,shortlist(x,m10,ranking)[stats.index[0]]))
