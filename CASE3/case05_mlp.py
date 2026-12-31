"""CASE3 05번. 04번과 같은 48개 입력에서 MLP 구조 8개와 손실함수 8개를 교차 비교한다.

예: python case05_mlp.py            (64개 설정 전체, 저장된 설정은 건너뜀)
    python case05_mlp.py --only base/mse --force
한 설정마다 폴드 5개 × 시드 5개(교차검증)와 전체 학습 × 시드 5개(별도 검증), 총 30개를 학습한다.
시험 데이터는 읽지 않는다.
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from case04 import prepare, OUT, SEEDS

DEST = OUT/'05'
PARTS = DEST/'parts'
HIT = .05
BATCH, LR, ALPHA = 64, 1e-3, .01      # 04번 MLPRegressor와 같은 값
MAX_EPOCH, PATIENCE, INNER = 450, 30, .15

# 은닉층, 활성함수, 드롭아웃. base가 04번 구조다.
ARCH = {
    'w32':    dict(hidden=(32,),          act='relu', drop=0.),
    'base':   dict(hidden=(64,32),        act='relu', drop=0.),
    'w128':   dict(hidden=(128,64),       act='relu', drop=0.),
    'w256':   dict(hidden=(256,128),      act='relu', drop=0.),
    'deep':   dict(hidden=(128,64,32),    act='relu', drop=0.),
    'silu':   dict(hidden=(64,32),        act='silu', drop=0.),
    'drop':   dict(hidden=(128,64),       act='relu', drop=.2),
    'res':    dict(hidden=(128,),         act='silu', drop=.1, blocks=2),
}
ARCH_NAMES = {
    'w32':'32', 'base':'64-32 (04번)', 'w128':'128-64', 'w256':'256-128',
    'deep':'128-64-32', 'silu':'64-32 SiLU', 'drop':'128-64 드롭아웃 0.2',
    'res':'잔차 블록 128×2',
}
LOSS_NAMES = {
    'mse':'제곱오차 (04번)', 'mae':'절대오차', 'huber':'Huber (10 GW·s)',
    'log':'log(Ek) 제곱오차', 'rel':'상대 절대오차', 'hit':'5% 적중 근사',
    'bal':'관성 구간 균형 가중', 'dist':'분포 출력 + 5% 창',
}
CONFIGS = [(a,l) for a in ARCH for l in LOSS_NAMES]
EDGES = np.arange(130,307.5,2.5)      # 분포 출력의 Ek 구간 [GW·s]
SMOOTH = 5.                           # 분포 정답의 번짐 [GW·s]


class Bundle:
    """서로 독립인 신경망 M개를 행렬곱 한 번으로 함께 학습한다. 파라미터 첫 축이 모델 번호다."""
    def __init__(self, spec, n_in, n_out, seeds):
        self.spec, self.p = spec, []
        self.gens = [np.random.default_rng([s,k]) for s,k in seeds]
        self.act = {'relu':F.relu, 'silu':F.silu}[spec['act']]
        h = spec['hidden']
        if 'blocks' in spec:
            self.linear(n_in,h[0])
            for _ in range(spec['blocks']):
                self.norm(h[0]); self.linear(h[0],h[0]); self.linear(h[0],h[0])
            self.norm(h[0]); self.linear(h[0],n_out)
        else:
            for a,b in zip((n_in,*h),(*h,n_out)):
                self.linear(a,b)
        self.drop_gen = torch.Generator().manual_seed(int(seeds[0][0]))

    def linear(self, a, b):
        lim = np.sqrt(6/(a+b))        # Glorot 균등분포. sklearn의 ReLU 초기화와 같다.
        w = np.stack([g.uniform(-lim,lim,(a,b)) for g in self.gens])
        c = np.stack([g.uniform(-lim,lim,(1,b)) for g in self.gens])
        self.p += [torch.tensor(v,dtype=torch.float32,requires_grad=True) for v in (w,c)]

    def norm(self, a):
        m = len(self.gens)
        self.p += [torch.ones(m,1,a,requires_grad=True), torch.zeros(m,1,a,requires_grad=True)]

    def __call__(self, x, p=None, train=False):
        it = iter(self.p if p is None else p)
        def dense(z):
            w,c = next(it),next(it)
            return torch.bmm(z,w)+c
        def norm(z):
            s,c = next(it),next(it)
            return F.layer_norm(z,z.shape[-1:])*s+c
        def drop(z):
            r = self.spec['drop']
            if not train or r==0:
                return z
            return z*(torch.rand(z.shape,generator=self.drop_gen)>=r)/(1-r)
        if 'blocks' in self.spec:
            z = dense(x)
            for _ in range(self.spec['blocks']):
                u = drop(self.act(dense(norm(z))))
                z = z+dense(u)
            return dense(self.act(norm(z)))
        for _ in self.spec['hidden']:
            x = drop(self.act(dense(x)))
        return dense(x)


def soft_bins(e):
    """정답 Ek를 폭 2.5 GW·s 구간의 확률로 바꾼다. 정답 둘레로 표준편차 5 GW·s만큼 번진다."""
    cdf = torch.special.ndtr((torch.tensor(EDGES,dtype=torch.float32)-e[...,None])/SMOOTH)
    p = cdf[...,1:]-cdf[...,:-1]
    return p/p.sum(-1,keepdim=True)


def best_window(prob):
    """예측값 p의 ±5% 판정 구간 [p/1.05, p/0.95]에 들어오는 확률이 가장 큰 p를 고른다."""
    grid = np.arange(140,296.01,.5)
    cdf = np.concatenate([np.zeros((*prob.shape[:-1],1)),np.cumsum(prob,-1)],-1)
    step = EDGES[1]-EDGES[0]
    def at(v):
        k = np.clip((v-EDGES[0])/step,0,len(EDGES)-1)
        i = np.minimum(k.astype(int),len(EDGES)-2)
        return cdf[...,i]+(k-i)*(cdf[...,i+1]-cdf[...,i])
    mass = at(grid/(1-HIT))-at(grid/(1+HIT))
    # 최댓값이 이어지면 그 구간의 가운데를 쓴다.
    top = mass>=mass.max(-1,keepdims=True)-1e-9
    return (top*grid).sum(-1)/top.sum(-1)


def balance(e, ref):
    """20 GW·s 구간별 역빈도 가중치. ref는 각 모델이 실제 학습에 쓰는 행이고 최대 5배로 제한한다."""
    cuts = np.arange(160,281,20)
    w = np.empty(e.shape)
    for i in range(len(e)):
        n = np.bincount(np.digitize(ref[i],cuts),minlength=len(cuts)+1)
        f = np.minimum(len(ref[i])/np.maximum(n,1)/len(n),5)
        w[i] = f[np.digitize(e[i],cuts)]/f[np.digitize(ref[i],cuts)].mean()
    return w


def loss_value(kind, out, e, mu, sd, w):
    """모델별 평균 손실. out은 신경망 출력, e는 실제 Ek [GW·s]다."""
    if kind=='dist':
        return -(soft_bins(e)*F.log_softmax(out,-1)).sum(-1).mean(1)
    z = out[...,0]
    if kind=='log':
        return .5*((z-(e.log()-mu)/sd)**2).mean(1)
    d = z-(e-mu)/sd
    if kind=='mse':
        return .5*(d**2).mean(1)
    if kind=='bal':
        return .5*(w*d**2).mean(1)
    if kind=='mae':
        return d.abs().mean(1)
    if kind=='huber':
        c = 10/sd
        a = d.abs()
        return torch.where(a<=c,.5*d**2/c,a-.5*c).mean(1)
    r = d*sd/e/HIT                    # 상대오차를 5%로 나눈 값. 절댓값이 1 이하이면 적중이다.
    if kind=='rel':
        return r.abs().mean(1)
    if kind=='hit':
        # 첫 항은 5% 안팎에서 크게 변한다. 먼 기록에서도 기울기가 남도록 작은 절대오차 항을 더한다.
        return (1-torch.exp(-.5*r**2)+.1*r.abs()).mean(1)
    raise ValueError(kind)


def fit_many(xall, eall, fits, tags, arch, kind):
    """fits: 모델별 학습 행 (M,n). 반환: 모든 행에 대한 예측 (M,N)과 최적 에폭."""
    m,n = fits.shape
    k = int(np.ceil(INNER*n))
    # 내부 15%는 (시드, 폴드)만으로 정한다. 모든 구조와 손실함수가 같은 행을 쓴다.
    order = np.stack([np.random.default_rng([s,f,7]).permutation(n) for s,f in tags])
    inner = np.take_along_axis(fits,order[:,:k],1)
    train = np.take_along_axis(fits,order[:,k:],1)
    xs = np.empty((m,*xall.shape),dtype=np.float32)
    target = np.log(eall) if kind=='log' else eall
    mu,sd = np.empty((m,1)),np.empty((m,1))
    for i in range(m):                # 표준화 기준은 해당 모델의 학습 행에서만 구한다.
        a = xall[fits[i]]
        s = a.std(0)
        xs[i] = (xall-a.mean(0))/np.where(s>0,s,1)
        mu[i],sd[i] = target[fits[i]].mean(),target[fits[i]].std()
    w = balance(np.broadcast_to(eall,(m,len(eall))),eall[train]) if kind=='bal' else np.ones((m,len(eall)))
    X,W = torch.from_numpy(xs),torch.tensor(w,dtype=torch.float32)
    E = torch.tensor(eall,dtype=torch.float32).expand(m,-1)
    Mu,Sd = [torch.tensor(v,dtype=torch.float32) for v in (mu,sd)]
    def take(rows):
        r = torch.from_numpy(rows)
        return (torch.gather(X,1,r[...,None].expand(-1,-1,X.shape[-1])),
                torch.gather(E,1,r),torch.gather(W,1,r))
    xt,et,wt = take(train)
    xi,ei,wi = take(inner)
    net = Bundle(ARCH[arch],xall.shape[1],len(EDGES)-1 if kind=='dist' else 1,tags)
    opt = torch.optim.Adam(net.p,lr=LR,weight_decay=ALPHA/BATCH,fused=True)
    shuffle = [np.random.default_rng([s,f,11]) for s,f in tags]
    best = torch.full((m,),np.inf)
    keep = [q.detach().clone() for q in net.p]
    epoch,wait,live = np.zeros(m,int),np.zeros(m,int),np.ones(m,bool)
    for ep in range(1,MAX_EPOCH+1):
        perm = torch.from_numpy(np.stack([g.permutation(train.shape[1]) for g in shuffle]))
        for j in range(0,train.shape[1],BATCH):
            b = perm[:,j:j+BATCH]
            xb = torch.gather(xt,1,b[...,None].expand(-1,-1,xt.shape[-1]))
            opt.zero_grad(set_to_none=True)
            loss_value(kind,net(xb,train=True),torch.gather(et,1,b),Mu,Sd,torch.gather(wt,1,b)).sum().backward()
            opt.step()
        with torch.no_grad():
            v = loss_value(kind,net(xi),ei,Mu,Sd,wi)
        better = (v<best-1e-4*best.abs().clamp(max=1e3)).numpy() & live
        if better.any():
            ix = torch.from_numpy(np.flatnonzero(better))
            best[ix] = v[ix]
            for q,z in zip(keep,net.p):
                q[ix] = z.detach()[ix]
        epoch[better] = ep
        wait = np.where(better,0,wait+1)
        live &= wait<PATIENCE         # 멈춘 모델은 저장한 가중치를 더 바꾸지 않는다.
        if not live.any():
            break
    with torch.no_grad():
        out = net(X,p=keep)
        if kind=='dist':
            pred = best_window(F.softmax(out,-1).double().numpy())
        else:
            pred = (Mu+Sd*out[...,0]).double()
            pred = (pred.exp() if kind=='log' else pred).numpy()
    assert np.isfinite(pred).all()
    return pred,epoch


def run_one(arch, kind, force=False):
    path = PARTS/f'{arch}__{kind}.npz'
    if path.exists() and not force:
        return
    torch.set_num_threads(1)
    start = time.time()
    with np.load(PARTS/'input.npz') as z:
        x,v,y,fold,yv = [z[k] for k in ('x','v','y','fold','yv')]
    xall,eall,n = np.vstack([x,v]),np.r_[y,yv],len(y)
    tags = [(s,f) for s in SEEDS for f in range(5)]
    fits = np.stack([np.flatnonzero(fold!=f) for _,f in tags])
    pred,ep = fit_many(xall,eall,fits,tags,arch,kind)
    cv = np.empty((5,n))
    seen = np.zeros((5,n))            # 학습에 들어간 행의 예측. 과적합 확인용으로만 쓴다.
    for i,(s,f) in enumerate(tags):
        j = s-SEEDS[0]
        cv[j,fold==f] = pred[i,:n][fold==f]
        seen[j] += np.where(fold!=f,abs(pred[i,:n]-y)<=HIT*y,0)/4
    full,ep2 = fit_many(xall,eall,np.tile(np.arange(n),(5,1)),[(s,9) for s in SEEDS],arch,kind)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,cv=cv.astype('f4'),val=full[:,n:].astype('f4'),
                        fit_hit=seen.astype('f4'),epochs=np.r_[ep,ep2],sec=time.time()-start)
    os.replace(tmp,path)


def collect():
    """설정별 파일을 묶는다. cv.npz와 val.npz의 배열은 시드 5개 × 기록 수다."""
    cv,val,fit,rows = {},{},{},[]
    for a,l in CONFIGS:
        with np.load(PARTS/f'{a}__{l}.npz') as z:
            key = f'{a}/{l}'
            cv[key],val[key],fit[key] = z['cv'],z['val'],z['fit_hit']
            rows.append([key,a,l,np.median(z['epochs']),z['epochs'].max(),float(z['sec'])])
    np.savez_compressed(DEST/'cv.npz',**cv)
    np.savez_compressed(DEST/'val.npz',**val)
    np.savez_compressed(DEST/'fit_hit.npz',**fit)
    pd.DataFrame(rows,columns=['config','arch','loss','median_epoch','max_epoch','sec']).to_csv(
        DEST/'training.csv',index=False)


def save_input():
    PARTS.mkdir(parents=True,exist_ok=True)
    x,info,sets = prepare('train')
    v,val,other = prepare('val')
    assert sets==other and not set(info.row_id)&set(val.row_id)
    cols = sets['BCEHI+WRC']
    assert len(cols)==48 and len(info)==2100 and len(val)==450
    for name,rows in [('cv',info),('val',val)]:
        old = pd.read_csv(OUT/'04'/(name+'_rows.csv'))
        np.testing.assert_array_equal(old.row_id,rows.row_id)
        np.testing.assert_array_equal(old.fold,rows.fold)
    np.savez_compressed(PARTS/'input.npz',x=x[cols].to_numpy(),v=v[cols].to_numpy(),
        y=info.Ek.to_numpy(),yv=val.Ek.to_numpy(),fold=info.fold.to_numpy())


def train(workers=7, only=None, force=False):
    save_input()
    todo = [tuple(k.split('/')) for k in only] if only else CONFIGS
    assert set(todo)<=set(CONFIGS)
    slow = ['res','w256','deep','drop','w128']      # 오래 걸리는 구조부터 시작해 작업을 고르게 나눈다.
    todo = sorted(todo,key=lambda c: slow.index(c[0]) if c[0] in slow else len(slow))
    Parallel(n_jobs=min(workers,len(todo)),verbose=5)(delayed(run_one)(a,l,force) for a,l in todo)
    if all((PARTS/f'{a}__{l}.npz').exists() for a,l in CONFIGS):
        collect()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only',nargs='*')
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--force',action='store_true')
    args = parser.parse_args()
    train(args.workers,args.only,args.force)
