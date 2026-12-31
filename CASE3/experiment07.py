from pathlib import Path
import numpy as np, pandas as pd, torch, copy, time
from torch import nn
root=Path('CASE3') if Path('CASE3/06_neural_networks.ipynb').exists() else Path('.')
dest=root/'results/07'
dest.mkdir(parents=True,exist_ok=True)
data=root.resolve().parent/'CASE2/data/60s'
whole=pd.read_csv(root/'results/04/cv_rows.csv')
ek=whole.Ek.to_numpy()
ids=whole.row_id.to_numpy()
fold=whole.fold.to_numpy()
target=whole.case.between(6,10).to_numpy()
rates=[10,20,30,60,120]
seeds=list(range(2026,2031))
device='cuda' if torch.cuda.is_available() else 'cpu'
assert len(ek)==2100 and target.sum()==1050 and len(set(ids))==2100
t=np.load(data/'time.npy')-1
first=np.flatnonzero(t>=-.001)[0]
raw=np.load(data/'waves.npy',mmap_mode='r')[ids,:,:2].astype(float)
raw-=raw[:,t<-.001].mean(1,keepdims=True)
raw[:,:,0]*=60000
raw[:,:,1]*=1000
raw=raw[:,first:first+7200]
assert raw.shape==(2100,7200,2) and np.isfinite(raw).all()
with np.load(root/'results/06/wave_models.npz') as old:
    base=np.stack([old[f'TCN 80|{seed}|무작위'] for seed in seeds])
assert (abs(base.mean(0)-ek)<=.05*ek)[target].sum()==788
print(device,raw.shape,flush=True)
# %%
layers=[nn.Conv1d(5,80,9,stride=3,padding=4),nn.BatchNorm1d(80),nn.ReLU()]
for d in [1,2,4,8,16]:
    layers += [nn.Conv1d(80,80,5,padding=2*d,dilation=d),nn.BatchNorm1d(80),nn.ReLU()]
model=nn.Sequential(*layers,nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Dropout(.2),nn.Linear(640,1))
assert sum(p.numel() for p in model.parameters())==165681
# %%
for seed in seeds:
    for hz in rates[1:]:
        files=[dest/f'tcn80_{hz}hz_{seed}_fold{k}.npz' for k in range(5)]
        if all(p.exists() for p in files): continue
        signal=raw.reshape(len(ek),60*hz,120//hz,2).mean(2)
        clock=np.broadcast_to(np.linspace(0,1,60*hz)[None,:,None],signal.shape[:2]+(1,))
        wave=np.concatenate([signal,np.gradient(signal,1/hz,axis=1),clock],axis=2).astype('float32')
        del signal,clock
        for k,path in enumerate(files):
            if path.exists(): continue
            start=time.time()
            hold=np.flatnonzero(fold==k)
            mixed=np.random.default_rng([seed,k,7]).permutation(np.flatnonzero(fold!=k))
            stop,fit=mixed[:252],mixed[252:]
            m,s=wave[fit].mean((0,1)),wave[fit].std((0,1))
            mu,sd=ek[fit].mean(),ek[fit].std()
            X=torch.tensor((wave-m)/s,device=device).transpose(1,2)
            Y=torch.tensor((ek-mu)/sd,dtype=torch.float32,device=device)
            train,valid=torch.tensor(fit,device=device),torch.tensor(stop,device=device)
            torch.manual_seed(seed)
            net=copy.deepcopy(model).to(device)
            for layer in net.modules():
                if hasattr(layer,'reset_parameters'): layer.reset_parameters()
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
            low,wait=np.inf,0
            for epoch in range(200):
                net.train()
                for ix in train[torch.randperm(len(fit),device=device)].split(128):
                    opt.zero_grad()
                    loss=((net(X[ix])[:,0]-Y[ix])**2).mean()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    check=((torch.cat([net(x)[:,0] for x in X[valid].split(128)])-Y[valid])**2).mean().item()
                if not np.isfinite(check): raise ValueError('비정상 손실')
                if check<low:
                    low,wait,keep=check,0,copy.deepcopy(net.state_dict())
                else:
                    wait+=1
                    if wait==25: break
            net.load_state_dict(keep)
            with torch.no_grad():
                guess=torch.cat([net(x)[:,0] for x in X[hold].split(128)]).cpu().numpy()*sd+mu
            assert np.isfinite(guess).all()
            elapsed=time.time()-start
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids[hold],pred=guess,epochs=epoch+1,seconds=elapsed)
            tmp.replace(path)
            print(hz,seed,k,epoch+1,round(elapsed,1),'s',flush=True)
            del X,net,opt,keep,loss
        del wave
