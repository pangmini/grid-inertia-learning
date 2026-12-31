"""04번 보조 실험. 같은 48개 특징의 다층 신경망 비교. 예: python case04_mlp.py"""
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from case04 import prepare, DEST, SEEDS


def one_seed(x,v,y,fold,seed):
    def fit(ids,test):
        # 평가 행은 입력 정규화, 목표값 표준화와 조기 종료에 쓰지 않는다.
        scale=StandardScaler().fit(x[ids])
        mu,sd=y[ids].mean(),y[ids].std()
        model=MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',alpha=.01,
                           max_iter=450,random_state=seed,early_stopping=True,
                           validation_fraction=.15,n_iter_no_change=30,batch_size=64)
        model.fit(scale.transform(x[ids]),(y[ids]-mu)/sd)
        return mu+sd*model.predict(scale.transform(test))
    pred=np.zeros(len(y))
    for i in range(5):
        pred[fold==i]=fit(fold!=i,x[fold==i])
    return pred,fit(np.ones(len(y),bool),v)


def run():
    x,info,sets=prepare('train')
    v,val,vsets=prepare('val')
    assert sets==vsets and not set(info.row_id)&set(val.row_id)
    cols=sets['BCEHI+WRC']
    with parallel_config(backend='loky',inner_max_num_threads=1):
        runs=Parallel(n_jobs=5)(delayed(one_seed)(x[cols].to_numpy(),v[cols].to_numpy(),
            info.Ek.to_numpy(),info.fold.to_numpy(),s) for s in SEEDS)
    for j,rows in enumerate([info,val]):
        pred=np.stack([r[j] for r in runs])
        assert pred.shape==(5,len(rows)) and np.isfinite(pred).all()
        np.savez_compressed(DEST/('mlp_cv.npz' if j==0 else 'mlp_val.npz'),
                            pred=pred,ids=rows.row_id.to_numpy())


if __name__=='__main__':
    run()
