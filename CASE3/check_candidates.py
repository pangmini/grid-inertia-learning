from peak_search import DEST, extract, shortlist, metrics, paired, SEEDS
import numpy as np


def validation(x,y,info,m10,ranking):
    # 학습 교차검증 순위로 선정한 후보와 대조군을 고정하고 검증 데이터를 읽는다.
    from peak_cv import load
    from sklearn.ensemble import ExtraTreesRegressor
    xv,yv,iv,columns=load('val')
    assert columns==m10 and not np.intersect1d(info.row_id,iv.row_id).size
    xv=xv.join(extract(iv.row_id))
    assert list(xv)==list(x)
    sets=shortlist(x,m10,ranking)
    candidates=['BCEHI','BCEI','BI','M10','M10+GH']
    valpred={}
    for code in candidates:
        cols=sets[code]
        valpred[code]=np.stack([
            ExtraTreesRegressor(n_estimators=200,random_state=seed,n_jobs=5)
            .fit(x[cols],y).predict(xv[cols]) for seed in SEEDS])
    np.savez_compressed(DEST/'val_predictions.npz',**valpred)
    iv.assign(Ek=yv).to_csv(DEST/'val_rows.csv',index=False)
    table=metrics(yv,valpred).join(paired(yv,valpred,'M10'))
    table.to_csv(DEST/'val_metrics.csv')
    return table
