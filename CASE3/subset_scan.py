"""개별 특징 조합을 번호 범위로 검사한다. 예: python subset_scan.py --start 0 --stop 1024"""
import argparse
import hashlib
import os
from itertools import combinations
import numpy as np
import pandas as pd
import sklearn
from peak_search import DEST, NAMES, PEAK, calculate, dataset

# 번호의 첫 10비트에는 02 상위 특징과 새 PSD 요약량을 둔다.
FIRST = ['nadir_t_s','dfss_per_nadir','osc_V_concentration','osc_peak_Hz',
         'EDR','r_peak','r_entropy','r_width','v_entropy','v_width']
ORDER = FIRST+[c for c in NAMES if c not in FIRST+[PEAK]]
SIZE = 1 << len(ORDER)
assert len(set(ORDER))==len(ORDER)==39


def decode(mask, columns):
    mask=int(mask)
    if not 0<=mask<SIZE:
        raise ValueError('조합 번호가 범위를 벗어났습니다.')
    chosen = {PEAK}|{c for j,c in enumerate(ORDER) if mask & (1<<j)}
    return [c for c in columns if c in chosen]


def encode(cols):
    assert PEAK in cols and set(cols)<=set(NAMES)
    return sum(1<<ORDER.index(c) for c in cols if c!=PEAK)


def first_batches():
    # 전체 39개에서 추가 특징 수 0, 1, 2인 조합과 앞의 10개 모든 부분집합의 합집합
    return sorted(set(range(1024))|{sum(1<<j for j in cc) for k in [1,2]
                                    for cc in combinations(range(39),k)})


def scan(x,y,info,ids,trees=24,seeds=(2026,),workers=7):
    folder=DEST/'scan'
    folder.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    digest.update(repr((ORDER,list(x),sklearn.__version__,trees,tuple(seeds))).encode())
    for a in [x.to_numpy(),y,info.fold.to_numpy()]:
        digest.update(np.ascontiguousarray(a).tobytes())
    key=digest.hexdigest()[:16]
    # 메모리 사용을 줄이기 위해 구간별로 점수만 저장한다.
    from itertools import islice
    rest=iter(ids)
    while chunk:=list(islice(rest,128)):
        block=hashlib.sha256(np.asarray(chunk,dtype='<i8').tobytes()).hexdigest()[:16]
        path=folder/f'{key}_{block}.csv'
        if path.exists():
            previous=pd.read_csv(path)
            assert previous['mask'].tolist()==chunk and np.isfinite(previous.mae).all()
            yield previous
            continue
        sets={i:decode(i,x.columns) for i in chunk}
        assert len(sets)==len(chunk)
        pred=calculate(x,y,info,sets,trees,seeds,workers)
        result=pd.DataFrame([{'mask':i,'features':len(sets[i]),'mae':abs(v-y).mean()}
                             for i,v in pred.items()])
        tmp=path.with_suffix('.tmp')
        result.to_csv(tmp,index=False)
        os.replace(tmp,path)
        yield result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,required=True)
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    if not 0<=args.start<args.stop<=SIZE:
        parser.error(f'0 이상 {SIZE} 이하 범위를 지정하세요.')
    x,y,info,_=dataset()
    for chunk in scan(x,y,info,range(args.start,args.stop),workers=args.workers):
        print('검사한 마지막 번호',chunk['mask'].iloc[-1],flush=True)
