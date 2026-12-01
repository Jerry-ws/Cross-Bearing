"""Cache aligned vibration windows for the locked bearing-disjoint experiment."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from prepare_paderborn_features import read_vibration, WIN
from run_bearing_cv import DEFAULT_CSV, load

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/waveform_cache'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit-recordings',type=int,default=0)
    args=ap.parse_args()
    d,_,_=load(DEFAULT_CSV)
    OUT.mkdir(parents=True,exist_ok=True)
    keys=['bearing','condition','measurement','window']
    d=d.sort_values(keys).reset_index(drop=True)
    groups=d.groupby(['bearing','condition','measurement'],sort=False)
    n_records=len(groups) if not args.limit_recordings else min(args.limit_recordings,len(groups))
    cache=OUT/('waveforms_smoke.npy' if args.limit_recordings else 'waveforms_16384.npy')
    index=OUT/('waveforms_smoke_index.csv' if args.limit_recordings else 'waveforms_index.csv')
    if cache.exists() or index.exists(): raise RuntimeError('Cache exists; refusing overwrite')
    arr=np.lib.format.open_memmap(cache,mode='w+',dtype='float32',shape=(n_records*3,16384))
    rows=[]
    for j,((bearing,cond,measurement),frame) in enumerate(groups):
        if j>=n_records:break
        path=ROOT/'data/raw/Paderborn'/bearing/f'{cond}_{bearing}_{int(measurement)}.mat'
        signal,_=read_vibration(path)
        if len(signal)<WIN*3 or set(frame.window)!={0,1,2}:raise ValueError(path)
        for w in range(3):
            raw=signal[w*WIN:(w+1)*WIN]
            x=resample_poly(raw,1,4).astype('float32')
            x-=x.mean()
            if len(x)!=16384 or not np.isfinite(x).all():raise ValueError(path)
            arr[3*j+w]=x
            rows.append({'row':3*j+w,'bearing':bearing,'condition':cond,
                         'measurement':int(measurement),'window':w})
        if j%100==0:print('recordings',j+1,'/',n_records,flush=True)
    arr.flush()
    pd.DataFrame(rows).to_csv(index,index=False)
    print('cached',len(rows),'windows to',cache)

if __name__=='__main__':main()
