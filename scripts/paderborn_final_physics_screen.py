"""Locked source-bearing inner screen of additional physical signal families."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parent))
import step27_paderborn_bearing_cv as cv
from paderborn_final_physics_cache import FAMILIES, KEYS

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/paderborn_final_audit'
BASE=ROOT/'results/paderborn_domain_generalization/protocol.json'
METHODS=['base76','periodicity','phase_coherence','cyclostationary','cross_sensor','all_new']


def columns(method, oldcols, newcols):
    if method=='base76':return oldcols
    prefixes=sum([FAMILIES[method]],[]) if method!='all_new' else sum(FAMILIES.values(),[])
    extra=[c for c in newcols if any(c.startswith(p) for p in prefixes)]
    assert extra
    return oldcols+extra


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'source_protocol':str(BASE.relative_to(ROOT)),
              'methods':METHODS,'model':'unchanged step27 Net, source-only CE, 70 epochs, seed 0',
              'selection':'all 20 inner source-bearing folds, no outer target-test labels',
              'gate':'At least +0.02 BA, nonnegative mean worst-bearing delta, and positive BA on at least 4/5 outer source-validation groups; only then formal 5x3 ClusterAlign',
              'feature_groups':FAMILIES,
              'outer_test_tuning_prohibited':True}
    (OUT/'physics_screen_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    old, groups, per=cv.load(cv.DEFAULT_CSV)
    new=pd.read_csv(OUT/'physics_features.csv')
    assert not new.duplicated(KEYS).any()
    d=old.merge(new,on=KEYS,validate='one_to_one')
    assert len(d)==len(old)==3480
    newcols=[c for c in new if c not in KEYS]
    assert np.isfinite(d[newcols].to_numpy(float)).all()
    original=json.loads(BASE.read_text(encoding='utf-8'))
    outer=cv.build_folds(per)
    assert original['outer_folds']==outer
    path=OUT/'physics_inner_scores.csv'
    predpath=OUT/'physics_inner_predictions.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    preds=pd.read_csv(predpath).to_dict('records') if predpath.exists() else []
    done={(int(r['outer_fold']),int(r['inner_fold']),r['method']) for r in rows}
    for oi in range(5):
        source_pool=d[~d.bearing.isin(outer[oi])]
        for ii in range(4):
            valid=set(original['inner_folds'][oi][ii])
            train=source_pool[~source_pool.bearing.isin(valid)]
            test=source_pool[source_pool.bearing.isin(valid)&source_pool.condition.eq(cv.SPEED_900)&source_pool.measurement.gt(10)]
            assert set(train.bearing).isdisjoint(valid)
            assert set(test.measurement)==set(range(11,21))
            truth=cv.y_of(test)
            for method in METHODS:
                if (oi,ii,method) in done:continue
                cols=columns(method,groups['all'],newcols)
                scaler=StandardScaler().fit(train[cols].to_numpy(float))
                x=scaler.transform(train[cols].to_numpy(float)).astype('float32')
                t=scaler.transform(test[cols].to_numpy(float)).astype('float32')
                net=cv.train_source(x,cv.y_of(train),0,70)
                pred=cv.predict(net,t)
                row=cv.result_row(truth,pred,test.bearing.to_numpy(),oi,method,method,0,'source_inner_held_bearing_test11_20')
                row.update({'outer_fold':oi,'inner_fold':ii,'n_features':len(cols)})
                rows.append(row)
                for (_,sample),y,p in zip(test.iterrows(),truth,pred):
                    preds.append({'outer_fold':oi,'inner_fold':ii,'method':method,
                                  'bearing':sample.bearing,'measurement':int(sample.measurement),
                                  'window':int(sample.window),'true':int(y),'pred':int(p)})
                pd.DataFrame(rows).to_csv(path,index=False)
                pd.DataFrame(preds).to_csv(predpath,index=False)
                print(oi,ii,method,round(row['bacc'],4),round(row['worst_bearing_accuracy'],4),flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==5*4*len(METHODS)
    summary=[]
    base=frame[frame.method.eq('base76')].set_index(['outer_fold','inner_fold'])
    for method in METHODS:
        q=frame[frame.method.eq(method)].set_index(['outer_fold','inner_fold'])
        delta=q.bacc-base.bacc
        worst=q.worst_bearing_accuracy-base.worst_bearing_accuracy
        outer_gain=delta.groupby(level=0).mean()
        summary.append({'method':method,'inner_bacc_mean':q.bacc.mean(),
                        'inner_worst_mean':q.worst_bearing_accuracy.mean(),
                        'delta_bacc':delta.mean(),'delta_worst':worst.mean(),
                        'outer_groups_positive_bacc':int((outer_gain>0).sum()),
                        'gate_pass':bool(method!='base76' and delta.mean()>=.02 and worst.mean()>=0 and (outer_gain>0).sum()>=4)})
    pd.DataFrame(summary).to_csv(OUT/'physics_screen_summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
