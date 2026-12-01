"""Formal 5x3 test, only after the locked source-validation gate passes."""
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


def main():
    screen=pd.read_csv(OUT/'physics_screen_summary.csv')
    eligible=screen[screen.gate_pass.astype(str).str.lower().eq('true')].sort_values(
        ['inner_bacc_mean','inner_worst_mean'],ascending=False)
    if eligible.empty:
        print('No source-validation pass; formal outer test prohibited.')
        return
    selected=str(eligible.iloc[0].method)
    assert selected=='cyclostationary',selected
    base_protocol=json.loads((ROOT/'results/paderborn_domain_generalization/protocol.json').read_text())
    protocol={'selection':selected,'selection_source':'physics_screen_summary.csv, all 20 source-only inner folds',
              'selection_rule':'Highest source-inner BA among gate-passing methods; exact gate in physics_screen_protocol.json',
              'outer_folds':base_protocol['outer_folds'],'seeds':[0,1,2],
              'source_epochs':70,'adapt_epochs':35,'source_conditions':[cv.SPEED_1500,cv.SPEED_900],
              'target_adapt':'900 rpm recordings 1..10, labels never passed to learner',
              'target_test':'900 rpm recordings 11..20, evaluation only',
              'output':'physics_formal_scores.csv and physics_formal_predictions.csv',
              'original_champion_unchanged':True}
    (OUT/'physics_formal_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    d,groups,per=cv.load(cv.DEFAULT_CSV)
    new=pd.read_csv(OUT/'physics_features.csv')
    d=d.merge(new,on=KEYS,validate='one_to_one')
    cols=groups['all']+[c for c in new if any(c.startswith(p) for p in FAMILIES[selected])]
    folds=cv.build_folds(per)
    assert folds==protocol['outer_folds']
    scores_path=OUT/'physics_formal_scores.csv'
    preds_path=OUT/'physics_formal_predictions.csv'
    scores=pd.read_csv(scores_path).to_dict('records') if scores_path.exists() else []
    preds=pd.read_csv(preds_path).to_dict('records') if preds_path.exists() else []
    done={(int(r['fold']),int(r['seed']),r['method']) for r in scores}
    for fold,held in enumerate(folds):
        src=d[~d.bearing.isin(held)]
        tar=d[d.bearing.isin(held)&d.condition.eq(cv.SPEED_900)]
        adapt=tar[tar.measurement.le(10)]
        test=tar[tar.measurement.gt(10)]
        assert set(src.bearing).isdisjoint(held)
        assert set(adapt.measurement)==set(range(1,11)) and set(test.measurement)==set(range(11,21))
        scaler=StandardScaler().fit(src[cols].to_numpy(float))
        X=cv.X_of(src,cols,scaler); y=cv.y_of(src)
        A=cv.X_of(adapt,cols,scaler); T=cv.X_of(test,cols,scaler)
        truth=cv.y_of(test)
        for seed in [0,1,2]:
            if all((fold,seed,m) in done for m in ('source','cluster')):continue
            base=cv.train_source(X,y,seed,70)
            if (fold,seed,'source') not in done:
                p=cv.predict(base,T)
                record(scores,preds,fold,seed,'source',test,truth,p,{})
            model,diagnostics=cv.adapt_model(base,X,y,A,seed,'cluster',35)
            if (fold,seed,'cluster') not in done:
                p=cv.predict(model,T)
                record(scores,preds,fold,seed,'cluster',test,truth,p,diagnostics)
            pd.DataFrame(scores).to_csv(scores_path,index=False)
            pd.DataFrame(preds).to_csv(preds_path,index=False)
            print('formal',fold,seed,'source',round(scores[-2]['bacc'],4),'cluster',round(scores[-1]['bacc'],4),flush=True)
    frame=pd.DataFrame(scores)
    assert len(frame)==30
    summary=frame.groupby('method')[['accuracy','bacc','macro_f1','worst_bearing_accuracy','healthy_recall','inner_recall','outer_recall']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT/'physics_formal_summary.csv',index=False)
    print(summary.to_string())


def record(scores,preds,fold,seed,method,test,truth,pred,diagnostics):
    row=cv.result_row(truth,pred,test.bearing.to_numpy(),fold,'base76_plus_cyclo',method,seed,
                      'source_multispeed_target_adapt_1_10_test_11_20',diagnostics)
    scores.append(row)
    for (_,r),y,p in zip(test.iterrows(),truth,pred):
        preds.append({'fold':fold,'seed':seed,'method':method,'bearing':r.bearing,
                      'measurement':int(r.measurement),'window':int(r.window),'true':int(y),'pred':int(p)})


if __name__=='__main__':main()
