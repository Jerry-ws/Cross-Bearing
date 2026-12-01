"""Paired final audit of the preserved champion and the one gated candidate."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/paderborn_final_audit'
OLD=ROOT/'results/paderborn_step27_bearing_cv'
HARD=['K002','KA03','KI05']

def main():
    old=pd.read_csv(OLD/'scores.csv')
    old=old[old.features.eq('all')&old.method.eq('MLP multispeed + ClusterAlign')]
    new=pd.read_csv(OUT/'physics_formal_scores.csv')
    new=new[new.method.eq('cluster')]
    assert len(old)==len(new)==15
    keys=['fold','seed']
    assert not old.duplicated(keys).any() and not new.duplicated(keys).any()
    m=old.merge(new,on=keys,validate='one_to_one',suffixes=('_old','_new'))
    for metric in ['accuracy','bacc','macro_f1','worst_bearing_accuracy','healthy_recall','inner_recall','outer_recall']:
        m[f'delta_{metric}']=m[f'{metric}_new']-m[f'{metric}_old']
    m.to_csv(OUT/'physics_formal_paired.csv',index=False)
    oldp=pd.read_csv(OLD/'predictions.csv')
    oldp=oldp[oldp.features.eq('all')&oldp.method.eq('MLP multispeed + ClusterAlign')]
    newp=pd.read_csv(OUT/'physics_formal_predictions.csv')
    newp=newp[newp.method.eq('cluster')]
    k=['fold','seed','bearing','measurement','window']
    assert not oldp.duplicated(k).any() and not newp.duplicated(k).any()
    p=oldp.merge(newp,on=k,validate='one_to_one',suffixes=('_old','_new'))
    assert len(p)==2610 and (p.true_old==p.true_new).all()
    p['correct_old']=p.pred_old.eq(p.true_old)
    p['correct_new']=p.pred_new.eq(p.true_new)
    per=p.groupby('bearing').agg(class_index=('true_old','first'),n_windows=('true_old','size'),
                                  old_accuracy=('correct_old','mean'),new_accuracy=('correct_new','mean')).reset_index()
    per['delta']=per.new_accuracy-per.old_accuracy
    per.to_csv(OUT/'physics_formal_per_bearing.csv',index=False)
    result={'old_accuracy':float(m.accuracy_old.mean()),'new_accuracy':float(m.accuracy_new.mean()),
            'old_bacc':float(m.bacc_old.mean()),'new_bacc':float(m.bacc_new.mean()),
            'old_worst':float(m.worst_bearing_accuracy_old.mean()),
            'new_worst':float(m.worst_bearing_accuracy_new.mean()),
            'paired_accuracy_delta':float(m.delta_accuracy.mean()),
            'paired_bacc_delta':float(m.delta_bacc.mean()),
            'paired_worst_delta':float(m.delta_worst_bearing_accuracy.mean()),
            'hard_bearings':per[per.bearing.isin(HARD)].to_dict('records'),
            'new_winner':bool(m.accuracy_new.mean()>m.accuracy_old.mean() and
                              m.bacc_new.mean()>m.bacc_old.mean() and
                              m.worst_bearing_accuracy_new.mean()>=m.worst_bearing_accuracy_old.mean() and
                              (per.set_index('bearing').loc[HARD,'delta']>=0).all())}
    (OUT/'final_decision.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
