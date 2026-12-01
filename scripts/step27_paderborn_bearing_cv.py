"""Step 27: Paderborn bearing-disjoint 5-fold cross-validation.

Purpose: validate Step 26's multispeed+ClusterAlign on DIFFERENT physical bearings.
- In each fold, source bearings and target bearings are disjoint.
- Source training uses old bearings at 1500 rpm (single) or 1500+900 rpm (multi).
- Target adaptation uses 900 rpm recordings 1..10 WITHOUT TARGET LABELS.
- Target evaluation uses only 900 rpm recordings 11..20.
- Each bearing is target in ONE fold. Windows from the same recording cannot leak.
- Labels are used to STRATIFY FOLDS and to EVALUATE, never in UDA training.
- The Paderborn dataset and prior results have been inspected: results are
  repeated bearing-held-out EXPLORATORY CV, not untouched external validation.

Install: pip install numpy pandas scikit-learn torch
Run:    python scripts\\step27_paderborn_bearing_cv.py
Quick:  python scripts\\step27_paderborn_bearing_cv.py --quick
Resume: python scripts\\step27_paderborn_bearing_cv.py --resume
All feature groups: python scripts\\step27_paderborn_bearing_cv.py --groups all physics_time physics_envelope no_envo_3_50_7_00
"""
from __future__ import annotations
import argparse, copy, json, random, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, recall_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / 'data/processed/paderborn_features_v2.csv'
DEFAULT_OUT = ROOT / 'results/paderborn_step27_bearing_cv'
SPEED_1500, SPEED_900 = 'N15_M07_F10', 'N09_M07_F10'
CLASSES = ['healthy', 'inner', 'outer']
META = {'bearing','fault','origin','condition','rpm','torque_nm','force_n','measurement','window'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH = 64
CFG = {'kmeans_iter':10, 'lam_pl':0.3, 'lam_align':0.1,
       'max_share':0.75, 'min_per_class':6}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type == 'cuda': torch.cuda.manual_seed_all(seed)


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(n,128), nn.ReLU(), nn.Dropout(.2),
                                  nn.Linear(128,64), nn.ReLU())
        self.classifier = nn.Linear(64,3)
    def forward(self,x): return self.classifier(self.feat(x))


def load(csv):
    d = pd.read_csv(csv)
    need = {'bearing','fault','condition','measurement','window'}
    if not need <= set(d.columns): raise ValueError(f'CSV missing {need-set(d.columns)}')
    d = d[d.fault.isin(CLASSES) & d.condition.isin([SPEED_1500,SPEED_900])].copy()
    d['bearing'] = d.bearing.astype(str)
    d['measurement'] = pd.to_numeric(d.measurement,errors='raise').astype(int)
    if d.empty: raise ValueError('No Paderborn samples matched speed/labels')
    names = [c for c in d.columns if c not in META and pd.api.types.is_numeric_dtype(d[c])]
    if len(names) != 76: print(f'WARNING: {len(names)} numeric feature columns (expected 76)')
    if not np.isfinite(d[names].to_numpy(dtype=float)).all(): raise ValueError('NaN/Inf in feature columns')
    labs = d.groupby('bearing').fault.nunique()
    if (labs != 1).any(): raise ValueError('A physical bearing has conflicting labels')
    if d.duplicated(['bearing','condition','measurement','window']).any():
        raise ValueError('Duplicate recording/window metadata')
    # All target bearings need 900 rpm, with adaptation and test recordings.
    d900 = d[d.condition == SPEED_900]
    both = set(d[d.condition == SPEED_1500].bearing) & set(d900.bearing)
    usable = []
    for b in sorted(both):
        b900 = d900[d900.bearing == b]
        if (b900.measurement.le(10).any() and b900.measurement.gt(10).any()): usable.append(b)
    d = d[d.bearing.isin(usable)].copy()
    per = d.groupby('bearing').fault.first()
    counts = per.value_counts().reindex(CLASSES,fill_value=0)
    if (counts < 5).any(): raise ValueError(f'Need >=5 bearings/class for 5 folds: {counts.to_dict()}')
    groups = {'all':names,
              'physics_time':[c for c in names if c.startswith(('pk_','t_'))],
              'physics_envelope':[c for c in names if c.startswith(('pk_','envo_','env_'))],
              'no_envo_3_50_7_00':[c for c in names if c not in {'envo_3.50','envo_7.00'}]}
    for g,features in groups.items():
        if not features: raise ValueError(f'No features for {g}')
    print('Bearings used:', len(per), 'by class:',counts.to_dict(),
          '| 1500/900 windows:',(d.condition == SPEED_1500).sum(),(d.condition == SPEED_900).sum())
    return d, groups, per


def build_folds(per, nfold=5, seed=2026):
    """Deterministic round-robin stratification by physical bearing ID."""
    rng = np.random.default_rng(seed)
    folds = [list() for _ in range(nfold)]
    for c in CLASSES:
        ids = np.array(sorted(per.index[per == c]),dtype=object)
        rng.shuffle(ids)
        for i,b in enumerate(ids): folds[i % nfold].append(str(b))
    assert len(set(sum(folds,[]))) == len(per)
    assert all(set(per.loc[fold]) == set(CLASSES) for fold in folds)
    return [sorted(x) for x in folds]


def y_of(d): return np.array([CLASSES.index(v) for v in d.fault],dtype=np.int64)
def X_of(d, cols, scaler): return scaler.transform(d[cols].to_numpy(float)).astype('float32')


def train_source(X,y,seed,epochs):
    seed_all(seed)
    net=Net(X.shape[1]).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    xt=torch.as_tensor(X,device=DEVICE); yt=torch.as_tensor(y,device=DEVICE)
    rng=np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(rng.permutation(len(X)),max(1,int(np.ceil(len(X)/BATCH)))):
            if len(idx)<2:continue
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xt[idx]),yt[idx]).backward(); opt.step()
    return net


def predict(net,X):
    net.eval()
    x=torch.as_tensor(X,device=DEVICE)
    with torch.no_grad():
        return np.concatenate([net(z).argmax(1).cpu().numpy() for z in x.split(256)])


def mmd_rbf(x,y):
    v=torch.cat([x,y],dim=0)
    d=(v.square().sum(1,keepdim=True) + v.square().sum(1).unsqueeze(0)-2*v@v.t()).clamp_min(0)
    with torch.no_grad():
        pos=d[d>1e-12]; bw=pos.median().clamp(min=1e-5) if pos.numel() else d.new_tensor(1.)
    K=sum(torch.exp(-d/(bw*k)) for k in (.5,1.,2.,4.))/4.
    n=len(x)
    return K[:n,:n].mean()+K[n:,n:].mean()-2*K[:n,n:].mean()


@torch.no_grad()
def cluster_from_source(net,sx,sy,tx):
    net.eval()
    fs=F.normalize(net.feat(sx),dim=1); ft=F.normalize(net.feat(tx),dim=1)
    cs=torch.stack([fs[sy==k].mean(0) for k in range(3)])
    cs=F.normalize(cs,dim=1)
    labels=(ft@cs.t()).argmax(1)
    for _ in range(CFG['kmeans_iter']):
        new=cs.clone()
        for k in range(3):
            if (labels==k).any(): new[k]=ft[labels==k].mean(0)
        cs=F.normalize(new,dim=1)
        nxt=(ft@cs.t()).argmax(1)
        if torch.equal(labels,nxt):break
        labels=nxt
    return labels


def adapt_model(base,X,y,A,seed,mode,epochs):
    if mode not in {'mmd','cluster'}: raise ValueError(mode)
    seed_all(seed+2000)
    model=copy.deepcopy(base).to(DEVICE)
    teacher=copy.deepcopy(base).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    sx=torch.as_tensor(X,device=DEVICE); sy=torch.as_tensor(y,device=DEVICE)
    tx=torch.as_tensor(A,device=DEVICE)
    rng=np.random.default_rng(seed+2000)
    nsteps=max(1,int(np.ceil(len(X)/BATCH)))
    guards=0; last_counts=[0,0,0]
    for ep in range(epochs):
        model.train()
        if mode=='cluster':
            labs=cluster_from_source(teacher,sx,sy,tx)
            counts=torch.bincount(labs,minlength=3).cpu().tolist()
            last_counts=counts
            good=min(counts)>=CFG['min_per_class'] and max(counts)/max(1,sum(counts))<=CFG['max_share']
            if not good:guards+=1
        else:good=False
        for ii in np.array_split(rng.permutation(len(X)),nsteps):
            if len(ii)<3:continue
            fs=model.feat(sx[ii]); loss=F.cross_entropy(model.classifier(fs),sy[ii])
            if mode=='mmd':
                jj=rng.choice(len(A),len(ii),replace=len(A)<len(ii))
                loss=loss+.08*mmd_rbf(fs,model.feat(tx[jj]))
            elif good:
                jj=rng.choice(len(A),min(len(ii),len(A)),replace=False)
                jt=torch.as_tensor(jj,device=DEVICE)
                ft=model.feat(tx[jt]); tl=labs[jt]
                pl=F.cross_entropy(model.classifier(ft),tl)
                align=loss.new_zeros(()); cnt=0
                for k in range(3):
                    si=sy[ii].eq(k); ti=tl.eq(k)
                    if int(si.sum())>=2 and int(ti.sum())>=2:
                        align+=(fs[si].mean(0)-ft[ti].mean(0)).square().sum();cnt+=1
                if cnt:align=align/cnt
                ramp=min(1.,(ep+1)/max(1.,epochs*.4))
                loss=loss+ramp*(CFG['lam_pl']*pl+CFG['lam_align']*align)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {mode} loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            if mode=='cluster':
                with torch.no_grad():
                    for t,p in zip(teacher.parameters(),model.parameters()): t.mul_(.99).add_(p,alpha=.01)
    return model,{'guard_off':guards,'adapt_epochs':epochs,'last_cluster_counts':last_counts}


def result_row(y,pred,bearing,fold,group,method,seed,assumption,diagnostics=None):
    recall=recall_score(y,pred,labels=[0,1,2],average=None,zero_division=0)
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    bp=pd.DataFrame({'bearing':bearing,'correct':(np.asarray(y)==np.asarray(pred)).astype(float)})
    ba=bp.groupby('bearing').correct.mean()
    return {'fold':fold,'features':group,'method':method,'seed':seed,'assumption':assumption,
            'n_test_windows':len(y),'n_target_bearings':len(ba),
            'accuracy':float(accuracy_score(y,pred)),
            'bacc':float(recall.mean()),
            'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            'healthy_recall':float(recall[0]),'inner_recall':float(recall[1]),
            'outer_recall':float(recall[2]),'min_recall':float(recall.min()),
            'bearing_avg_accuracy':float(ba.mean()),
            'worst_bearing_accuracy':float(ba.min()),
            'confusion_matrix':json.dumps(cm.tolist()),
            'adapt_diagnostics':json.dumps(diagnostics or {})}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',default=str(DEFAULT_CSV))
    ap.add_argument('--out',default=str(DEFAULT_OUT))
    ap.add_argument('--groups',nargs='+',choices=['all','physics_time','physics_envelope','no_envo_3_50_7_00'],default=['physics_envelope','all'])
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--epochs',type=int,default=70)
    ap.add_argument('--adapt-epochs',type=int,default=35)
    args=ap.parse_args()
    csv=Path(args.csv);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if not csv.exists():raise FileNotFoundError(csv)
    d,groups,per=load(csv)
    folds=build_folds(per)
    feature_groups=['physics_envelope'] if args.quick else args.groups
    seeds=[0] if args.quick else [0,1,2]
    epochs=6 if args.quick else args.epochs
    adapt_epochs=4 if args.quick else args.adapt_epochs
    fold_indices=[0] if args.quick else range(5)
    tag='quick_' if args.quick else ''
    output=out/f'{tag}scores.csv'; bearing_file=out/f'{tag}predictions.csv'
    # Fingerprint prevents accidental resume with changed protocols.
    config={'file':str(csv.resolve()),'sha256':hashlib.sha256(csv.read_bytes()).hexdigest(),
            'folds':folds,'groups':feature_groups,'seeds':seeds,'epochs':epochs,
            'adapt_epochs':adapt_epochs,'classes':CLASSES,'speeds':[SPEED_1500,SPEED_900],
            'recording_split':'adapt <=10; test >10','cluster_config':CFG,
            'note':'Target labels only for stratifying/evaluation; 900rpm adapt labels never used for training'}
    config_bytes=json.dumps(config,sort_keys=True).encode();fingerprint=hashlib.sha256(config_bytes).hexdigest()
    manifest=out/f'{tag}manifest.json'
    if args.resume and manifest.exists():
        prev=json.loads(manifest.read_text(encoding='utf-8'))
        if prev['fingerprint']!=fingerprint:raise RuntimeError('Resume config/data changed! Use a new --out')
    elif output.exists():
        raise RuntimeError(f'{output} already exists: use --resume or new --out')
    manifest.write_text(json.dumps({'fingerprint':fingerprint,'config':config},ensure_ascii=False,indent=2),encoding='utf-8')
    rows=pd.read_csv(output).to_dict('records') if args.resume and output.exists() else []
    preds=pd.read_csv(bearing_file).to_dict('records') if args.resume and bearing_file.exists() else []
    done={(int(r['fold']),r['features'],r['method'],int(r['seed'])) for r in rows}
    print(f'=== Step 27 Bearing-disjoint CV | device={DEVICE} | folds={len(fold_indices)} | groups={feature_groups} ===',flush=True)
    print('Every bearing is evaluated once across 5 folds; Target Adapt labels NEVER used in training.',flush=True)

    def store(fold,group,method,seed,assump,y,pred,te,log=None):
        key=(fold,group,method,seed)
        if key in done:return
        r=result_row(y,pred,te.bearing.to_numpy(),fold,group,method,seed,assump,log)
        rows.append(r);done.add(key)
        pd.DataFrame(rows).to_csv(output,index=False,encoding='utf-8-sig')
        aux=te[['bearing','measurement','window']].reset_index(drop=True)
        for j in range(len(y)):
            preds.append({'fold':fold,'features':group,'method':method,'seed':seed,
                          'bearing':aux.bearing.iloc[j], 'measurement':int(aux.measurement.iloc[j]),
                          'window':aux.window.iloc[j], 'true':int(y[j]),'pred':int(pred[j])})
        pd.DataFrame(preds).to_csv(bearing_file,index=False,encoding='utf-8-sig')
        print(f'fold={fold} {group:<18} {method:<23} s={seed} ACC={r["accuracy"]:.3f} '
              f'BACC={r["bacc"]:.3f} H/I/O={r["healthy_recall"]:.3f}/'
              f'{r["inner_recall"]:.3f}/{r["outer_recall"]:.3f} '
              f'guard={None if not log else log.get("guard_off")}',flush=True)

    for fold in fold_indices:
        held=set(folds[fold]); src=d[~d.bearing.isin(held)]
        target=d[d.bearing.isin(held) & d.condition.eq(SPEED_900)]
        at=target[target.measurement<=10].copy()
        te=target[target.measurement>10].copy()
        assert not set(src.bearing)&set(target.bearing)
        assert not set(zip(at.bearing,at.measurement))&set(zip(te.bearing,te.measurement))
        s1500=src[src.condition==SPEED_1500]
        multi=src.copy()
        if any(set(s1500.fault)!=set(CLASSES) for _ in [0]):raise ValueError('Source missing class')
        yte=y_of(te)
        print(f'\nFOLD {fold+1}/5 target={sorted(held)} | adapt={len(at)} test={len(te)}',flush=True)
        for group in feature_groups:
            cols=groups[group]
            sc1=StandardScaler().fit(s1500[cols].to_numpy(float))
            scm=StandardScaler().fit(multi[cols].to_numpy(float))
            sct=StandardScaler().fit(at[cols].to_numpy(float))
            # RF controls: raw features for RF; target-normalized RF is an explicit separate assumption.
            for method,tra,xt,assump in [
                ('RF single',s1500[cols].to_numpy(float),te[cols].to_numpy(float),'1500-only'),
                ('RF single + TargetNorm',sc1.transform(s1500[cols]),sct.transform(te[cols]),'1500-only'),
                ('RF multispeed',multi[cols].to_numpy(float),te[cols].to_numpy(float),'multispeed')]:
                if (fold,group,method,42) in done:continue
                src_y=y_of(s1500 if assump=='1500-only' else multi)
                rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=-1,
                                          random_state=42,max_features='sqrt')
                pred=rf.fit(tra,src_y).predict(xt)
                store(fold,group,method,42,assump,yte,pred,te)
            for scenario,ss,scaler,assump in [('single',s1500,sc1,'1500-only'),
                                             ('multispeed',multi,scm,'multispeed')]:
                X=X_of(ss,cols,scaler);ys=y_of(ss)
                A=X_of(at,cols,scaler);T=X_of(te,cols,scaler)
                for seed in seeds:
                    methods=[f'MLP {scenario}',f'MLP {scenario} + MMD',f'MLP {scenario} + ClusterAlign']
                    if scenario=='single':methods.append('MLP single + TargetNorm')
                    if all((fold,group,m,seed) in done for m in methods):continue
                    t0=time.time()
                    base=train_source(X,ys,seed,epochs)
                    store(fold,group,f'MLP {scenario}',seed,assump,yte,predict(base,T),te)
                    if scenario=='single':
                        store(fold,group,'MLP single + TargetNorm',seed,assump,yte,
                              predict(base,X_of(te,cols,sct)),te)
                    for mode,suffix in [('mmd','MMD'),('cluster','ClusterAlign')]:
                        name=f'MLP {scenario} + {suffix}'
                        if (fold,group,name,seed) in done:continue
                        trained,log=adapt_model(base,X,ys,A,seed,mode,adapt_epochs)
                        store(fold,group,name,seed,assump,yte,predict(trained,T),te,log)
                    print(f'  trained fold {fold+1} / {group} / {scenario} / seed {seed} in {time.time()-t0:.1f}s',flush=True)
    scores=pd.DataFrame(rows)
    metrics=['accuracy','bacc','macro_f1','healthy_recall','inner_recall','outer_recall',
             'min_recall','bearing_avg_accuracy','worst_bearing_accuracy']
    summary=(scores.groupby(['assumption','features','method'],as_index=False)[metrics]
             .agg(['mean','std']))
    summary.columns=['_'.join([str(z) for z in col if z]) if isinstance(col,tuple) else col for col in summary.columns]
    summary.to_csv(out/f'{tag}summary.csv',index=False,encoding='utf-8-sig')
    print('\n=== 5-FOLD × SEED RESULTS (means, NOT 1-fold maximum) ===')
    preferred=['assumption','features','method','accuracy_mean','bacc_mean','healthy_recall_mean',
               'inner_recall_mean','outer_recall_mean','bearing_avg_accuracy_mean','bacc_std']
    print(summary.sort_values('bacc_mean',ascending=False)[preferred].round(3).to_string(index=False))
    print('\nSaved:',output,'\n',bearing_file,'\n',out/f'{tag}summary.csv',flush=True)
    print('CAVEAT: bearing-held-out CV in an explored dataset, not a never-inspected external test.')

if __name__=='__main__':main()
