"""Run from the project workspace. Train four MLPs and evaluate only 2015-2017."""
import ast
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from train_numpy_baselines import encode, metrics

root = Path(__file__).resolve().parent
function = next(n for n in ast.parse((root/'baseline.py').read_text()).body if isinstance(n, ast.FunctionDef) and n.name=='load_data')
exec(compile(ast.Module(body=[function],type_ignores=[]),'baseline.py','exec'))
data,_ = load_data(Path('FPA_FOD_20221014.sqlite'))
train = data[data.FIRE_YEAR.between(1992,2014)]
val = data[data.FIRE_YEAR.between(2015,2017)]
subset_ids = pd.read_csv('outputs/wildfire_undersampled_train.csv').FOD_ID
subset = train.set_index('FOD_ID',drop=False).loc[subset_ids]
assert len(train)==180656 and len(val)==17559 and subset.FOD_ID.is_unique
assert subset.target.value_counts().tolist()==[25798,25798]
south = val.LATITUDE.to_numpy()<37
yval = val.target.to_numpy()
assert sum(south & (yval==0))==541
rows=[]
for location in (False, True):
    for method,frame in [('Weighted', train),('Undersampled', subset)]:
        raw,mean,sd,_=encode(frame,location)
        X=raw[:,1:].astype('float32')
        V=encode(val,location,mean,sd)[0][:,1:].astype('float32')
        y=(frame.target.to_numpy()==0).astype('float32')
        weights=np.ones_like(y)
        if method=='Weighted':
            for label in (0,1):
                weights[y==label]=len(y)/(2*sum((y==label).astype('int64')))
        rng=np.random.default_rng(42)
        width=32
        params=[rng.normal(0,(2/X.shape[1])**.5,(X.shape[1],width)).astype('float32'),np.zeros(width,'float32'),rng.normal(0,1/width**.5,width).astype('float32'),np.zeros(1,'float32')]
        first=[np.zeros_like(p) for p in params]
        second=[np.zeros_like(p) for p in params]
        W,b,v,c=params
        step=0
        best_loss=np.inf
        stale=0
        for epoch in range(1,151):
            order=rng.permutation(len(y))
            total=0.
            for start in range(0,len(y),256):
                ix=order[start:start+256]
                xb=X[ix]
                h=np.maximum(xb@W+b,0)
                z=h@v+c
                total+=float(np.sum(weights[ix]*(np.logaddexp(0,z)-y[ix]*z)))
                err=weights[ix]*(1/(1+np.exp(-np.clip(z,-50,50)))-y[ix])/len(ix)
                dh=err[:,None]*v*(h>0)
                grads=[xb.T@dh,dh.sum(0),h.T@err,err.sum(keepdims=True)]
                step+=1
                for p,m,s,g in zip(params,first,second,grads):
                    m*=.9
                    m+=.1*g
                    s*=.999
                    s+=.001*g*g
                    p-=.001*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-8)
            loss=total/len(y)
            if loss<best_loss-.0001:
                best_loss=loss
                stale=0
            else:
                stale+=1
            if stale>=10:
                break
        score=1/(1+np.exp(-np.clip(np.maximum(V@W+b,0)@v+c,-50,50)))
        assert np.isfinite(score).all()
        for cutoff in (.3,.4,.5,.6,.7):
            pred=(score<cutoff).astype(int)
            nfound=int(sum((yval==0)&south&(pred==0)))
            rows.append(dict(method=method,features='Calendar + location' if location else 'Calendar',cutoff=cutoff,epochs=epoch,**metrics(yval,pred),southern_natural_found=nfound,southern_recall=nfound/541,southern_false_natural=int(sum((yval==1)&south&(pred==0)))))
        print(method,location,epoch,flush=True)
df=pd.DataFrame(rows)
df.to_csv('outputs/mlp_validation_all_cutoffs.csv',index=False)
best=df.loc[df.groupby(['method','features']).macro_f1.idxmax()]
print(best[['method','features','cutoff','macro_f1','natural_precision','natural_recall','southern_natural_found','southern_false_natural']].to_string(index=False),flush=True)
