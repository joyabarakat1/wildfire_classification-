"""Weighted wildfire MLP comparison. Run from the project workspace."""
import ast, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from train_numpy_baselines import encode, metrics

root=Path(__file__).resolve().parent
out=Path('outputs/wildfire_final_analysis')
out.mkdir(parents=True,exist_ok=True)
if (out/'test.csv').exists():
    raise SystemExit('Final test already scored. See test.csv.')
loader=next(n for n in ast.parse((root/'baseline.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load_data')
exec(compile(ast.Module(body=[loader],type_ignores=[]),'baseline.py','exec'))
data,_=load_data(Path('FPA_FOD_20221014.sqlite'))
train=data[data.FIRE_YEAR.between(1992,2014)]
val=data[data.FIRE_YEAR.between(2015,2017)]
y=(train.target.to_numpy()==0).astype('float32')
yv=(val.target.to_numpy()==0).astype('float32')
weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum()))).astype('float32')
curves=[]; grid=[]; stored={}
def forward(X,params,act):
    layers=[X]
    for w,b in zip(params[:-2:2],params[1:-2:2]):
        z=layers[-1]@w+b
        layers.append(np.maximum(z,0) if act=='relu' else np.tanh(z))
    return layers,layers[-1]@params[-2]+params[-1]
def scores(z):
    return 1/(1+np.exp(-np.clip(z,-50,50)))
def fit(widths,act,location):
    name='-'.join(map(str,widths))+' '+act
    features='Calendar + location' if location else 'Calendar'
    x,mu,sd,_=encode(train,location)
    X=x[:,1:].astype('float32')
    V=encode(val,location,mu,sd)[0][:,1:].astype('float32')
    rng=np.random.default_rng(42); params=[]; prev=X.shape[1]
    for width in widths:
        params.extend([rng.normal(0,(2/prev)**.5,(prev,width)).astype('float32'),np.zeros(width,'float32')])
        prev=width
    params.extend([rng.normal(0,1/prev**.5,prev).astype('float32'),np.zeros(1,'float32')])
    m=[np.zeros_like(p) for p in params]; v=[p.copy() for p in m]
    best=np.inf; stale=step=0
    for epoch in range(1,151):
        order=rng.permutation(len(y)); total=0.
        for start in range(0,len(y),256):
            ix=order[start:start+256]
            layers,z=forward(X[ix],params,act)
            total+=float(np.sum(weights[ix]*(np.logaddexp(0,z)-y[ix]*z)))
            err=weights[ix]*(scores(z)-y[ix])/len(ix)
            grads=[None]*len(params)
            grads[-2:]=[layers[-1].T@err,err.sum(keepdims=True)]
            delta=err[:,None]*params[-2]
            for j in reversed(range(len(widths))):
                h=layers[j+1]
                dh=delta*((h>0) if act=='relu' else (1-h*h))
                grads[2*j:2*j+2]=[layers[j].T@dh,dh.sum(0)]
                if j: delta=dh@params[2*j].T
            step+=1
            for p,a,b,g in zip(params,m,v,grads):
                a*=.9; a+=.1*g
                b*=.999; b+=.001*g*g
                p-=.001*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
        tz=forward(X,params,act)[1]; vz=forward(V,params,act)[1]
        curves.append(dict(model=name,features=features,epoch=epoch,train_loss=float(np.mean(np.logaddexp(0,tz)-y*tz)),validation_loss=float(np.mean(np.logaddexp(0,vz)-yv*vz))))
        loss=total/len(y)
        if loss<best-.0001: best=loss; stale=0
        else: stale+=1
        if stale>=10: break
    score=scores(vz)
    for cutoff in (.3,.4,.5,.6,.7):
        row=dict(model=name,features=features,epochs=epoch,cutoff=cutoff,**metrics(val.target.to_numpy(),(score<cutoff).astype(int)))
        grid.append(row)
    result=max(grid[-5:],key=lambda r:r['macro_f1'])
    stored[(name,features)]=(params,mu,sd,act,location)
    print(name,features,epoch,result['macro_f1'],flush=True)
    return result
configs=[((32,),'relu'),((8,4,2),'relu'),((8,),'relu'),((32,),'tanh')]
rows=[fit(w,a,True) for w,a in configs]
assert abs(rows[0]['macro_f1']-.768279)<.00001
winner=max(range(len(rows)),key=lambda i: rows[i]['macro_f1'])
pair=[fit(*configs[winner],False),rows[winner]]
pd.DataFrame(rows+[pair[0]]).to_csv(out/'validation.csv',index=False)
pd.DataFrame(grid).to_csv(out/'cutoffs.csv',index=False)
pd.DataFrame(curves).to_csv(out/'learning_curves.csv',index=False)
(out/'frozen_choices.json').write_text(json.dumps(pair,indent=2))
for r in pair:
    params,mu,sd,act,loc=stored[r['model'],r['features']]
    np.savez(out/('location.npz' if loc else 'calendar.npz'),*params,mean=mu if loc else [],sd=sd if loc else [])
test=data[data.FIRE_YEAR.between(2018,2020)]
assert len(test)==15248
tested=[]
for r in pair:
    params,mu,sd,act,loc=stored[r['model'],r['features']]
    T=encode(test,loc,mu,sd)[0][:,1:].astype('float32')
    pred=(scores(forward(T,params,act)[1])<r['cutoff']).astype(int)
    tested.append(dict(model=r['model'],features=r['features'],cutoff=r['cutoff'],**metrics(test.target.to_numpy(),pred)))
    for region,mask in [('south',test.LATITUDE<37),('north',test.LATITUDE>=37)]:
        natural=mask & (test.target==0)
        tested[-1][region+'_found']=int((natural & (pred==0)).sum())
        tested[-1][region+'_natural']=int(natural.sum())
pd.DataFrame(tested).to_csv(out/'test.csv',index=False)
print(pd.DataFrame(tested).to_string(index=False),flush=True)
