"""Out-of-fold empirical leaf intervals and time-synchronous portfolio scenarios."""
import numpy as np,pandas as pd

def intervals(train,app,method,kind):
    def setup(df):
        v=df.copy();p=v[method].to_numpy();v['gH']=np.digitize(v.Horizon,[4,7,13]);v['gP']=np.digitize(p/v.Scale,[.075,.60,1.6]);v['norm']=v.Scale
        if kind=='OrderRegime':
            v['gO']=np.digitize(v.Order_Probability,[.1,.5,.85,.985]);v['gC']=(v.Cold_Start|v.Cadence.isin(['Unobserved / peer prior','No positive order yet'])).astype(int);v['gV']=np.digitize(p,[8,30,75,150]);v['norm']=np.maximum(4,.78*p+.22*v.Scale.to_numpy());
        return v
    a=setup(train[~train.Structural_zero]);b=setup(app);a['R']=(a.Actual-a[method])/a.norm
    def q(v):
        base=np.full(len(b),a.R.quantile(v));keys=[(['gP'],75),(['gP','gH'],100),(['gP','gH','Product_Family'],100)] if kind=='Legacy' else [(['gO','gC'],35),(['gO','gC','gV'],60),(['gO','gC','gV','gH'],85),(['gO','gC','gV','Product_Family','gH'],140)]
        for k,pen in keys:
            g=a.groupby(k).R;lookup=pd.DataFrame({'n':g.size(),'v':g.quantile(v)});j=b[k].merge(lookup.reset_index(),on=k,how='left',sort=False);w=(j.n/(j.n+pen)).fillna(0).to_numpy();base=base*(1-w)+j.v.fillna(0).to_numpy()*w
        return base
    c=b[method].to_numpy();low=np.maximum(0,np.minimum(c,c+b.norm.to_numpy()*q(.10)));high=np.maximum(c,c+b.norm.to_numpy()*q(.90));pt=np.rint(c);z=b.Structural_zero.to_numpy();lo=np.floor(low) if kind=='Legacy' else np.rint(low);hi=np.ceil(high) if kind=='Legacy' else np.rint(high);return np.column_stack([np.where(z,0,lo),np.where(z,0,pt),np.where(z,0,hi)]).astype('int64')

def interval_metrics(actual,arr):
    y=np.array(actual,dtype=float);l,p,u=arr.T;wid=u-l;low=np.maximum(l-y,0);high=np.maximum(y-u,0);active=y>0
    def pin(Q,q):return float(np.mean(np.maximum(q*(y-Q),(q-1)*(y-Q))))
    return dict(Rows=len(y),Coverage=float(np.mean((l<=y)&(y<=u))),Positive_coverage=float(np.mean((l[active]<=y[active])&(y[active]<=u[active]))) if active.any() else None,Width=float(wid.mean()),Interval_score=float(np.mean(wid+10*(low+high))),P10_pinball=pin(l,.1),P50_pinball=pin(p,.5),P90_pinball=pin(u,.9))

def pick_interval(dev1,dev2,method):
    scores={k:interval_metrics(dev2.Actual,intervals(dev1,dev2,method,k)) for k in ['Legacy','OrderRegime']};k='OrderRegime' if scores['OrderRegime']['Interval_score']<scores['Legacy']['Interval_score'] and scores['OrderRegime']['Coverage']>=.75 else 'Legacy';return k,scores

def portfolio(training,apply,method):
    def aggregate(v,truth):
        w=v.copy();w['Point']=np.rint(w[method]);cols=['Point']+(['Actual'] if truth else []);return w.groupby(['Origin','Date','Horizon'],as_index=False)[cols].sum()
    hist=aggregate(training,True);u=aggregate(apply,'Actual' in apply);hist=hist[hist.Point>0].copy();hist['relative']=hist.Actual/hist.Point-1;hb=np.digitize(hist.Horizon,[4,7,13]);ab=np.digitize(u.Horizon,[4,7,13]);
    for q,lab in [(.10,'Lower_scenario'),(.90,'Upper_scenario')]:
        glob=hist.relative.quantile(q);res=[]
        for k,r in zip(ab,u.Point):
            a=hist.relative[hb==k];f=len(a)/(len(a)+16);d=(f*a.quantile(q)+(1-f)*glob) if len(a) else glob;res.append(max(0,round(r*(1+(min(0,d) if q<.5 else max(0,d))))))
        u[lab]=res
    u['Historical_month_vectors']=len(hist);return u

def paired_blocks(hold,choice):
    v=hold.copy();v['gain']=(v.Actual-np.rint(v.ML)).abs()-(v.Actual-np.rint(v[choice])).abs();arr=v.groupby('Date')[['gain','Actual']].sum().to_numpy();n=len(arr);k=3; rng=np.random.default_rng(20261121);starts=rng.integers(0,n,size=(5000,int(np.ceil(n/k))));pos=(starts[:,:,None]+np.arange(k))%n;sample=arr[pos.reshape(len(starts),-1)[:,:n]].sum(axis=1);rat=100*sample[:,0]/sample[:,1];return {'metric':'incumbent WAPE minus selected WAPE, percentage points; positive favors selected','observed_pp':float(100*arr[:,0].sum()/arr[:,1].sum()),'interval_95_pp':np.percentile(rat,[2.5,97.5]).tolist(),'resamples':len(rat),'whole_months':n,'circular_block_length':k,'note':'Paired resampling uses entire consecutive month blocks, preserving contemporaneous SKU-region dependence. Descriptive uncertainty in this one historical regime, not a guarantee for the hidden test.'}
