"""Origin-aware comparisons, residual bands, price scenarios, and final ID checks."""
from pathlib import Path
import re, json
import numpy as np
import pandas as pd
from model import predict
from panel import panel_predict

KEY = ['Date','SKU_ID','Region']
DIMS = ['Product_Family','Business_Unit','Customer_Name','Sales_Channel']
ORIGINS = ['2022-01','2023-08','2025-03']  # three disjoint 19-month windows
BASE = ['Seasonal_naive','Recent_mean','Croston_SBA']

def monthnum(a):
    s = pd.Series(a, copy=False).astype('string'); return pd.to_numeric(s.str[:4], errors='coerce')*12 + pd.to_numeric(s.str[5:7], errors='coerce')-1

def structural_zero(f,master):
    m=master.set_index('SKU_ID'); l=f.SKU_ID.map(m.Launch_Date); e=f.SKU_ID.map(m.EOL_Date)
    return ((l.notna() & (f.Date<l)) | (e.notna() & (f.Date>e))).fillna(False).to_numpy(dtype=bool)

def make_baselines(hist,future,master,origin):
    h=hist.loc[hist.Demand.notna(), ['Date','SKU_ID','Region','Product_Family','Demand']].copy()
    h['t']=monthnum(h.Date); o=int(monthnum([origin]).iloc[0]); start=int(h.t.min())
    pair=['SKU_ID','Region']; ix=pd.MultiIndex.from_frame(future[pair]); grid=h.pivot(index=pair,columns='t',values='Demand').reindex(columns=range(start,o+1)); a=grid.to_numpy(dtype=float)
    # Missing months are masked in level estimates and do not advance demand exposure for SBA.
    count=np.isfinite(a[:,-12:]).sum(1); avg=np.divide(np.nansum(a[:,-12:],axis=1),count,out=np.full(len(a),np.nan),where=count>0)
    anyn=np.isfinite(a).sum(1); old=np.divide(np.nansum(a,1),anyn,out=np.zeros(len(a)),where=anyn>0); avg=np.where(np.isfinite(avg),avg,old)
    k=grid.index.get_indexer(ix); known=k>=0; ksafe=np.maximum(k,0)
    groupmean=h[h.t>o-12].groupby('Product_Family').Demand.mean(); prior=future.Product_Family.map(groupmean).fillna(h.Demand.mean()).to_numpy(dtype=float)
    m=np.where(known,avg[ksafe],prior); j=monthnum(future.Date).to_numpy(dtype=int); s=o-((o-j)%12)-start
    seasonal=a[ksafe,np.clip(s,0,a.shape[1]-1)]; seasonal=np.where(known & np.isfinite(seasonal),seasonal,m)
    size=np.zeros(len(a)); interval=np.ones(len(a)); elapsed=np.zeros(len(a)); seen=np.zeros(len(a),bool)
    for x in a.T:
        good=np.isfinite(x); elapsed+=good; pos=good & (x>0); new=pos & ~seen; repeat=pos & seen
        size[new]=x[new]; interval[new]=elapsed[new]; size[repeat]+=.1*(x[repeat]-size[repeat]); interval[repeat]+=.1*(elapsed[repeat]-interval[repeat]); elapsed[pos]=0; seen|=pos
    sba=.95*size/np.maximum(interval,1); sba=np.where(known,sba[ksafe],prior); b=pd.DataFrame(dict(Seasonal_naive=seasonal,Recent_mean=m,Croston_SBA=sba),index=future.index)
    return b.mask(np.broadcast_to(structural_zero(future,master)[:,None],b.shape),0.)

def backtest(hist,test,master,macro,events,out,vintage=None):
    records=[]; summary=[]; cand=[]
    for o in ORIGINS+['2026-10']:
        lo=pd.Period(o,'M'); last=str(lo+19); fm,fx=master,macro
        if vintage is not None and o in ORIGINS: train,fm,fx=vintage(o)
        else: train=hist[hist.Date<=o].copy()
        if o== '2026-10': future=test.copy().reset_index(drop=True); actual=None
        else:
            v=hist.loc[(hist.Date>o)&(hist.Date<=last)].reset_index(drop=True)
            future=v[KEY+DIMS].copy(); future['Year']=future.Date.str[:4].astype(int); future['Month']=future.Date.str[5:7].astype(int)
            future['SKU_Description']=future.SKU_ID.map(master.set_index('SKU_ID').SKU_Description); actual=v.Demand.where(v.Score_Eligible.eq(1)).to_numpy(float)
        assert not future.duplicated(KEY).any() and train.Date.max()<=o and future.Date.min()>o
        b=make_baselines(train,future,fm,o); p=predict(train.copy(),future.copy(),fm.copy(),fx.copy(),events.copy(),o)
        if not p.index.equals(future.index): raise ValueError('Prediction index changed')
        p['Driver_panel']=panel_predict(train,future,fm,fx,events,o,p.Prediction.to_numpy()); p['Ensemble']=.50*p.Prediction+.50*p.Driver_panel
        cols=[c for c in ['Prediction','ML','Structural','Driver_panel','Ensemble'] if c in p.columns]; assert cols and p[cols].notna().all().all() and np.isfinite(p[cols]).all().all()
        allpred=pd.concat([future[KEY+DIMS],b,p.reset_index(drop=True)],axis=1)
        cand=list(dict.fromkeys(BASE+cols)); z=structural_zero(future,fm); allpred['Structural_zero']=z
        allpred[cand]=allpred[cand].clip(lower=0); allpred.loc[z,cand]=0; allpred['Scale']=pd.to_numeric(allpred.get('Scale',allpred.Recent_mean),errors='coerce').fillna(allpred.Recent_mean).clip(lower=5)
        allpred['Origin']=o; allpred['Horizon']=(monthnum(future.Date)-int(monthnum([o]).iloc[0])).astype(int)
        if actual is None: final=allpred; continue
        eligible=np.isfinite(actual); allpred=allpred.loc[eligible].copy(); actual=actual[eligible]; allpred['Actual']=actual; records.append(allpred)
        for method in cand:
            q=np.rint(allpred[method]); den=actual.sum(); summary.append([o, str(lo+1),last,method,len(q),int(den),np.abs(q-actual).sum()/den,(q-actual).sum()/den])
        print('backtest',o, {r[3]:round(100*r[6],2) for r in summary if r[0]==o},flush=True)
    cv=pd.concat(records,ignore_index=True); dev=cv[cv.Origin!=ORIGINS[-1]]; hold=cv[cv.Origin==ORIGINS[-1]].copy()
    scores={k:float((np.rint(dev[k])-dev.Actual).abs().sum()/dev.Actual.sum()) for k in cand}; chosen=min(scores,key=scores.get)
    # Frozen decision: last fold is not used for model selection or fitting its own bands.
    def interval(train, apply):
        def setup(x):
            f=x.copy(); f['BandH']=pd.cut(f.Horizon,[0,3,6,12,19],labels=False); f['BandP']=np.digitize(f[chosen]/f.Scale,[.075,.60,1.6]); return f
        a=setup(train[~train.Structural_zero]); a['Residual']=(a.Actual-a[chosen])/a.Scale; b=setup(apply)
        def estimate(q):
            base=np.full(len(b),a.Residual.quantile(q));
            for k in [['BandP'],['BandP','BandH'],['BandP','BandH','Product_Family']]:
                g=a.groupby(k,dropna=False).Residual.agg(n='size',val=lambda x: x.quantile(q)); g=g.reset_index(); g=b[k].merge(g,on=k,how='left',sort=False); shrink=(g.n/(g.n+100)).fillna(0).to_numpy(); base=base*(1-shrink)+g.val.fillna(0).to_numpy()*shrink
            return base
        cen=b[chosen].to_numpy(float); low=np.maximum(0,np.minimum(cen,cen+b.Scale.to_numpy()*estimate(.10))); high=np.maximum(cen,cen+b.Scale.to_numpy()*estimate(.90)); zero=b.Structural_zero.to_numpy()
        return np.column_stack([np.where(zero,0,np.floor(low)),np.rint(cen),np.where(zero,0,np.ceil(high))]).astype('int64')
    hold[['P10','P50','P90']]=interval(dev,hold); final[['P10','P50','P90']]=interval(cv,final)
    # Honest out-of-time coverage. Final intervals refit on all *historical* out-of-fold residuals.
    hold['Covered']=(hold.Actual>=hold.P10)&(hold.Actual<=hold.P90)
    hold.to_csv(out/'holdout.csv.gz',index=False,float_format='%.5f'); pd.DataFrame(summary,columns=['Origin','Start','End','Method','Rows','Actual_units','WAPE','Bias']).to_csv(out/'model_comparison.csv',index=False)
    e=hold.P50-hold.Actual; hold['error']=e; hold['abs_error']=e.abs(); tbl=[]
    for key in ['Product_Family','Region','Horizon','Sales_Channel']:
        for k,val in hold.groupby(key,dropna=False):
            den=val.Actual.sum(); tbl.append([key,k,len(val),den,val.abs_error.sum()/den if den else None,val.error.sum()/den if den else None,val.Covered.mean()]);
    pd.DataFrame(tbl,columns=['Dimension','Level','Rows','Actual_units','WAPE','Bias','Interval_coverage']).to_csv(out/'accuracy_by_segment.csv',index=False)
    f=final.merge(test[['Date','SKU_ID','Region','SKU_Description']],on=KEY,validate='one_to_one',sort=False); f=price_forecast(f,hist,master,events)
    f.to_csv(out/'forecast_detail.csv.gz',index=False,float_format='%.5f'); sub=f[KEY+['P50']].rename(columns={'P50':'Units_Sold_Forecast'}); sub.to_csv(out/'submission.csv',index=False)
    levels=[]
    for label,k in [('Company',[]),('Business unit',['Business_Unit']),('Family',['Business_Unit','Product_Family']),('Region',['Region']),('Family / Region',['Product_Family','Region']),('SKU',['SKU_ID'])]:
        g=f.groupby(['Date']+k,as_index=False)[['P50','P90','Revenue_Forecast_USD']].sum().rename(columns={'P50':'Point_units','P90':'Sum_leaf_P90_capacity'}); g['Level']=label; levels.append(g)
    pd.concat(levels,ignore_index=True).to_csv(out/'reconciled_plan.csv.gz',index=False,float_format='%.2f')
    verify_submission(sub,test,master,f); info=dict(selected=chosen,selection_wape=scores,holdout_origin=ORIGINS[-1],holdout_wape=float(e.abs().sum()/hold.Actual.sum()),holdout_bias=float(e.sum()/hold.Actual.sum()),holdout_coverage=float(hold.Covered.mean()),holdout_rows=len(hold),holdout_actual_units=float(hold.Actual.sum()),point_units=int(f.P50.sum()),forecast_rows=len(f),sku_regions=f.groupby(['SKU_ID','Region']).ngroups,structural_zero_rows=int(f.Structural_zero.sum()),estimated_revenue=float(f.Revenue_Forecast_USD.sum()),origins=ORIGINS)
    (out/'scorecard.json').write_text(json.dumps(info,indent=2)); print('Decision and holdout',info,flush=True)

def price_forecast(f,hist,master,events):
    latest=hist[hist.Unit_Price_USD.gt(0)].groupby(['SKU_ID','Date'],as_index=False).Unit_Price_USD.median().sort_values('Date').drop_duplicates('SKU_ID',keep='last'); prices=latest.set_index('SKU_ID').Unit_Price_USD
    m=master.set_index('SKU_ID'); anchors=m.copy(); anchors['p']=prices; latest_yr=latest.set_index('SKU_ID').Date.str[:4].astype(int)
    # Normalize old price evidence to the forecast origin using announced January hikes.
    hikes={int(r.Start_Date[:4]):float(re.search(r'(\d+(?:\.\d+)?)%',r.Description).group(1))/100 for r in events.itertuples() if 'Annual list-price' in r.Description and re.search(r'(\d+(?:\.\d+)?)%',r.Description)}
    for year,pct in hikes.items():
        if year<=2026: anchors.loc[latest_yr.reindex(anchors.index).lt(year).fillna(False),'p']*=1+pct
    anchor=f.SKU_ID.map(anchors.p); src=np.where(anchor.notna(),'Last observed SKU list price',''); repl=f.SKU_ID.map(m.Replaces_SKU).map(anchors.p); src=np.where(anchor.isna()&repl.notna(),'Predecessor list price',src); anchor=anchor.fillna(repl)
    g=anchors.groupby(['Product_Family','Size_Class']).p.median(); peer=g.reindex(pd.MultiIndex.from_arrays([f.Product_Family,f.SKU_ID.map(m.Size_Class)])).to_numpy(); src=np.where(anchor.isna(),'Family/size or portfolio median',src); anchor=anchor.fillna(pd.Series(peer,index=f.index)).fillna(anchors.p.median());
    for year,pct in hikes.items():
        if year>2026: anchor=anchor*(1+(f.Date.str[:4].astype(int)>=year)*pct)
    f=f.copy(); f['Price_basis']=src; f['Estimated_Unit_Price_USD']=anchor.round(2); f['Revenue_Forecast_USD']=(f.P50*f.Estimated_Unit_Price_USD).round(2); return f

def verify_submission(sub,test,master,detail):
    assert list(sub.columns)==KEY+['Units_Sold_Forecast'] and len(sub)==len(test)
    pd.testing.assert_frame_equal(sub[KEY].reset_index(drop=True),test[KEY].reset_index(drop=True),check_dtype=False)
    assert not sub.duplicated(KEY).any() and sub.Units_Sold_Forecast.notna().all() and pd.api.types.is_integer_dtype(sub.Units_Sold_Forecast)
    assert sub.Units_Sold_Forecast.ge(0).all() and (detail.P10<=detail.P50).all() and (detail.P50<=detail.P90).all() and detail.P10.ge(0).all()
    assert sub.loc[structural_zero(test,master),'Units_Sold_Forecast'].eq(0).all(); assert np.array_equal(detail.P50,sub.Units_Sold_Forecast)
