"""Complementary shrinkage model: fit log order size and the probability of an order separately.
Fits only at the supplied origin. Forecast median of a zero / lognormal mixture, not a rolling mean.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

def panel_predict(history,future,master,macro,events,origin,cold_fallback):
    pair=['SKU_ID','Region']; mh=history[history.Demand.notna()].copy(); mh=mh.sort_values('Date'); nobs=len(mh); stitched=pd.concat([mh[pair],future[pair]],ignore_index=True); gi,ids=pd.factorize(pd.MultiIndex.from_frame(stitched),sort=False); groups=len(ids); gh,gf=gi[:nobs],gi[nobs:]; freq='M'; t0=pd.Period(mh.Date.min(),freq); ot=pd.Period(origin,freq).ordinal-t0.ordinal; allmonths=pd.period_range(t0,max(pd.Period(future.Date.max(),freq),pd.Period(origin,freq)),freq=freq); names=allmonths.astype(str); tm={a:i for i,a in enumerate(names)}; th=mh.Date.map(tm).to_numpy(int); tf=future.Date.map(tm).to_numpy(int); T=len(names); tt=np.arange(T); mo=(tt+t0.month-1)%12; d=np.full((groups,T),np.nan); d[gh,th]=mh.Demand.to_numpy(float);
    fmeta=ids.to_frame(index=False); fmeta.columns=pair; m=master.set_index('SKU_ID'); fam,fl=pd.factorize(fmeta.SKU_ID.map(m.Product_Family).fillna('Other')); reg,rl=pd.factorize(fmeta.Region); sku,sl=pd.factorize(fmeta.SKU_ID); app,al=pd.factorize(fmeta.SKU_ID.map(m.Powertrain_Application).fillna('Universal')); nreg=len(rl); nf=len(fl); ns=len(sl)
    # Monthly covariates are supplied scenarios. Fit their scales and coefficients from origin history only.
    mac=macro.set_index('Date').reindex(names).apply(pd.to_numeric,errors='coerce'); xs=[]
    for c,lagset in [('ISM_Manufacturing_PMI',(1,3)),('Auto_Production_YoY_Pct',(1,3)),('Vehicle_Inventory_Days',(1,3)),('New_Vehicle_Orders_Index',(1,3)),('Industrial_Util_Rate_Pct',(2,)),('Raw_Material_Cost_Index',(2,)),('Fuel_Price_Index',(2,)),('EV_Adoption_Index',(2,))]:
        z=mac[c].ffill(); mean=z.iloc[:ot+1].mean(); sd=max(z.iloc[:ot+1].std(),1.e-4); z=(z-mean)/sd
        for lag in lagset: xs.append(z.shift(lag).fillna(0).clip(-4,4).to_numpy())
    xs += [(tt-ot)/30]; X=np.array(xs).T; p=X.shape[1]
    # Calendar event context, including the month following shutdowns. Separate calendar-month and event effects.
    calendar=np.zeros((groups,T),dtype=int)
    for e in events.itertuples():
        s=e.Start_Date[:7]; en=e.End_Date[:7] if pd.notna(e.End_Date) else names[-1]; desc=e.Description.lower(); mask=(names>=s)&(names<=en)
        if 'lunar new year' in desc: typ=1
        elif 'ramadan' in desc: typ=2
        elif 'lockdown' in desc: typ=3
        elif 'summer plant shutdown' in desc or 'retooling weeks' in desc: typ=4
        else: continue
        if e.Scope_Type!='Region': continue
        affected=fmeta.Region.eq(e.Scope_Value).to_numpy(); calendar[np.ix_(affected,mask)]=typ
        if typ in [1,2,4]:
            aft=tt[(names==en)]+1
            if len(aft) and aft[0]<T: calendar[np.ix_(affected,aft)]=typ+4
    zz=np.isfinite(d)&(d>0); g,t=np.where(zz); y=np.log(d[g,t]); w=.52+.48*np.exp(-(ot-t)/33); gap=np.maximum(0,ot-t); w*=np.where((names[t]>='2020-02')&(names[t]<='2020-07'),.5,1); w*=np.where((fmeta.SKU_ID.str.slice(0,3).to_numpy()[g]=='ELA')&(names[t]>='2021-03')&(names[t]<='2022-09'),.6,1)
    def sumby(k,v,n): return np.bincount(k,weights=v,minlength=n)
    def avg(k,v,n,weight,prior): return sumby(k,v*weight,n)/(sumby(k,weight,n)+prior)
    cnt=sumby(g,w,groups); I=avg(g,y,groups,w,.000001); intercept=I.copy(); seas=np.zeros((nreg,12)); famsea=np.zeros((nf,12)); pairsea=np.zeros((groups,12)); event=np.zeros((nreg,9)); slope=np.zeros((ns,p)); bFam=np.zeros((nf,p)); bApp=np.zeros((len(al),p)); base=np.zeros((groups,T));
    rix=reg[g]*12+mo[t]; fix=fam[g]*12+mo[t]; six=g*12+mo[t]; eix=reg[g]*9+calendar[g,t]
    # Alternating penalized additive fit; local macro effects are partial-pooled by family/SKU.
    def ridge(k,n,z,ww,pen):
        xt=X[t]; H=np.stack([sumby(k,ww*xt[:,i]*xt[:,j],n) for i in range(p) for j in range(p)],axis=-1).reshape(n,p,p); v=np.stack([sumby(k,ww*xt[:,i]*z,n) for i in range(p)],axis=-1); H+=np.diag(pen)[None]; return np.linalg.solve(H,v[...,None]).squeeze(-1)
    def coeffect(B,k):return (B[k]*X[t]).sum(1)
    ww=w.copy(); res=y-intercept[g]
    with threadpool_limits(1):
        for it in range(3):
            def upd(cur,code,num,lam,shape):
                nonlocal res
                res+=cur.ravel()[code]; nxt=avg(code,res,num,ww,lam).reshape(shape); res-=nxt.ravel()[code];return nxt
            intercept=upd(intercept,g,groups,.00001,(groups,)); seas=upd(seas,rix,nreg*12,12,(nreg,12));famsea=upd(famsea,fix,nf*12,28,(nf,12)); event=upd(event,eix,nreg*9,20,(nreg,9));pairsea=upd(pairsea,six,groups*12,6,(groups,12));
            for k,n,B,pen in [(fam[g],nf,bFam,100),(app[g],len(al),bApp,150),(sku[g],ns,slope,70)]:
                res+=coeffect(B,k); penvec=np.full(p,float(pen));penvec[-1]=pen*.65; B[:]=ridge(k,n,res,ww,penvec);res-=coeffect(B,k)
            ww=w*np.minimum(1,.36/np.maximum(np.abs(res),1.e-6));
    B=bFam[fam]+bApp[app]+slope[sku]; base=intercept[:,None]+seas[reg[:,None],mo]+famsea[fam[:,None],mo]+pairsea[:,mo]+event[reg[:,None],calendar]+B@X.T
    # Recent location correction and conservative local slope after pooled seasonality/driver effects.
    rem=np.full_like(d,np.nan); rem[g,t]=np.clip(y-base[g,t],-.75,.75); rems=np.nan_to_num(rem); valid=np.isfinite(rem); recw=np.exp(-np.maximum(0,ot-tt)/12); rec=(rems*recw).sum(1)/((valid*recw).sum(1)+2); oldw=np.where((tt<=ot-13)&(tt>ot-37),1.,0.); prev=(rems*oldw).sum(1)/((valid*oldw).sum(1)+3); trend=np.clip((rec-prev)/28,-.006,.006); logpred=base[gf,tf]+.92*rec[gf]+np.minimum(tf-ot,14)*trend[gf];
    sigma=np.sqrt(avg(g,np.minimum(res**2,.8),groups,ww,0.001)).clip(.15,.55)
    # Infer current order schedule on actual monthly offsets, not the row index (missing != zero).
    o=d[:,:ot+1]; obs=np.isfinite(o); pos=o>0; hs=np.arange(ot+1); weights=.28+.72*np.exp(-(ot-hs)/13); n=(obs*weights).sum(1); hits=(pos*weights).sum(1); overall=(hits+1.8)/(n+2); prob=np.tile(overall[:,None],(1,T)); best=np.zeros(groups); latest=np.maximum(0,ot-22); scan=hs>=latest
    for k in [2,3,4,6,12]:
        for ph in range(k):
            jj=(hs%k==ph)&scan; off=(hs%k!=ph)&scan; yes=(pos[:,jj]).sum(1); on=obs[:,jj].sum(1); no=pos[:,off].sum(1); skips=obs[:,off].sum(1); pin=(yes+.6)/(on+1.);pout=(no+.22)/(skips+.7); contrast=pin-pout; score=contrast*(on/(on+1.)); flag=(yes>=2)&(on>=2)&(skips>=4)&(yes>=.70*(yes+no))&(score>np.maximum(.48,best));
            prob[flag]=np.where(tt[None,:]%k==ph,pin[flag,None],pout[flag,None]);best[flag]=score[flag]
    # Learn series-specific annual shutdowns and recurring buying months, with a pooled order-frequency prior.
    for mth in range(12):
        jj=mo[:ot+1]==mth; freq=((pos[:,jj]*weights[jj]).sum(1)+2.3*overall)/((obs[:,jj]*weights[jj]).sum(1)+2.3); wwmonth=np.where(best>.48,.18,1.)
        ix=np.flatnonzero(mo==mth);prob[:,ix]+=wwmonth[:,None]*(freq-overall)[:,None]
        annual=(obs[:,jj].sum(1)>=3)&(pos[:,jj].sum(1)==0);prob[np.ix_(annual,ix)]=.04
    inactive=(obs[:,-9:].sum(1)>=7)&(pos[:,-9:].sum(1)==0)&(pos.sum(1)>4); prob[inactive]=.01
    pp=np.clip(prob[gf,tf],.001,.999); shift=sigma[gf]*ndtri(np.clip(1-.5/pp,.02,.5)); pred=np.where(pp<=.5,0,np.exp(np.clip(logpred+shift,0,12)))
    # A unique future shutdown has no matching observations: defer to the shared scenario estimate. Likewise for new launches.
    prev=master.set_index('SKU_ID'); lf=future.SKU_ID.map(prev.Launch_Date); age=pd.PeriodIndex(future.Date,freq='M').asi8-pd.PeriodIndex(lf,freq='M').asi8; cold=(cnt[gf]<8)|(age<=6); pred=np.where(cold,cold_fallback,pred)
    for e in events.itertuples():
        if e.Scope_Type=='Customer' and 'planned retooling' in e.Description.lower():
            cust,regv=e.Scope_Value.split(' | '); ev=(future.Customer_Name==cust)&(future.Region==regv)&future.Date.between(e.Start_Date[:7],e.End_Date[:7]);pred=np.where(ev,cold_fallback,pred)
    return np.maximum(pred,0)
