"""Independent Celeris nonlinear and partial-pooling challengers. No disk I/O in predict()."""
from __future__ import annotations

import calendar
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

KEY = ['Date', 'SKU_ID', 'Region']
PAIR = ['SKU_ID', 'Region']
DRIVERS = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days',
           'Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct',
           'Fuel_Price_Index','EV_Adoption_Index']
METHODS = ['Lab_Mixed', 'Lab_DirectHGB', 'Lab_Blend']


def _m(x):
    if pd.isna(x) or not str(x).strip():
        return np.nan
    return pd.Period(str(x).strip(), freq='M').ordinal


def _mt(s):
    codes, labels = pd.factorize(s)
    a = np.array([_m(v) for v in labels] + [np.nan])
    return a[codes]


def _cat(*a):
    if len(a) == 1:
        return pd.factorize(a[0], sort=True)[0].astype('int32')
    return pd.factorize(pd.MultiIndex.from_arrays(a), sort=True)[0].astype('int32')


def _med(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _take(s, idx, field, default=''):
    if field not in s.columns:
        return np.full(len(idx), default)
    return s[field].reindex(idx).fillna(default).to_numpy()


def _make(hist, keys, master, events, macro, cutoff):
    o = int(_m(cutoff)); ht = _mt(hist['Date']); keep = (ht <= o) & np.isfinite(ht)
    h = hist.loc[keep]; ht = ht[keep].astype('int32'); ft = _mt(keys['Date'])
    if not np.isfinite(ft).all() or (ft<=o).any():
        raise ValueError('All requested Date keys must be valid months after cutoff.')
    if keys.duplicated(KEY).any() or h.duplicated(KEY).any():
        raise ValueError('Duplicate monthly SKU/region keys.')
    ft = ft.astype('int32'); start = ht.min() if len(ht) else o
    kd = pd.concat([h[PAIR],keys[PAIR]],ignore_index=True).drop_duplicates().sort_values(PAIR).reset_index(drop=True)
    ix = pd.MultiIndex.from_frame(kd); hi = ix.get_indexer(pd.MultiIndex.from_frame(h[PAIR])); fi = ix.get_indexer(pd.MultiIndex.from_frame(keys[PAIR]))
    ts = np.arange(start, ft.max()+1, dtype='int32'); H = o-start+1; K = len(kd); T = len(ts); ht=ht-start; ft=ft-start
    mm = master.set_index('SKU_ID',verify_integrity=True) if master is not None and 'SKU_ID' in master else pd.DataFrame()
    for c in ['Product_Family','SKU_Description','Size_Class','Powertrain_Application','Launch_Date','EOL_Date','Replaces_SKU']:
        kd[c] = _take(mm, kd.SKU_ID, c)
        if c in ['Product_Family','SKU_Description'] and (kd[c]=='').any():
            frames=[v[PAIR+[c]] for v in (h,keys) if c in v]
            if frames:
                attr=pd.concat(frames).dropna(subset=[c]).drop_duplicates(PAIR,keep='last').set_index(PAIR)[c].reindex(ix).fillna('').to_numpy()
                kd[c] = np.where(kd[c].eq(''),attr,kd[c])
    comp = kd.SKU_Description.str.replace(r'^.*?\bmm\s+', '', regex=True).str.replace(r'\s+Gen[- ]?\d+\s*$', '',case=False,regex=True).str.strip()
    label = {}; label_names = {}
    for c in ('Customer_Name','Sales_Channel'):
        f1 = h[c].fillna('').astype(str).to_numpy() if c in h else np.full(len(h),'')
        f2 = keys[c].fillna('').astype(str).to_numpy() if c in keys else np.full(len(keys),''); names = np.unique(np.r_[f1,f2,np.array([''])]); a = np.zeros((K,T),np.int16)
        a[hi,ht]=np.searchsorted(names,f1); a[fi,ft]=np.searchsorted(names,f2)
        last=np.maximum.accumulate(np.where(a>0,np.arange(T),0),axis=1); label[c]=np.take_along_axis(a,last,axis=1); label_names[c]=names
    y=np.full((K,H),np.nan,dtype=np.float64); u=pd.to_numeric(h['Demand'],errors='coerce').to_numpy(dtype=float); y[hi,ht]=np.where(np.isfinite(u)&(u>=0),u,np.nan)
    quality=np.ones((K,H),np.float32)
    if 'Score_Eligible' in h:
        quality[hi,ht]=np.where(pd.to_numeric(h.Score_Eligible,errors='coerce').fillna(0).to_numpy()==1,1.,.45)
    launch = _mt(kd.Launch_Date)-start; eol = _mt(kd.EOL_Date)-start
    P=SimpleNamespace(kd=kd,y=y,quality=quality,ts=ts,H=H,K=K,T=T,mo=ts%12,fi=fi,ft=ft,sku=_cat(kd.SKU_ID),reg=_cat(kd.Region),fam=_cat(kd.Product_Family),size=_cat(kd.Size_Class),app=_cat(kd.Powertrain_Application),component=_cat(kd.Product_Family,comp),launch=launch,eol=eol,customer=label['Customer_Name'],channel=label['Sales_Channel'],cn=label_names['Customer_Name'],chn=label_names['Sales_Channel'],repl=ix.get_indexer(pd.MultiIndex.from_arrays([kd.Replaces_SKU,kd.Region])))
    P.age=np.arange(T)[None,:]-launch[:,None]; left=eol[:,None]-np.arange(T)[None,:]
    P.live=(~np.isfinite(P.age)|(P.age>=0))&(~np.isfinite(left)|(left>=0)); P.left=left
    P.events=events if events is not None else pd.DataFrame(); _exposure(P); _macro(P,macro); return P


def _exposure(P):
    K,T=P.K,P.T; age=P.age; left=P.left
    # Independent saturation prior (first ~six months); tree can learn deviations.
    launch=np.where(np.isfinite(age),np.clip(.185+.161*age,.12,1.),1.)
    taper=np.where(np.isfinite(left),np.clip(.30+.12*left,.3,1.),1.)
    entry=np.ones((K,T)); effect=np.zeros((K,T)); label=np.zeros((K,T),np.float32)
    for e in P.events.to_dict('records'):
        st=str(e.get('Scope_Type','')).strip().lower(); val=str(e.get('Scope_Value','')).strip(); typ=str(e.get('Event_Type','')).strip().lower(); text=str(e.get('Description','')).lower(); start=e.get('Start_Date',e.get('Start_Month')); end=e.get('End_Date',e.get('End_Month')); s=_m(start); en=_m(end)
        if not np.isfinite(s): continue
        parts=[v.strip() for v in val.split('|')]
        if st=='region': mask=(P.kd.Region.to_numpy()==parts[0])[:,None]
        elif st=='customer':
            match=np.flatnonzero(P.cn==parts[0]); mask=P.customer==match[0] if len(match) else np.zeros((K,1),bool)
            if len(parts)>1: mask=mask & (P.kd.Region.to_numpy()==parts[1])[:,None]
        elif st=='product_family': mask=(P.kd.Product_Family.to_numpy()==parts[0])[:,None]
        elif st=='global': mask=np.ones((K,1),bool)
        else: continue
        if typ=='market entry' and st=='region':
            t=P.ts-s; ramp=1-np.exp(-(np.maximum(t,0)+.95)/5.5); entry=np.where(mask,ramp[None,:],entry); P.live &= (~mask)|(t>=0); continue
        if typ=='announcement' and 'price increase' in text:
            stocking=np.isin(P.channel,np.flatnonzero(np.isin(P.chn,['Tier-1 Distributor','Aftermarket'])))
            for delay,mult in [(1,1.55),(2,.65),(3,.84)]: effect+=stocking*(P.ts==s+delay)*np.log(mult)
            continue
        unit=1.; tag=0; daynorm=0
        if typ=='holiday':
            if 'lunar' in text: unit,daynorm,tag=.65,10,1
            elif 'ramadan' in text: unit,daynorm,tag=.76,30,2
            elif 'summer plant shutdown' in text: unit,tag=.44,3
            elif 'summer retool' in text: unit,tag=.64,4
        elif typ=='disruption' and 'lockdown' in text: unit,tag=.58,5
        elif typ=='customer event':
            if any(a in text for a in ('strike','shutdown','stoppage')): unit,tag=.32,6
            elif 'capacity increase' in text: unit,tag=1.30,7
        if tag==0: continue
        if not np.isfinite(en): en=P.ts[-1] if 'permanent' in text else s
        w=((P.ts>=s)&(P.ts<=en)).astype(float)
        if daynorm and len(str(start))>=10 and len(str(end))>=10:
            ds=pd.Timestamp(start); de=pd.Timestamp(end)
            for i in np.flatnonzero(w):
                ym=pd.Period(ordinal=int(P.ts[i]),freq='M'); a=max(ds,ym.start_time); b=min(de,ym.end_time); w[i]=np.clip(((b-a).days+1)/daynorm,0,1)
        effect += mask * w[None,:]*np.log(unit); label=np.where(mask & (w>0),tag,label)
    P.lifeoffset=np.log(np.maximum(launch*taper*entry,.01)); P.offset=P.lifeoffset+effect; P.event=label.astype(np.int8); P.evlog=effect


def _macro(P, macro):
    full=np.arange(P.ts[0]-6,P.ts[-1]+1); A=np.zeros((len(full),len(DRIVERS))); cuts=P.ts[P.H-1]; raw=macro if macro is not None else pd.DataFrame()
    for j,name in enumerate(DRIVERS):
        if name not in raw or 'Date' not in raw: continue
        z=pd.Series(pd.to_numeric(raw[name],errors='coerce').to_numpy(),index=_mt(raw.Date)).dropna().groupby(level=0).median().sort_index()
        pre=z[z.index<=cuts]; fallback=pre.median() if len(pre) else 0.
        # Forward fill only. With no supplied future scenario, the last observed input persists.
        arr=z.reindex(z.index.union(full)).sort_index().ffill().reindex(full).fillna(pre.iloc[0] if len(pre) else fallback).to_numpy(float)
        A[:,j]=arr
    # Physical standardizations keep the same coefficients/penalties in every vintage.
    centers=np.array([52,0,60,105,100,77,100,65.]); scales=np.array([7,12,14,18,9,5,13,23.]); A=(A-centers)/scales
    P.mac_abs=A[6:]; lag=[A[6-j:len(A)-j or None] for j in range(7)]; mid=.50*lag[2]+.35*lag[3]+.15*lag[1]; P.mac_mid=mid
    P.mac_lag=np.stack(lag,axis=1)


def _cadence(P):
    m=np.arange(12); masks=[np.ones(12,bool),np.zeros(12,bool)]; pri=[.47,.002]
    for period,pattern,mass in [(2,'on',.105),(3,'on',.09),(3,'off',.083),(12,'off',.248),(4,'on',.001),(6,'on',.001)]:
        for j in range(period):
            hit=m%period==j; masks.append(hit if pattern=='on' else ~hit); pri.append(mass/period)
    mask=np.stack(masks); freq=mask.sum(1); gap=np.ones(mask.shape); expo=np.ones(mask.shape)
    for i,v in enumerate(mask):
        if v.any():
            for mm in range(12): gap[i,mm]=next(d for d in range(1,13) if v[(mm-d)%12])
    expo=np.where(freq[:,None]==11,1+.32*(gap-1),gap)
    B=np.asarray(pri); B/=B.sum(); K,H=P.K,P.H; M=len(mask); post=np.broadcast_to(B,(K,M)).copy(); prev_prior=B; cnt=np.zeros(K); level=np.zeros(K); nw=np.zeros(K)
    probs=np.empty((K,H,12),np.float32); exps=np.empty_like(probs); best=np.empty((K,H),np.int16); stability=np.empty((K,H),np.float32); ons=np.empty((K,H),np.float32)
    mfloat=mask.astype(float); exposure=mask*expo
    for t in range(H):
        if t and t%3==0:
            reliable=cnt>=10; peers=post[reliable].sum(axis=0) if reliable.any() else np.zeros(M)
            prev_prior=(peers+40*B)/(peers.sum()+40); prev_prior[1]=np.clip(prev_prior[1],.0009,.023); prev_prior/=prev_prior.sum()
        post[cnt==0]=prev_prior; switched=(P.customer[:,t]!=P.customer[:,t-1])&(P.customer[:,t]!=0)&(P.customer[:,t-1]!=0) if t else np.zeros(K,bool)
        hz=np.where(switched,.13,.0025)[:,None]; post=post*(1-hz)+prev_prior[None,:]*hz
        yt=P.y[:,t]; pp=post@mfloat; ons[:,t]=pp[:,P.mo[t]]; ok=np.isfinite(yt); pos=ok & (yt>0); phase=mask[:,P.mo[t]]
        tiny=np.clip(np.nan_to_num(yt)/np.maximum(.32*np.exp(level/np.maximum(nw,.001)),.1),.16,1.)
        p_em=np.where(phase,.985,np.exp(-4.2*tiny[:,None])); post*=np.where(pos[:,None],p_em,np.where((ok&~pos)[:,None],np.where(phase,.016,.986),1.)); post/=post.sum(1,keepdims=True)
        cnt+=ok; logp=np.log(np.maximum(np.nan_to_num(yt),1.)); level=.95*level+pos*logp; nw=.95*nw+pos
        p=post@mfloat; probs[:,t]=p; exps[:,t]=np.divide(post@exposure,np.maximum(p,1e-9)); best[:,t]=post.argmax(1); stability[:,t]=post.max(1)
    P.mask=mask; P.freq=freq; P.expbank=expo; P.probs=probs; P.exps=exps; P.state=best; P.conf=stability; P.prior=prev_prior; P.ons=ons
    P.hist_exp=expo[best,P.mo[:H]]; P.hist_on=mask[best,P.mo[:H]]; P.rate=np.where((P.y>0)&P.hist_on& P.live[:,:H],np.log(np.maximum(P.y,1))-np.log(P.hist_exp)-P.offset[:,:H],np.nan)


def _bin(key,val,n):
    return np.bincount(key,weights=val,minlength=n)


def _cross(P,loc,n,customer,channel):
    # Crossed empirical Bayes effects, including an SKU residual shared across regions.
    ok=np.isfinite(loc); x=np.nan_to_num(loc); w=(n/(n+3.))*ok; center=np.sum(x*w)/max(w.sum(),1e-8) if w.sum()>0 else np.log(35.)
    fit=np.full(P.K,center); codes=[P.fam,P.reg,P.size,customer,channel,P.component,P.sku]; lam=[.8,1.2,2,7,8,4,1.05]; eff=[np.zeros(c.max()+1) for c in codes]
    for _ in range(5):
        for i,(c,l) in enumerate(zip(codes,lam)):
            residual=x-fit+eff[i][c]; num=_bin(c,np.clip(residual,-1.5,1.5)*w,c.max()+1); den=_bin(c,w,c.max()+1); nxt=num/(l+den); fit+=nxt[c]-eff[i][c]; eff[i]=nxt
    j=P.repl; got=(j>=0)&(n[np.maximum(j,0)]>=3)&(n<8); delta=np.clip(x[np.maximum(j,0)]-fit[np.maximum(j,0)],-.85,.85); fit+=np.where(got,.24*delta,0.)
    return fit


def _rolling(P):
    K,H=P.K,P.H; loc=np.full((K,H,3),np.nan,np.float32); ns=np.zeros_like(loc); seed=np.zeros((K,3)); cnt=np.zeros((K,3)); R=np.nan_to_num(P.rate); valid=np.isfinite(P.rate); beta=np.exp(-1/np.array([5.,16.,45.])); prior=np.zeros((K,H),np.float32); sku_change=np.zeros((K,H),np.float32); fam_change=np.zeros_like(sku_change);
    for t in range(H):
        obs=valid[:,t,None]; weight=P.quality[:,t,None]*obs; newval=R[:,t,None]; mu=seed/np.maximum(cnt,.00001); wins=np.where(cnt>2.5,mu+np.clip(newval-mu,-.68,.68),newval); seed=seed*beta+wins*weight;cnt=cnt*beta+weight
        v=np.where(cnt>.00001,seed/np.maximum(cnt,.00001),np.nan);loc[:,t,:]=v; ns[:,t,:]=cnt; prior[:,t]=_cross(P,v[:,1],cnt[:,1],P.customer[:,t],P.channel[:,t]);
        change=np.clip(np.nan_to_num(v[:,0]-v[:,2]),-.7,.7); w=cnt[:,0]/(cnt[:,0]+2)*np.isfinite(v[:,2]);
        for code,out,lp in [(P.sku,sku_change,1.2),(P.fam,fam_change,4.)]:
            num=_bin(code,change*w,code.max()+1);den=_bin(code,w,code.max()+1);out[:,t]=(num/(den+lp))[code]
    P.loc=loc;P.count=ns;P.peer=prior;P.sku_change=sku_change;P.fam_change=fam_change


def _weights(P, a, t, y, resp):
    size=np.exp(np.clip(y,1.2,5.2)); q=P.quality[a,t];return q*np.clip((size/42.)**.35,.45,1.85)*np.exp(-np.maximum(0,P.H-1-t)/125.)*resp


def _mixed(P):
    """Location model: regularized weighted least squares on within-key covariate deviations.

    Time-varying driver slopes are partially pooled globally, by family, by technology and SKU.
    Fit at group-month resolution; coefficients for shared shocks never get one independent
    observation per SKU-region row. Pair location is re-estimated robustly and shrunk.
    """
    H,T,K=P.H,P.T,P.K; hidx=np.arange(H); tix=np.arange(T); known=np.isfinite(P.rate)
    if not known.any(): return np.full((K,T),np.log(30.)),np.full(K,.35)
    yt=np.where(known,P.rate,0.); a,t=np.where(known); y=yt[a,t]; q=np.ones(len(t)); baseline=np.zeros((K,T)); intc=np.nan_to_num(_med(P.rate,1),nan=np.median(y));
    # Non-calendar scale adjustments are in log monthly units; the event and lifecycle priors
    # were removed before fitting. Full effects are estimated with per-key centering.
    lag=P.mac_lag; mid=P.mac_mid; l1=lag[:,1]; l4=(lag[:,4]+lag[:,5])*.5; core=[0,1,2,4,5]; X=mid[:,core]; tt=(P.ts-P.ts[H-1])/36.; ev=mid[:,7];
    per=np.maximum(P.mo,0); onem=np.eye(12)[per]; onem-=onem[:H].mean(0)
    xx=np.column_stack([X,.47*l1[:,core],.32*l4[:,core],.35*mid[:,[3,6]],.16*tt]);
    # Fixed scales, not a polynomial fit to the forecast scenario; avoid unchecked EV extrapolation.
    # The two gradual EV-adoption slopes share a regularization target via their common linear term.
    zapp=np.column_stack([ev,.28*np.maximum(ev,-.5),.27*tt,.20*X]);
    G0=np.zeros(K,np.int32); designs=[(G0,xx,1.3),(P.fam,np.column_stack([X,.32*l1[:,core],.28*l4[:,core],.11*tt]),11.),(P.app,zapp,4.5),(P.reg,.7*X,35.),(P.sku,np.column_stack([X,.29*l1[:,core],.15*tt]),95.),(P.reg,onem,12.),(P.fam,onem,34.)]
    blocks=[]
    for g,z,pen in designs:
        z=z-z[:H].mean(0); ng=g.max()+1; blocks.append([g,z,pen,np.zeros((ng,z.shape[1]))]);
    freq=P.freq[P.state]; pairmonth=np.zeros((K,12)); reg_pair_shift=np.zeros((K,T)); groups=[]
    for gm in [P.reg,P.fam,P.sku]:groups.append(gm.max()+1)
    for iteration in range(5):
        w=_weights(P,a,t,y,q); n=_bin(a,w,K); residual=y-(baseline[a,t]+pairmonth[a,P.mo[t]]); center=np.nan_to_num(_med(P.rate-baseline[:,:H]-pairmonth[:,P.mo[:H]],1),nan=np.nan); prior=_cross(P,center,n,P.customer[:,H-1],P.channel[:,H-1]);
        local=_bin(a,w*residual,K)/np.maximum(n,.00001); anchor=1.05; intc=(local*n+anchor*prior)/(n+anchor)
        # Center each factor over the actual observed history of each specific pair to prevent
        # product launches and late-opening regions turning into false common demand movements.
        resid=y-intc[a]-baseline[a,t]-pairmonth[a,P.mo[t]]
        for block in blocks:
            g,z,pen,b=block; ng=len(b); code=g[a]*H+t; old=b@z.T
            vrr=resid+old[g[a],t]; sw=_bin(code,w,ng*H).reshape(ng,H); sy=_bin(code,w*vrr,ng*H).reshape(ng,H); x=z[:H];
            # Remove the pair mean (Frisch-Waugh) via exact aggregated sufficient statistics.
            wt=_bin(a,w*vrr,K); nz=np.maximum(n,.00001); g_x=np.column_stack([_bin(a,w*x[t,j],K)/nz for j in range(x.shape[1])]);
            mat=np.einsum('gh,hi,hj->gij',sw,x,x,optimize=True); rhs=sy@x
            for i in range(z.shape[1]):
                rhs[:,i]-=_bin(g,g_x[:,i]*wt,ng)
                for j in range(i+1):
                    v=_bin(g,n*g_x[:,i]*g_x[:,j],ng);mat[:,i,j]-=v
                    if i!=j:mat[:,j,i]-=v
            # Regularization is in pair-month equivalents; increase it for common and family
            # blocks, whose many rows share unmeasured month shocks.
            eff=pen*(max(K/420.,1.) if ng<=10 else 1.)
            mat+=np.eye(mat.shape[1])[None]*eff; b[:]=np.linalg.solve(mat,rhs[...,None])[...,0]; delta=b@z.T-old; d=delta[g];baseline+=d;resid-=d[a,t]
            # Every changed slope changes the local intercept on imbalanced histories.
            correction=_bin(a,w*resid,K)/(n+anchor);intc+=correction;resid-=correction[a]
        code=a*12+P.mo[t]; new=_bin(code,w*(resid+pairmonth[a,P.mo[t]]),K*12)/(_bin(code,w,K*12)+11.);new=new.reshape(K,12); pairmonth=new
        err=y-intc[a]-baseline[a,t]-pairmonth[a,P.mo[t]]; q=np.minimum(1.,.29/np.maximum(np.abs(err),.0001))
    # Forecast residual local levels using recent observations, including post-switch evidence.
    D=baseline+pairmonth[:,P.mo]; R=P.rate-D[:,:H]-intc[:,None]; ph=np.arange(H); ww=(np.exp(-(H-1-ph)/16.)[None,:]*P.quality*known); switch=(P.customer[:,1:H]!=P.customer[:,:H-1])&(P.customer[:,1:H]!=0)&(P.customer[:,:H-1]!=0);last=np.max(np.where(switch,np.arange(1,H),-999),axis=1) if H>1 else np.full(K,-999); ww*=np.where(ph[None,:]<last[:,None],.35,1.); val=np.nan_to_num(np.clip(R,-.56,.56)); n0=ww.sum(1); adjustment=(ww*val).sum(1)/(n0+2.4)
    final=D+intc[:,None]+.91*adjustment[:,None]; noise=np.sqrt(_bin(a,_weights(P,a,t,y,1.)*np.clip(err,-.75,.75)**2,K)/np.maximum(_bin(a,_weights(P,a,t,y,1.),K),1)); return np.clip(final,-1.,9.),np.clip(noise,.16,.57)


def _direct_x(P,k,o,t,means):
    h=t-o; mm=P.mo[t]; n=P.count[k,o]; mu=P.loc[k,o]; peer=P.peer[k,o]; rr=P.sku_change[k,o]; fc=P.fam_change[k,o]; n1=n[:,1]; l0=np.where(n1>0,mu[:,1],peer); base=(np.nan_to_num(l0)*n1+peer*1.8)/(n1+1.8)
    p=P.probs[k,o,mm]; ex=P.exps[k,o,mm]; state=P.state[k,o]; freq=P.freq[state]; customer=P.customer[k,t]; channel=P.channel[k,t]; change=(P.customer[k,o]!=customer)&(P.customer[k,o]!=0)&(customer!=0)
    app=P.app[k]; reg=P.reg[k]; fam=P.fam[k]; mo=np.array([np.sin(2*np.pi*mm/12),np.cos(2*np.pi*mm/12)]).T; mac=P.mac_mid[t]; origin=P.mac_mid[o]; mean=means[o];
    b=np.column_stack([h,np.log(n1+1.),base,np.clip(l0-peer,-1.5,1.5),mu[:,0]-l0,mu[:,2]-l0,rr,fc,reg,fam,app,P.size[k],customer,channel,reg*12+mm,mm,mo,change,p,ex,freq/12.,P.conf[k,o],np.minimum(36,np.nan_to_num(P.age[k,t],nan=36.)),np.minimum(18,np.nan_to_num(P.left[k,t],nan=18.)),P.event[k,t],P.evlog[k,t],P.lifeoffset[k,t],mac[:,[0,1,2,4,5,7]]-mean[:,[0,1,2,4,5,7]],mac[:,[0,1,2,4,5,7]]-origin[:,[0,1,2,4,5,7]],mac[:,[0,1,2,4,5]],P.mac_lag[t,1][:,[0,1,4]]-mac[:,[0,1,4]]]);
    return b.astype(np.float32),base,p,ex


def _direct(P):
    H=P.H; D=P.mac_mid.shape[1]; means=np.empty((H,D)); mt=np.zeros(D); ct=0
    for i in range(H): mt=.941*mt+P.mac_mid[i];ct=.941*ct+1;means[i]=mt/ct
    # One or two deterministic pseudo-origins per eligible target. The direct features for an
    # observation at t are built only from its assigned origin, not from t's observed peers.
    a,t=np.where(np.isfinite(P.rate)&(P.y>0)); common=t>=4; a=a[common]; t=t[common]; kg=[]; og=[]; tg=[]; wv=[]
    for rep in range(2):
        # Shuffled but deterministic horizons reduce duplicate labels in a short training history.
        hz=1+((a*97+t*131+(a//11)*19+(t//7)*37+rep*9)%19); o=t-hz; ok=o>=1
        kg.append(a[ok]); tg.append(t[ok]);og.append(o[ok]);wv.append(np.full(ok.sum(),.5))
    k=np.concatenate(kg); o=np.concatenate(og); tr=np.concatenate(tg); wr=np.concatenate(wv)
    fi,ft=P.fi,P.ft; fo=np.full(len(fi),H-1); test,basef,pf,exf=_direct_x(P,fi,fo,ft,means)
    if not len(k): return basef
    X,base,pr,ex=_direct_x(P,k,o,tr,means); valid=(pr>.22)&(P.conf[k,o]>.24)&(P.count[k,o,1]>.001)
    tar=np.log(P.y[k,tr])-P.offset[k,tr]-np.log(np.maximum(ex,.12))-base; valid &= np.isfinite(tar)&(np.abs(tar)<2.0)
    if valid.sum()<160: return basef
    w=wr*P.quality[k,tr]*np.clip(np.exp((base-3.6)*.47),.44,2.9)*np.clip(pr,.15,1.)*np.exp(-(H-1-tr)/100.)
    # Shallow common histogram learner, trained on log residuals at prospective calendar leads;
    # no random row validation split with shared future months. Deterministic IRLS-like clipping.
    reg=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.066,max_iter=115,max_leaf_nodes=13,max_depth=5,min_samples_leaf=max(65,len(k)//1000),l2_regularization=22.,early_stopping=False,max_bins=100,random_state=187)
    reg.fit(X[valid],np.clip(tar[valid],-.85,.85),sample_weight=w[valid]); r=reg.predict(test); return basef+np.clip(r,-.95,.95)


def predict(hist,keys,master,events,macro,cutoff):
    """Return input-order Date, SKU_ID, Region plus deterministic candidates (continuous units).

    `hist` is cleaned history, keys is a future roster (with optional dated dimensions); events
    precedes macro in this lab API. Only fields needed for forecasting are read. No disk access.
    """
    result=keys[KEY].copy()
    if keys.empty:
        for c in METHODS: result[c]=pd.Series(index=keys.index,dtype=float)
        return result
    with threadpool_limits(limits=1):
        P=_make(hist,keys,master,events,macro,cutoff); _cadence(P); _rolling(P); mixed,sigma=_mixed(P); direct=_direct(P);f,t=P.fi,P.ft; mm=P.mo[t]; ordp=P.probs[f,P.H-1,mm].astype(float);ex=P.exps[f,P.H-1,mm].astype(float)
        new=(P.customer[f,P.H-1]!=P.customer[f,t])&(P.customer[f,P.H-1]!=0)&(P.customer[f,t]!=0)
        if new.any():
            priorp=P.prior@P.mask; priore=P.prior@(P.mask*P.expbank); w=np.where(P.state[f,P.H-1]==1,.92,.42)*new; den=ordp*(1-w)+w*priorp[mm];ex=(ordp*ex*(1-w)+w*priore[mm])/np.maximum(den,1e-8);ordp=den
        # The decision metric is pooled absolute error. For a point mass at zero plus a
        # conditional continuous size distribution, use the mixture median rather than E[Y].
        q=np.clip(1-.5/np.maximum(ordp,.500001),.002,.5); shift=np.where((ordp>.50)&P.live[f,t],np.exp(sigma[f]*ndtri(q)),0.); scale=np.exp(P.offset[f,t])*ex*shift; ma=np.exp(mixed[f,t])*scale; gb=np.exp(np.clip(direct,-2,11))*scale
        if not np.isfinite(P.y).any(): ma[:]=0;gb[:]=0
        result[METHODS[0]]=ma; result[METHODS[1]]=gb; result[METHODS[2]]=.65*ma+.35*gb
    return result
