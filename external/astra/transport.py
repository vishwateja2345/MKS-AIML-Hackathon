"""Forecast within-contract changes, then transport historical order sizes into the supplied macro scenario.

A within-leaf response is fit at short, annual and two-year differences. This prevents entries, exits and new
regions from masquerading as economy-wide growth; SKU-level response is estimated across its regions.
"""
import numpy as np, pandas as pd, warnings
from threadpoolctl import threadpool_limits
from scipy.special import ndtri
from model import _prepare,_patterns,_customer_impacts,_event_offsets,_months,_season,_codes,_DRIVERS,_loc,_analog,_med

def normalizer(kd,L,n,base):
    # Separate SKU magnitude from market magnitude; reliability counts for category effects,
    # not just number of distinct part families. Sparse regions can borrow the part's other markets.
    sku=_codes(kd.SKU_ID);reg=_codes(kd.Region);fam=_codes(kd.Product_Family);n0=np.minimum(n,15);obs=np.isfinite(L);v=np.nan_to_num(L); w=n0*obs
    idxs=[reg,fam,sku]; pen=[10,8,2.8];center=np.median(v[obs]) if obs.any() else 2.;p=np.full(len(v),center); coefs=[np.zeros(int(g.max()+1)) for g in idxs];
    for it in range(7):
        for i,g in enumerate(idxs):
            cur=coefs[i]; p-=cur[g]; res=v-p;wt=w*np.minimum(1,.55/np.maximum(abs(res-cur[g]),.001));cur[:]=np.bincount(g,weights=wt*res,minlength=len(cur))/(np.bincount(g,weights=wt,minlength=len(cur))+pen[i]);p+=cur[g]
    ix=pd.MultiIndex.from_frame(kd[['SKU_ID','Region']]);old=ix.get_indexer(pd.MultiIndex.from_arrays([kd.Replaces_SKU,kd.Region]));ok=(old>=0)&(n[old.clip(0)]>=4);p[ok]=.64*v[old[ok]]+.36*p[ok];return .22*base+.78*p

def macrodesign(macro,axis,H):
    ss=np.arange(axis[0]-8,axis[-1]+1);time=_months(macro.Date);vals=[]
    for c,mid,sca in zip(_DRIVERS,[50,0,55,100,100,78,95,70],[6,12,20,35,13,8,35,28]):
        v=pd.to_numeric(macro[c],errors='coerce').to_numpy(float);ok=np.isfinite(time)&np.isfinite(v);tr=ok&(time<=axis[H-1]);b=ss<=axis[H-1];a=np.full(len(ss),mid,dtype=float)
        if tr.any():a[b]=np.interp(ss[b],time[tr],v[tr]);a[~b]=np.interp(ss[~b],time[ok],v[ok]);
        vals.append(np.clip((a-mid)/sca,-4,4))
    orig=np.column_stack(vals);lags=np.stack([orig[8-j:len(orig)-j] for j in range(8)],axis=1); t=(axis-axis[H-1])/36; t=np.where(t<=0,t,18*(1-np.exp(-np.maximum(t*36,0)/18))/36)
    high=[0,1,2,4,5];sh=lags[:,[1,2,3]].mean(1); n0=lags[:,[0,1]].mean(1);n1=lags[:,[4,5,6]].mean(1);a=np.column_stack([sh[:,high],.20*sh[:,[3,6]],sh[:,7],t,(n0[:,high]-sh[:,high])*.9,(n1[:,high]-sh[:,high])*.7]);return a

def _changes(R,kd,X,H,sw):
    # A dataset with thousands of parts still has only H different dates under which shared drivers move.
    I=[];J=[];Q=[];W=[];V=[]; index=np.arange(H); cs=sw.cumsum(axis=1)
    for lag,wt in [(3,.36),(6,.52),(12,1.),(24,.68),(36,.42)]:
        if H<=lag:continue
        d=R[:,lag:]-R[:,:-lag];u,v=np.where(np.isfinite(d)&(cs[:,lag:]==cs[:,:-lag]));I.extend([u]);J.extend([v+lag]);Q.extend([v]);W.extend([np.full(len(u),wt)]);V.extend([d[u,v]])
    I,J,Q,W,V=[np.concatenate(arr) for arr in [I,J,Q,W,V]]; dif,lab=np.unique(J*H+Q,return_inverse=True);Xq=X[dif//H]-X[dif%H];D=len(dif); p=X.shape[1]; fw=W*np.exp((J-(H-1))/150);y=np.clip(V,-1.3,1.3)
    sku=_codes(kd.SKU_ID); app=_codes(kd.Powertrain_Application);fam=_codes(kd.Product_Family);reg=_codes(kd.Region); terms=[]
    for kind,g,pen,evp,tp in [('common',np.zeros(len(kd),int),2.2,9.,12.),('application',app,5.,.7,1.),('family',fam,5.,24.,4.),('regional',reg,25.,75.,15.),('SKU',sku,7.,4.,1.3)]:
        ng=g.max()+1;diag=np.full(p,pen); diag[7:9]=[evp,tp]; terms.append([g,np.zeros((ng,p)),diag,g[I]*D+lab])
    pred=np.zeros(len(y));w=fw.copy();
    for it in range(5):
        for k,(grp,b,diag,codes) in enumerate(terms):
            ng=len(b); pred-=(b@Xq.T).ravel()[codes];weight=np.bincount(codes,w,minlength=ng*D).reshape(ng,D);rhs=np.bincount(codes,w*(y-pred),minlength=ng*D).reshape(ng,D)@Xq;matrix=np.einsum('dp,gdr->gpr',Xq,weight[:,:,None]*Xq[None,:,:],optimize=True)
            # Effective sample shrinkage; no attempt to independently estimate low-support SKU lags.
            panel_size=np.maximum(weight.sum(1)/(2.5*H),1);b[:]=np.linalg.solve(matrix+np.diag(diag)[None]*panel_size[:,None,None],rhs[:,:,None])[:,:,0];pred+=(b@Xq.T).ravel()[codes]
        w=fw*np.minimum(1,.42/np.maximum(abs(y-pred),.001))
    return sum(b[g]@X.T for g,b,_,_ in terms)

def _tail(kd,hres,H,st,sw,ax):
    age=(H-1-np.arange(H)); last=np.where(sw,np.arange(H),-500).max(1); wt=np.where(np.arange(H)[None,:]<last[:,None],.22,1.)*np.exp(-age/26.);n=np.isfinite(hres).sum(1); mu,nw=_loc(hres,wt,.0 if False else None,clip=.36);long,_=_loc(hres,clip=.4); prior=normalizer(kd,long,n,_analog(kd,long,n));lvl=(np.nan_to_num(mu)*nw+prior*1.4)/(nw+1.4)
    # Better-smoothed estimate of a SKU's own growth after macro, event and seasonal adjustment.
    siku=_codes(kd.SKU_ID);S=siku.max()+1;tot=np.zeros(S);den=np.zeros(S);lastsw=sw.cumsum(1)
    for k,w in [(12,1.),(24,1.1),(36,.7)]:
        if H<=k:continue
        d=hres[:,k:]-hres[:,:-k];ok=np.isfinite(d)&(lastsw[:,k:]==lastsw[:,:-k]);a=np.clip(np.nan_to_num(d),-.66,.66)/k;wt0=w*np.exp((np.arange(k,H)-H)/42)*ok;tot+=np.bincount(siku,(wt0*a).sum(1),minlength=S);den+=np.bincount(siku,wt0.sum(1),minlength=S)
    slope=np.clip((tot/(den+40))[siku],-.012,.014); ages=(np.isfinite(hres)*wt*age).sum(1)/np.maximum((np.isfinite(hres)*wt).sum(1),1);hor=np.maximum(0,ax-ax[H-1]); recent,nr=_loc(hres,(age<9)*np.where(np.arange(H)<last[:,None],.2,1.),clip=.35);older,no=_loc(hres,((age>=9)&(age<34)).astype(float),clip=.35);rchange=np.nan_to_num(recent-older);bp=np.clip((abs(rchange)-.22)/.3,0,1)*nr/(2+nr)*no/(4+no);lvl+=bp*np.where(np.isfinite(recent),recent-lvl,0); delta=slope[:,None]*(1-bp[:,None])*(np.minimum(ages[:,None],18)+18*(1-np.exp(-hor/18)));
    return lvl,delta

def predict_transport(h,f,m,x,e,origin):
    kd,axis,H,y,cu,cun,ch,chn,sw,fi,ft=_prepare(h,f,m,origin);month=axis%12;reg=_codes(kd.Region); K,T=len(kd),len(axis)
    with threadpool_limits(1):
        masks,gaps,path,on,hg,pr,prior=_patterns(y,month[:H],sw);imp=_customer_impacts(kd,axis,H,y,on,hg,cu,cun,e);evt,entry=_event_offsets(kd,axis,cu,cun,ch,chn,e,imp);age=axis[None,:]-_months(kd.Launch_Date)[:,None];end=_months(kd.EOL_Date)[:,None]-axis[None,:];live=(~np.isfinite(age)|(age>=0))&(~np.isfinite(end)|(end>=0))&(entry>0); ramp=np.where(np.isfinite(age),1-np.exp(-(np.maximum(age,0)+.85)/5),1);taper=np.where(np.isfinite(end),np.clip(.34+.112*end,.34,1),1);known=evt*entry*ramp*taper;exposure=np.where(np.isfinite(age[:,:H]),np.minimum(hg,np.maximum(1,age[:,:H]+1)),hg);ok=on&live[:,:H]&(y>0);L=np.full_like(y,np.nan); L[ok]=np.log(y[ok]/np.maximum((known[:,:H]*exposure)[ok],.005));sea=_season(L,reg,month,masks,gaps,path,pr);X=macrodesign(x,axis,H);D=_changes(L-sea[:,:H],kd,X,H,sw);sea=_season(L-D[:,:H],reg,month,masks,gaps,path,pr)
        # Remove each SKU's month effect after the region/calendar effect. Regions act as repeated evidence.
        R=L-D[:,:H]-sea[:,:H];mu,_=_loc(R);res=R-mu[:,None];i,t=np.where(np.isfinite(res));sku=_codes(kd.SKU_ID);S=sku.max()+1;g=sku[i]*12+month[t];temp=np.bincount(g,np.clip(res[i,t],-.55,.55),minlength=S*12)/(np.bincount(g,minlength=S*12)+17);ss= temp.reshape(S,12)[sku[:,None],month];sea+=ss;R=L-D[:,:H]-sea[:,:H];lvl,dr=_tail(kd,R,H,None,sw,axis);pp=pr@masks;gf=pr@(masks*gaps)/np.maximum(pp,1e-8);p=pp[fi,month[ft]].copy();gap=gf[fi,month[ft]].copy();old=cu[fi,H-1];new=cu[fi,ft];changed=(old!=new)&(cun[old]!='')&(cun[new]!='');
        if changed.any():
            j=month[ft[changed]];b=prior@masks;bg=prior@(masks*gaps);wt=np.where(pr[fi[changed],1]>.7,.95,.50);prob=(1-wt)*p[changed]+wt*b[j];gap[changed]=((1-wt)*p[changed]*gap[changed]+wt*bg[j])/np.maximum(prob,1e-8);p[changed]=prob
        gap=np.minimum(gap,np.where(np.isfinite(age[fi,ft]),np.maximum(1,age[fi,ft]+1),100)); shift=np.where(p>.5,np.exp(.31*ndtri(np.clip(1-.5/np.maximum(.500001,p),.0001,.5))),0);factor=known[fi,ft]*gap*shift*live[fi,ft];base=sea[fi,ft]+D[fi,ft]+lvl[fi];return pd.DataFrame({'WithinContract':np.exp(np.clip(base,-3,12))*factor,'WithinContractTrend':np.exp(np.clip(base+dr[fi,ft],-3,12))*factor},index=f.index)
