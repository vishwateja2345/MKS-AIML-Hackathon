"""Shrink a bank of delayed economic-driver hypotheses separately for each part.
Estimates relative size on the original-unit scale; uses source-dated macro scenarios only.
"""
import numpy as np, pandas as pd
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from model import _prepare,_patterns,_customer_impacts,_event_offsets,_months,_season,_codes,_DRIVERS,_loc,_analog
from transport import normalizer

def _data(macro,ax,H):
    ss=np.arange(ax[0]-9,ax[-1]+1);t=_months(macro.Date);vals=[]
    for c,mid,sca in zip(_DRIVERS,[50,0,55,100,100,78,95,70],[6,13,21,40,14,7,35,28]):
        v=pd.to_numeric(macro[c],errors='coerce').to_numpy(float);a=np.full(len(ss),mid,dtype=float);ok=np.isfinite(t)&np.isfinite(v);tr=ok&(t<=ax[H-1]);h=ss<=ax[H-1];
        if tr.any():a[h]=np.interp(ss[h],t[tr],v[tr]);a[~h]=np.interp(ss[~h],t[ok],v[ok]);
        vals.append(np.clip((a-mid)/sca,-5,5))
    v=np.array(vals).T;return np.stack([v[9-j:len(v)-j] for j in range(8)],1)

def _ridge(x,wt,a,reg):
    # Within-fitted-history centering removes the product intercept before shrinkage.
    if x.ndim==2:x=np.broadcast_to(x,(len(wt),*x.shape));
    mh=x[:,:wt.shape[1]];center=(wt[:,None,:]@mh)[:,0,:]/np.maximum(wt.sum(1,keepdims=True),1e-8);xc=mh-center[:,None,:]; xt=xc.swapaxes(1,2)*wt[:,None,:];A=xt@xc;rhs=(xt@a[:,:,None]); pen=np.asarray(reg);base=reg if pen.ndim==3 else np.diag(reg)[None,:,:];B=np.linalg.solve(A+base,rhs)[:,:,0];pred=np.einsum('sk,stk->st',B,x-center[:,None,:]);return pred,B

def _fit(kd,L,axis,H,macro,sw):
    K,T=len(kd),len(axis);t=np.arange(H);sku=_codes(kd.SKU_ID);app=_codes(kd.Powertrain_Application);fam=_codes(kd.Product_Family);region=_codes(kd.Region);q=len(_DRIVERS);xs=_data(macro,axis,H); sm=xs[:,1:4].mean(1); ev=sm[:,7];tn=(axis-axis[H-1])/36.;tn=np.where(tn<=0,tn,24*(1-np.exp(-np.maximum(tn,0)*36/24))/36);sch=np.where(t[None,:]<np.where(sw,t,-500).max(1)[:,None],.35,1.);ok=np.isfinite(L); lvl,_=_loc(L,sch,clip=.38);level=np.nan_to_num(lvl,nan=0.);Z=np.where(ok,np.exp(np.clip(L-level[:,None],-1.8,1.6))-1,0);OW=ok*sch*(.72+.28*np.exp((t-H)/42)); rate=np.zeros((K,T));
    # Core economy: use non-redundant lag bases, allow differential technological exposure,
    # limit trend extrapolation, shrink low-support leaf coefficients to the shared response.
    cols=[0,1,2,4,5];X=np.c_[sm[:,cols], (xs[:,0,cols]-sm[:,cols])*.56, (xs[:,4:6, :].mean(1)[:,cols]-sm[:,cols])*.54, sm[:,[3,6]]*.20,ev,tn]; techX=np.c_[ev,tn, np.maximum(ev-.25,0), sm[:,cols]*.45]; sid=sku.max()+1;
    terms=[]
    for mode,g,Xj,pen in [('world',np.zeros(K,int),X,5.),('tech',app,techX,5.),('family',fam,X,9.),('region',region,X,25.)]:
        nj=g.max()+1;reg=np.ones(Xj.shape[1])*pen
        if mode in ('world','family','region'):reg[-2:]=[65.,72.]
        if mode=='tech':reg[:3]=[2.8,3.6,15.]
        terms.append((g,Xj,reg,np.zeros((nj,T)),(g[:,None]*H+t)[ok]))
    drift=np.zeros((sid,T));bank=np.zeros((sid,T));w=OW.copy();i,j=np.where(ok);skuobs=sku[i]*H+j; Si=sku.max()+1
    for step in range(5):
        # Normalize to a single time point per SKU for the coefficient fit; within-region
        # mean correction prevents high-volume regions from dominating its growth hypothesis.
        rr=rate[:,:H]; center=np.sum(w*(Z-rr),axis=1)/np.maximum(w.sum(1),1e-8); Zc=Z-center[:,None]; resid=Zc-rr
        for g,Xj,reg,old,ix in terms:
            d=len(old);resid+=old[g,:H];tot=np.bincount(ix,w[ok],minlength=d*H).reshape(d,H);tar=np.bincount(ix,(w*resid)[ok],minlength=d*H).reshape(d,H)/np.maximum(tot,1e-8);rel=np.clip(tot/np.maximum(tot.mean(1,keepdims=True),1),.0,2);p,b=_ridge(Xj,rel,tar,reg);p=np.clip(p,-.9,1.5);rate+=p[g]-old[g];old[:]=p;resid-=p[g,:H]
        # Compare 7 possible single indicators x delivery lags 0..6 and a pooled lagged trend;
        # calculate evidence on de-noised regional replicates at the SKU-month level.
        resid+=bank[sku,:H]+drift[sku,:H];tw=np.bincount(skuobs,w[ok],minlength=Si*H).reshape(Si,H);tar=np.bincount(skuobs,(w*resid)[ok],minlength=Si*H).reshape(Si,H)/np.maximum(tw,1e-8); rel=np.minimum(tw,5.)/2.5       # independent regional information, capped
        ss=rel.sum(1); means=(rel*tar).sum(1)/np.maximum(ss,1e-8);tar=tar-means[:,None];Xtr=np.column_stack([tn,ev]);td,_=_ridge(Xtr,rel,tar,[1.8,6.]);target=tar-td[:,:H]; Zx=xs[:,:7,:7].reshape(T,-1);hX=Zx[:H];avg=rel@hX/np.maximum(ss[:,None],1e-8);var=rel@(hX*hX)-ss[:,None]*avg*avg;sy=(rel*target)@hX-(rel*target).sum(1,keepdims=True)*avg;hi=2.2+np.where(np.tile(np.arange(7),7)==3,3.,0)[None,:]+np.where(np.tile(np.arange(7),7)==6,3.,0)[None,:];b=np.clip(sy/(np.maximum(var,0)+hi),-.55,.55);gain=np.maximum(0,2*b*sy-b*b*(np.maximum(var,0)+hi));
        # Soft model averaging avoids cherry-picking a winning lag from a short/noisy record.
        lnp=np.clip((gain-gain.max(1,keepdims=True))/.16,-55,0);wp=np.exp(lnp); wp/=wp.sum(1,keepdims=True);B=wp*b;pred=B@Zx.T-(B*avg).sum(1,keepdims=True);bound=np.minimum(1,ss/27);pred=np.clip(pred,-.60,.75)*bound[:,None];td=np.clip(td,-.48,.62)*bound[:,None];rate+=pred[sku]+td[sku]-bank[sku]-drift[sku];bank=pred;drift=td;w=OW*np.minimum(1,.29/np.maximum(abs(Zc-rate[:,:H]),1e-8))
    return np.log(np.clip(1+rate,.23,3.2))

def predict_bank(h,f,m,x,e,o):
    kd,ax,H,y,cu,cun,ch,chn,sw,fi,ft=_prepare(h,f,m,o);month=ax%12;reg=_codes(kd.Region)
    with threadpool_limits(1):
        masks,gaps,path,on,hg,pr,prior=_patterns(y,month[:H],sw);imp=_customer_impacts(kd,ax,H,y,on,hg,cu,cun,e);evt,entry=_event_offsets(kd,ax,cu,cun,ch,chn,e,imp);age=ax[None,:]-_months(kd.Launch_Date)[:,None];end=_months(kd.EOL_Date)[:,None]-ax[None,:];live=(~np.isfinite(age)|(age>=0))&(~np.isfinite(end)|(end>=0))&(entry>0);ramp=np.where(np.isfinite(age),1-np.exp(-(np.maximum(age,0)+.85)/5),1);taper=np.where(np.isfinite(end),np.clip(.34+.112*end,.34,1),1);known=evt*entry*ramp*taper;exp=np.where(np.isfinite(age[:,:H]),np.minimum(hg,np.maximum(1,age[:,:H]+1)),hg);ok=on&live[:,:H]&(y>0);L=np.full_like(y,np.nan);L[ok]=np.log(y[ok]/np.maximum((known[:,:H]*exp)[ok],.005));sea=_season(L,reg,month,masks,gaps,path,pr);D=_fit(kd,L-sea[:,:H],ax,H,x,sw);sea=_season(L-D[:,:H],reg,month,masks,gaps,path,pr);R=L-D[:,:H]-sea[:,:H];tc=H-1-np.arange(H);wt=np.exp(-tc/30)*np.where(np.arange(H)<np.where(sw,np.arange(H),-500).max(1)[:,None],.20,1.);mu,n=_loc(R,wt,clip=.36);long,_=_loc(R,clip=.37);counts=np.isfinite(R).sum(1);ref=normalizer(kd,long,counts,_analog(kd,long,counts)); base=(np.nan_to_num(mu)*n+ref*1.15)/(n+1.15);rec,nr=_loc(R,((tc<10)*np.ones((len(kd),1))),clip=.34);older,no=_loc(R,((tc>=10)&(tc<35))*np.ones((len(kd),1)),clip=.34);diff=np.nan_to_num(rec-older);jump=np.clip((abs(diff)-.20)/.30,0,1)*(nr/(nr+2.5))*(no/(no+4.));base+=jump*np.where(np.isfinite(rec),rec-base,0.);
        pp=pr@masks;gf=pr@(masks*gaps)/np.maximum(pp,1e-8);p=pp[fi,month[ft]].copy();gap=gf[fi,month[ft]].copy();old=cu[fi,H-1];new=cu[fi,ft];changed=(old!=new)&(cun[old]!='')&(cun[new]!='');
        if changed.any():
            j=month[ft[changed]];b=prior@masks;gb=prior@(masks*gaps);wt=np.where(pr[fi[changed],1]>.7,.95,.5);total=(1-wt)*p[changed]+wt*b[j];gap[changed]=((1-wt)*p[changed]*gap[changed]+wt*gb[j])/np.maximum(total,1e-8);p[changed]=total
        gap=np.minimum(gap,np.where(np.isfinite(age[fi,ft]),np.maximum(1,age[fi,ft]+1),100));sh=np.where(p>.5,np.exp(.30*ndtri(np.clip(1-.5/np.maximum(.500001,p),.0001,.5))),0);factor=known[fi,ft]*sh*gap*live[fi,ft];return pd.DataFrame({'DriverBank':np.exp(np.clip(base[fi]+D[fi,ft]+sea[fi,ft],-2,12))*factor},index=f.index)
