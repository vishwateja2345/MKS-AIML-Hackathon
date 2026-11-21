"""Macro-assisted low-rank corrections to the shared economic response, trained at the forecast origin."""
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from model import _prepare,_patterns,_customer_impacts,_event_offsets,_months,_season,_drivers,_macro_panel,_project,_codes,_loc,_analog
from adaptive import mixmedian,trend_season
from transport import normalizer,macrodesign

def extrap(F,X,H):
    # Multiple chronological sub-windows screen factor forecasters for extrapolation failure.
    # These fits regularize a latent pathway; no outcomes past the actual forecast origin enter.
    T=len(X);t=np.arange(T);yr=t/36;mo=t%12; J=F.shape[1];mean=F.mean(0);sd=np.maximum(F.std(0),.025); Z=(F-mean)/sd; xx=[np.zeros((T,0)), X[:,[0,1,2,3,4,7,8]],X[:,[7,8]],X[:,[0,1,2,3,4]],X]; preds=[]; errors=[]
    for k,M in enumerate(xx):
        def calc(end,last):
            v=Z[:end]; target=v.mean(0);Mhist=M[:end];mx=Mhist.mean(0);mt=Mhist-mx;pen=6 if k==1 else (1.8 if k==2 else 9);coef=np.linalg.solve(mt.T@mt+np.eye(M.shape[1])*pen,mt.T@(v-target));p=(M[:last]-mx)@coef+target;rr=v-p[:end];rw=np.exp((np.arange(end)-end+1)/5.5);lastres=np.average(rr,axis=0,weights=rw); p+=np.exp(-np.maximum(t[:last]-(end-1),0)[:,None]/10)*lastres;return np.clip(p,-3.0,3.0)
        es=[]
        for cut in sorted(set([max(15,round(H*.49)),max(18,round(H*.68)),H-8])):
            last=min(cut+14,H)
            if last<=cut:continue
            pp=calc(cut,last)[cut:last];es.append(np.mean((pp-Z[cut:last])**2,axis=0))
        err=np.mean(es,axis=0); errors.append(err);preds.append(calc(H,T)[H:]);
    errors=np.array(errors);weights=np.exp(-np.clip((errors-errors.min(0))/np.maximum(.25,np.median(errors,axis=0)*.5),0,20));weights[0]*=1.35;weights/=weights.sum(0);v=np.einsum('kj,khj->hj',weights,np.array(preds));return v*sd+mean

def factorpath(R,kd,X,H):
    sku=_codes(kd.SKU_ID);S=sku.max()+1;i,t=np.where(np.isfinite(R));mu,count=_loc(R,clip=.34);err=R-mu[:,None];r=np.clip(err[i,t],-.65,.65);wt=np.minimum(1,.27/np.maximum(abs(r),.001));g=sku[i]*H+t; w=np.bincount(g,wt,minlength=S*H).reshape(S,H);z=np.bincount(g,r*wt,minlength=S*H).reshape(S,H)/np.maximum(w,1e-8);rel=w/(w+1.5);smean=np.sum(w*z,1)/np.maximum(w.sum(1),1);z-=smean[:,None];old=np.zeros_like(z);rank=min(7,H//9);exposure=np.sqrt(np.clip(w.sum(1)/(H*2.7),.025,1.))[:,None];
    for _ in range(5):
        M=rel*z+(1-rel)*old;M*=exposure; ev,U=np.linalg.eigh(M.T@M);U=U[:,-rank:];F=np.sqrt(H)*U;B=M@F/H;old=np.clip(B@F.T/np.maximum(exposure,.01),-.60,.65)
    Fnew=extrap(F,X,H); result=B@np.vstack((F,Fnew)).T/np.maximum(exposure,.01);return np.clip(result,-.55,.60)[sku]

def predict_factor(h,f,m,x,e,o):
    kd,ax,H,y,cu,cun,ch,chn,sw,fi,ft=_prepare(h,f,m,o);mo=ax%12;reg=_codes(kd.Region)
    with threadpool_limits(1):
        masks,gaps,path,on,hg,pr,prior=_patterns(y,mo[:H],sw);imp=_customer_impacts(kd,ax,H,y,on,hg,cu,cun,e);evt,entry=_event_offsets(kd,ax,cu,cun,ch,chn,e,imp);age=ax[None,:]-_months(kd.Launch_Date)[:,None];end=_months(kd.EOL_Date)[:,None]-ax[None,:];live=(~np.isfinite(age)|(age>=0))&(~np.isfinite(end)|(end>=0))&(entry>0);ramp=np.where(np.isfinite(age),1-np.exp(-(np.maximum(age,0)+.85)/5),1);taper=np.where(np.isfinite(end),np.clip(.34+.112*end,.34,1),1);known=evt*entry*ramp*taper;exp=np.where(np.isfinite(age[:,:H]),np.minimum(hg,np.maximum(1,age[:,:H]+1)),hg);ok=on&live[:,:H]&(y>0);L=np.full_like(y,np.nan);L[ok]=np.log(y[ok]/np.maximum((known[:,:H]*exp)[ok],.005));sea=_season(L,reg,mo,masks,gaps,path,pr);mx,ev=_macro_panel(x,ax,H);D=_drivers(kd,ax,H,L-sea[:,:H],mx,ev);sea=.4*sea+.6*_season(L-D[:,:H],reg,mo,masks,gaps,path,pr);R=L-D[:,:H]-sea[:,:H];ss,tr=trend_season(R,kd,ax,H,sw);U=factorpath(R-.7*ss[:,:H],kd,macrodesign(x,ax,H),H);D2=D+.67*U+.60*ss+.42*tr; R=L-D2[:,:H]-sea[:,:H];ml,n=_project(kd,L-sea[:,:H],ax,H,sw,D2);long,cn=_loc(R,clip=.37);rp=normalizer(kd,long,cn,_analog(kd,long,cn));omega=(3/(3+n))[:,None];ml=np.exp((1-.76*omega)*np.log(np.maximum(.01,ml))+.76*omega*np.clip(rp[:,None]+D2,-2,12));err=R-long[:,None];sigma=.55*np.sqrt(np.nansum(np.minimum(err**2,.75),axis=1)/np.maximum(cn,1))+.45*.31;sc=mixmedian(kd,cu,ch,y,path,pr,prior,masks,gaps,fi,ft,mo,H,sigma,age[fi,ft]);return pd.DataFrame({'DynamicFactors':ml[fi,ft]*np.exp(sea[fi,ft])*sc*known[fi,ft]*live[fi,ft]},index=f.index)
