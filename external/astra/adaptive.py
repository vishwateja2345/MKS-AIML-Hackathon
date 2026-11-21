"""An order-state mixture, SKU-wide drift and peer-informed cold-start alternative to ML.
This model extends, rather than re-estimates, the incumbent's shared scenario response.
"""
import numpy as np,pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from model import (_prepare,_patterns,_customer_impacts,_event_offsets,_season,_drivers,_project,_months,_macro_panel,_codes,_loc,_analog)
from transport import normalizer

def trend_season(R,kd,ax,H,sw):
    sku=_codes(kd.SKU_ID);S=sku.max()+1;t=np.arange(H);age=H-1-t;cur=np.where(t<np.where(sw,t,-500).max(1)[:,None],.27,1.);ok=np.isfinite(R);global_m=np.nanmedian(R[np.isfinite(R)]);orig,n=_loc(R,cur,clip=.36);m=np.where(np.isfinite(orig),orig,global_m);eps=np.zeros_like(R);np.subtract(R,m[:,None],where=ok,out=eps);w=ok*np.minimum(1,.30/np.maximum(np.abs(eps),.001))*np.exp(-age/70)*cur;gi=sku[:,None]*H+t;mu=global_m;month=ax%12;mi=(sku[:,None]*12+month[:H]); ii,jj=np.where(ok);code=mi[ii,jj];cnt=np.bincount(code,weights=w[ii,jj],minlength=S*12);val=np.bincount(code,weights=w[ii,jj]*eps[ii,jj],minlength=S*12);ss=(val/(cnt+13)).reshape(S,12); ss-=ss.mean(1,keepdims=True);season=ss[sku[:,None],month]; eps-=season[:,:H]; # fit SKU-specific residual trend, not an extrapolation of the entire macro cycle
    age2=np.broadcast_to(-age,R.shape).astype(float); mt=(age2*w).sum(1)/np.maximum(w.sum(1),1);tt=age2-mt[:,None];var=np.bincount(sku,weights=(w*tt**2).sum(1),minlength=S);xy=np.bincount(sku,weights=(w*tt*eps).sum(1),minlength=S);coef=np.clip(xy/(var+1200),-.013,.013)[sku];
    # The fitted trailing period plus a damped extrapolation to the forecast center.
    ext=np.where(ax<=ax[H-1],ax-ax[H-1],22*(1-np.exp(-np.maximum(0,ax-ax[H-1])/22)));return season,coef[:,None]*ext

def mixmedian(kd,cu,ch,y,path,prob,prior,masks,gaps,fi,ft,mo,H,scale,aa):
    # Integrate over the joint schedule/quantity distribution. In particular, the median
    # on a new contract is not the expected gap times a single positive-order quantile.
    K=len(kd);M=len(prior); support=np.isfinite(y).sum(1); reg=_codes(kd.Region);sku=_codes(kd.SKU_ID);out=np.zeros(len(fi));nn=np.arange(K);firm=prob.copy();w=np.minimum(support/24,1)*(support>=9); gstat=prior.copy();pg=np.zeros((K,M)); data=np.column_stack([reg,ch[:,H-1],cu[:,H-1]]);groups=[reg,_codes(data[:,0],data[:,1]),_codes(data[:,0],data[:,2]),sku];
    def avg(g,lo,base):
        ng=g.max()+1;counts=np.bincount(g,w,minlength=ng); rn=np.stack([np.bincount(g,w*prob[:,k],minlength=ng) for k in range(M)],1);return (rn[g]+lo*base)/(counts[g,None]+lo)
    cur=avg(reg,12,prior);cur=.5*avg(groups[1],22,cur)+.5*avg(groups[2],26,cur);peer=.79*cur+.21*avg(sku,3,cur); wt=6/(6+support**1.8);firm=prob*(1-wt[:,None])+peer*wt[:,None];firm/=np.maximum(firm.sum(1,keepdims=True),.0001)
    for j in np.unique(mo[ft]):
        ix=np.flatnonzero(mo[ft]==j);k=fi[ix]; pp=firm[k].copy(); changed=(cu[k,H-1]!=cu[k,ft[ix]])&(cu[k,H-1]>0)&(cu[k,ft[ix]]>0); pp[changed]=pp[changed]*.5+peer[k[changed]]*.5
        on=masks[:,j]; oc=pp[:,on]; p0=1-oc.sum(1);g=np.minimum(np.maximum(1,gaps[on,j]),np.maximum(1,np.nan_to_num(aa[ix],nan=100)+1)[:,None]);sigma=np.clip(scale[k]+.48/np.sqrt(1+support[k]),.19,.90);lb=np.zeros(len(ix));ub=np.full(len(ix),20.); uq=np.unique(g); # mixture CDF per distinct duration avoids expensive scheme enumeration
        mass={v:(oc*(g==v)).sum(1) for v in uq};
        for _ in range(19):
            q=(lb+ub)*.5;c=p0.copy();
            for n,p in mass.items():c+=p*ndtr(np.log(np.maximum(q,1e-7)/n)/sigma)
            u=c<.5;lb=np.where(u,q,lb);ub=np.where(u,ub,q)
        out[ix]=np.where(p0>=.5,0,(lb+ub)*.5)
    return out

def predict_adaptive(h,f,m,x,e,origin):
    kd,ax,H,y,cu,cun,ch,chn,sw,fi,ft=_prepare(h,f,m,origin);mo=ax%12;reg=_codes(kd.Region)
    with threadpool_limits(1):
        masks,gaps,path,on,hg,pr,prior=_patterns(y,mo[:H],sw);imp=_customer_impacts(kd,ax,H,y,on,hg,cu,cun,e);evt,entry=_event_offsets(kd,ax,cu,cun,ch,chn,e,imp);age=ax[None,:]-_months(kd.Launch_Date)[:,None];end=_months(kd.EOL_Date)[:,None]-ax[None,:];live=(~np.isfinite(age)|(age>=0))&(~np.isfinite(end)|(end>=0))&(entry>0);ramp=np.where(np.isfinite(age),1-np.exp(-(np.maximum(age,0)+.85)/5),1);taper=np.where(np.isfinite(end),np.clip(.34+.112*end,.34,1),1);known=evt*entry*ramp*taper;exp=np.where(np.isfinite(age[:,:H]),np.minimum(hg,np.maximum(1,age[:,:H]+1)),hg);ok=on&live[:,:H]&(y>0);L=np.full_like(y,np.nan);L[ok]=np.log(y[ok]/np.maximum((known[:,:H]*exp)[ok],.005));sea=_season(L,reg,mo,masks,gaps,path,pr);mx,ev=_macro_panel(x,ax,H);D=_drivers(kd,ax,H,L-sea[:,:H],mx,ev);sea2=_season(L-D[:,:H],reg,mo,masks,gaps,path,pr);sea=.38*sea+.62*sea2;R=L-D[:,:H]-sea[:,:H]; own,trend=trend_season(R,kd,ax,H,sw);D1=D+.69*own+.80*trend;ml,n=_project(kd,L-sea[:,:H],ax,H,sw,D1)
        # For very thin leaves, use regional and same-part mature peer factors in place of a
        # weakly identified local-level estimate. Established accounts retain their own level.
        long,cn=_loc(L-D1[:,:H]-sea[:,:H],clip=.37); rp=normalizer(kd,long,cn,_analog(kd,long,cn));unc=np.exp(np.clip(rp[:,None]+D1,-2,12));omega=(3/(3+n))[:,None];ml=np.exp((1-.76*omega)*np.log(np.maximum(ml,.01))+.76*omega*np.log(np.maximum(unc,.01)));
        err=R-long[:,None];sigma=np.sqrt(np.nansum(np.minimum(err**2,.75),axis=1)/np.maximum(cn,1));sigma=.55*sigma+.45*.31;sc=mixmedian(kd,cu,ch,y,path,pr,prior,masks,gaps,fi,ft,mo,H,sigma,age[fi,ft]); point=ml[fi,ft]*np.exp(sea[fi,ft])*sc*known[fi,ft]*live[fi,ft];return pd.DataFrame({'AdaptiveCalendar':point},index=f.index)
