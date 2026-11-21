"""Additional transparent baselines: fixed zero, TSB obsolescence, ADIDA quarterly means,
calendar-slot median and a damped Holt model with additive seasons. Never fill an unknown with zero."""
import numpy as np,pandas as pd,warnings
from evaluate import structural_zero

def extra_bench(h,f,m,o):
    pair=['SKU_ID','Region'];keys=pd.MultiIndex.from_frame(f[pair]);hist=h.pivot(index=pair,columns='Date',values='Demand');axis=pd.period_range(h.Date.min(),o,freq='M');hist=hist.reindex(columns=axis.astype(str));Y=hist.to_numpy(float);seen=np.isfinite(Y);K,H=Y.shape;ki=hist.index.get_indexer(keys);valid=ki>=0;k=np.maximum(ki,0);mf=pd.PeriodIndex(f.Date,freq='M');mo=axis.month.to_numpy()-1;lead=mf.asi8-pd.Period(o,'M').ordinal;month=mf.month.to_numpy()-1;fam=h[h.Date>=str(pd.Period(o,'M')-11)].groupby('Product_Family').Demand.median();prior=f.Product_Family.map(fam).fillna(h.Demand.median()).to_numpy(float)
    # TSB updates order probability every observed period, order size only on positive periods.
    s=np.ones(K);p=np.ones(K);init=np.zeros(K,bool);posit=np.zeros(K,bool)
    for t in range(H):
        z=Y[:,t];ob=seen[:,t];hit=ob&(z>0);p=np.where(ob,np.where(init,.90*p+.10*hit,hit),p);s=np.where(hit,np.where(posit,.9*s+.1*z,z),s);init|=ob;posit|=hit
    tsb=np.where(valid&(init[k]),(p*s*posit)[k],prior)
    # ADIDA: thirds end at the latest observation. Incomplete quarters do not enter levels.
    n=H//3;yy=Y[:,H-3*n:].reshape(K,n,3);vv=np.isfinite(yy).all(-1);qs=np.nansum(yy,axis=-1)/3.;l=np.zeros(K);ok=np.zeros(K,bool)
    for t in range(n):
        l=np.where(vv[:,t],np.where(ok,.70*l+.30*qs[:,t],qs[:,t]),l);ok|=vv[:,t]
    ad=np.where(valid&ok[k],l[k],prior)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); last=np.nanmedian(Y[:,-18:],axis=1);slots=np.column_stack([np.nanmedian(Y[:,mo==j][:,-3:],axis=1) for j in range(12)]);long=np.nanmedian(Y,axis=1)
    pp=slots[k,month];fallback=np.where(np.isfinite(last[k]),last[k],np.where(np.isfinite(long[k]),long[k],prior));sm=np.where(valid&np.isfinite(pp),pp,np.where(valid,fallback,prior))
    # Damped Holt + seasonal indices initialized from the first full or partial year.
    init=np.zeros(K,bool);level=np.zeros(K);b=np.zeros(K);season=np.ones((K,12));nobs=np.zeros(K);phi=.88
    for t in range(H):
        j=mo[t];z=Y[:,t];ob=seen[:,t];start=ob&~init;level=np.where(start,z,level);lev=level.copy(); deseason=np.nan_to_num(z)/np.maximum(season[:,j],.25);pred=level+phi*b;level=np.where(ob&~start,.19*deseason+.81*pred,np.where(init&~ob,pred,level));level=np.maximum(0.,level);b=np.where(ob&~start,.035*(level-lev)+.965*phi*b,phi*b);sn=np.clip(np.nan_to_num(z)/np.maximum(level,1),.0,4);season[:,j]=np.where(ob&~start,.20*sn+.80*season[:,j],season[:,j]);nobs+=ob;init|=ob
    hw=np.where(valid&init[k],np.maximum(0,level[k]+b[k]*phi*(1-phi**lead)/(1-phi))*season[k,month],prior)
    out=pd.DataFrame(dict(Zero=np.zeros(len(f)),TSB=tsb,ADIDA=ad,Calendar_median_3yr=sm,Holt_damped=hw),index=f.index);out.loc[structural_zero(f,m),:]=0;return out
