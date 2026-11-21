"""Cross-region, regularized response model for a SKU's active order calendar.

Uses only training requests, the forecast roster, and announced macro/event paths.
All seasonal and driver effects are estimated jointly: a moved holiday or a demand
shock must not become a permanent level or coupon in a sparse ordering calendar.
"""
import numpy as np, pandas as pd, warnings
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from model import (_prepare,_patterns,_customer_impacts,_event_offsets,_codes,_field,_months,_DRIVERS,_loc,_analog)

def _calendar(kd,axis,H,cu,cun,ch,chn,events,known):
    # Moving holidays' active and recovery shares. Yearly French/North-American closure
    # seasonality is identified by month, contract schedule, and regional interactions.
    K,T=len(kd),len(axis); idx=np.arange(T); reg=_codes(kd.Region); r=kd.Region.str.lower().to_numpy(); data=[]
    for tag, previous in [('lunar',False),('lunar',True),('ramadan',False),('ramadan',True)]:
        frac=np.zeros((K,T),'float32')
        for e in events.itertuples():
            if tag not in e.Description.lower():continue
            start=pd.Timestamp(e.Start_Date);end=pd.Timestamp(e.End_Date); sr=(r==e.Scope_Value.lower()); n=(end-start).days+1
            for mo in pd.period_range(start,end,freq='M'):
                q=mo.ordinal-int(axis[0]) + int(previous)
                if q<0 or q>=T:continue
                days=(min(end,mo.end_time.normalize())-max(start,mo.start_time)).days+1
                frac[sr,q]=days/n
        data.append(frac)
    return data

def _physical_x(macro,axis,H):
    start=int(axis[0]); ss=np.arange(start-6,int(axis[-1])+1); time=_months(macro.Date); arr=[]
    for c,center,scale in zip(_DRIVERS,[50,0,55,100,100,78,95,70],[6,10,18,30,12,7,30,30]):
        v=pd.to_numeric(macro[c],errors='coerce').to_numpy(float);good=np.isfinite(v)&np.isfinite(time); hist=good&(time<=axis[H-1]); train=ss<=axis[H-1];out=np.zeros(len(ss));
        if hist.any():out[train]=np.interp(ss[train],time[hist],v[hist]);out[~train]=np.interp(ss[~train],time[good],v[good]);
        else:out[:]=center
        arr.append(np.clip((out-center)/scale,-4,4))
    arr=np.stack(arr,axis=1); lag=np.stack([arr[6-j:len(arr)-j] for j in range(7)],axis=1)
    # Grouped lag windows keep far fewer effectively free parameters than a full lag search.
    # Delay-specific slope deviations and a time trend are shrunk towards the portfolio.
    high=[0,1,2,4,5]; allx=lag[:,2:4].mean(axis=1); near=lag[:,0:2].mean(axis=1); far=lag[:,4:7].mean(axis=1); t=(axis-axis[H-1])/36.
    x=np.column_stack([allx[:,high],allx[:,[3,6]]*.12,allx[:,7],(np.maximum(allx[:,7],0)-np.maximum(allx[:,7]-.7,0))*.40,t*.32,
                       (near[:,high]-allx[:,high])*.75,(far[:,high]-allx[:,high])*.65]);return x

def _estimate(kd,axis,H,Y,on,hgap,live,sw,cu,ch,known,masks,gaps,path,prob,prior,macro,events,cun,chn):
    K,T=len(kd),len(axis); mh=axis[:H]%12; mo=axis%12; ids=np.arange(K); sku=_codes(kd.SKU_ID); reg=_codes(kd.Region); fam=_codes(kd.Product_Family); app=_codes(kd.Powertrain_Application);
    prob_order=prob@masks; g_for=prob@(masks*gaps)/np.maximum(prob_order,1e-10);fstate=prob.argmax(1); st=np.column_stack((path,np.broadcast_to(fstate[:,None],(K,T-H)))); s_mask=masks.sum(1)[st]; hgap=np.column_stack((hgap,g_for[:,mo[H:]])); gcat=np.select([hgap>2.55,hgap>1.45],[2,1],default=0)
    age=axis[None,:]-_months(kd.Launch_Date)[:,None]; remaining=_months(kd.EOL_Date)[:,None]-axis[None,:]; exposure=np.where(np.isfinite(age),np.minimum(np.maximum(1,hgap),np.maximum(1,age+1)),np.maximum(1,hgap)); stage=np.digitize(np.nan_to_num(age,nan=200.),[1,3,6,10,17,30]); endstage=np.digitize(np.nan_to_num(remaining,nan=200.),[0,2,4,8,13]);
    valid=on&live[:,:H]&(Y>0); ii,jj=np.where(valid); yy=np.log(Y[ii,jj]/np.maximum(.008,(known*exposure)[ii,jj])); nn=len(ii); ident=ids[:,None];tobs=np.arange(H); lastsw=np.where(sw,tobs,-500).max(axis=1); ww0=(.65+.35*np.exp((jj-H+1)/36.))*np.where(jj<lastsw[ii],.35,1.);counts=np.bincount(ii,minlength=K)
    w=ww0.copy(); pfit=np.zeros(nn); ffit=np.zeros((K,T)); ai=np.zeros(K); terms=[]
    def term(idx,order,pull):
        idx=np.broadcast_to(idx,(K,T)).astype('int32');g=idx[ii,jj]; size=int(idx.max()+1);terms.append([order,float(pull),idx,g,np.zeros(size)])
    # SKU-wide yearly tail, cadence/size effects and regional shutdowns get their own terms.
    term(reg[:,None]*12+mo,0,13);term(fam[:,None]*12+mo,0,18);term(sku[:,None]*12+mo,2,15);term(ident*12+mo,3,14)
    phase=np.select([s_mask==0,s_mask<=4,s_mask<=6,s_mask==8,s_mask==11],[0,1,2,3,4],default=5);term((reg[:,None]*6+phase)*3+gcat,0,19);term((reg[:,None]*3+gcat)*12+mo,1,16)
    term(reg[:,None]*12*max(1,int(ch.max())+1)+ch*12+mo,1,45);term(stage,0,35);term(endstage,0,40)
    # Peer fixed effects are shared where a series has no observations. Current-account
    # intercept deviations and slow changes are modestly pulled toward the same SKU's peers.
    coup=_calendar(kd,axis,H,cu,cun,ch,chn,events,known); z0=np.column_stack([d[ii,jj] for d in coup]); cb=np.zeros(z0.shape[1]);
    X=_physical_x(macro,axis,H); X-=X[:H].mean(0); nfeat=X.shape[1]; macro_terms=[]
    for j,(grp,pen) in enumerate([(np.zeros(K,dtype=int),2.8),(fam,9.),(app,9.),(reg,15.),(sku,15.)]):
        sz=int(grp.max()+1);macro_terms.append([grp,float(pen),np.zeros((sz,nfeat))]);
    # Estimate weighted conditional group regressions after eliminating each group's
    # intercept. Centering each covariate around the observed group times reduces
    # launch and regime composition bias.
    def md(grp):return grp[:,None]*H+np.arange(H)
    for itr in range(8):
        pfit-=ai[ii]; r=yy-pfit; ws=np.bincount(ii,weights=w,minlength=K); ai=np.bincount(ii,weights=w*r,minlength=K)/np.maximum(ws,1e-12);pfit+=ai[ii]
        for order,pen,idx,g,coef in terms:
            if itr < order:continue
            pfit-=coef[g]; rr=yy-pfit;ng=len(coef);wt=np.bincount(g,weights=w,minlength=ng);coef[:]=np.bincount(g,weights=w*rr,minlength=ng)/(wt+pen);pfit+=coef[g]
        pfit-=z0@cb; rr=yy-pfit; cb=np.linalg.solve(z0.T@(w[:,None]*z0)+np.eye(len(cb))*25,z0.T@(w*rr));pfit+=z0@cb
        for k,(grp,pen,coef) in enumerate(macro_terms):
            if k==4 and itr<2:continue
            g=grp[ii]*H+jj; ng=len(coef);pfit-=(coef[grp]@X[:H].T)[ii,jj];rr=yy-pfit
            W=np.bincount(g,weights=w,minlength=ng*H).reshape(ng,H); WY=np.bincount(g,weights=rr*w,minlength=ng*H).reshape(ng,H); swg=W.sum(1,keepdims=True);mean=(W@X[:H])/np.maximum(swg,1); Xh=X[None,:H,:]-mean[:,None,:]; Xw=Xh*W[:,:,None];A=np.swapaxes(Xw,1,2)@Xh; rhs=np.einsum('ntp,nt->np',Xh,WY); mult=np.ones(nfeat); mult[7:10]=[1.8,2.,2.] if k!=2 else [0.25,1.,.8];
            if k==4:mult[7:10]=[1.5,3.,3.]
            if k in (0,1,3):mult[7:10]=[16.,24.,24.]
            eff=np.maximum(1.,swg[:,0]/H) # scale by observed panel width; dates, not leaf rows, identify shared macro shocks
            coef[:]=np.linalg.solve(A+np.diag(pen*mult)[None,:,:]*eff[:,None,None],rhs[:,:,None])[:,:,0];pfit+=(coef[grp]@X[:H].T)[ii,jj]
        w=ww0*np.minimum(1.,.33/np.maximum(np.abs(yy-pfit),1e-8));
    for _,_,idx,_,coef in terms:ffit+=coef[idx]
    for j,bb in enumerate(cb):ffit+=bb*coup[j]
    for grp,_,coef in macro_terms:ffit+=coef[grp]@X.T
    # Re-anchor individual levels after global response is removed. Robust local
    # estimates accommodate one-off large orders; a genuine break gets higher weight.
    R=np.full((K,H),np.nan);R[ii,jj]=yy-ffit[ii,jj];Xage=H-1-np.arange(H); agew=np.exp(-Xage/29)[None,:]*np.where(np.arange(H)<lastsw[:,None],.30,1.); mu,n=_loc(R,agew,clip=.34);long,_=_loc(R,np.where(np.arange(H)<lastsw[:,None],.4,1.),clip=.40);pr=_analog(kd,long,counts);mlong=np.where(np.isfinite(long),long,pr);muf=(np.nan_to_num(mu)*n+pr*1.2)/(n+1.2); recent,nr=_loc(R,(Xage<10)*np.where(np.arange(H)<lastsw[:,None],.2,1.),clip=.32);old,no=_loc(R,((Xage>=10)&(Xage<35)).astype(float),clip=.32); drift=np.nan_to_num(recent-old);support=(nr/(nr+2.5))*(no/(no+4));wshift=np.clip((np.abs(drift)-.20)/.37,0,1)*support;muf+=wshift*np.where(np.isfinite(recent),recent-muf,0)
    # Per-SKU time trends survive when seen consistently in multiple regions.
    den=np.bincount(sku,weights=support,minlength=sku.max()+1); shrunk=(np.bincount(sku,weights=np.clip(drift,-.52,.52)*support,minlength=len(den))/(den+1.3))[sku]; rel=.60*shrunk+.28*np.clip(drift,-.45,.45)*support; rel=np.clip(rel,-.33,.33)*(1-wshift);
    lead=np.maximum(0,axis-axis[H-1]); ext=(12.+16.*(1-np.exp(-lead/16.)))/19.;mid=np.exp(np.clip(ffit+muf[:,None],-1.9,12)); trend=np.exp(np.clip(ffit+muf[:,None]+rel[:,None]*ext,-1.9,12));
    return mid,trend,counts,prob_order,g_for

def predict_plus(hist,future,master,macro,events,origin):
    kd,ax,H,y,cu,cun,ch,chn,sw,fi,ft=_prepare(hist,future,master,origin);mo=ax%12
    with threadpool_limits(1):
        masks,gaps,path,on,hg,pr,prior=_patterns(y,mo[:H],sw);imp=_customer_impacts(kd,ax,H,y,on,hg,cu,cun,events);evt,entry=_event_offsets(kd,ax,cu,cun,ch,chn,events,imp);age=ax[None,:]-_months(kd.Launch_Date)[:,None]; end=_months(kd.EOL_Date)[:,None]-ax[None,:];live=(~np.isfinite(age)|(age>=0))&(~np.isfinite(end)|(end>=0))&(entry>0);
        # Corrections for the smooth lifecycle ramp and taper can be learned from earlier launches.
        ramp=np.where(np.isfinite(age),1-np.exp(-(np.maximum(age,0)+.85)/5),1);taper=np.where(np.isfinite(end),np.clip(.34+.112*end,.34,1),1);known=ramp*taper*entry*evt
        mid,tr,n,p,gap=_estimate(kd,ax,H,y,on,hg,live,sw,cu,ch,known,masks,gaps,path,pr,prior,macro,events,cun,chn)
        pro=p[fi,mo[ft]].copy(); gg=gap[fi,mo[ft]].copy();old=cu[fi,H-1];new=cu[fi,ft]; changed=(old!=new)&(cun[old]!='')&(cun[new]!='');
        if changed.any():
            j=mo[ft[changed]]; b=prior@masks; gb=prior@(masks*gaps); weight=np.where(pr[fi[changed],1]>.7,.95,.50); s=(1-weight)*pro[changed]+weight*b[j];gg[changed]=((1-weight)*pro[changed]*gg[changed]+weight*gb[j])/np.maximum(s,1e-8);pro[changed]=s
        gg=np.minimum(gg,np.where(np.isfinite(age[fi,ft]),np.maximum(1,age[fi,ft]+1),100));sh=np.where(pro>.5,np.exp(.28*ndtri(np.clip(1-.5/np.maximum(pro,1e-8),.0001,.5))),0); scale=known[fi,ft]*gg*sh*live[fi,ft];return pd.DataFrame({'CrossRegion':mid[fi,ft]*scale,'CrossRegionTrend':tr[fi,ft]*scale},index=future.index)
