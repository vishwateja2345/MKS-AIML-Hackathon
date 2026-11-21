import pandas as pd, numpy as np, sys, time
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
t0=time.time()
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date'); sp = D.load_series_profile()
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
d = d.assign(dem=d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level))
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='dem', aggfunc='first')
months = np.array(piv.columns); T=len(months); idx=np.arange(T); mon=np.array([int(x[5:]) for x in months]); yr=np.array([int(x[:4]) for x in months])
bad = sp[(sp.Lost_Account==True)|(sp.Customer_Switches>0)].set_index(['SKU_ID','Region']).index
piv = piv[~piv.index.isin(bad)]
ml = m.set_index('SKU_ID'); sku = piv.index.get_level_values(0)
la = ml.Effective_Launch.reindex(sku).values; eo = ml.Effective_EOL.reindex(sku).fillna('9999-12').values
keep = (piv.notna().mean(axis=1)>=0.95).values & (la<='2019-01') & (eo>'2026-10')
F = piv[keep].T.interpolate(limit_direction='both').T
fam = F.index.get_level_values(0).str[:3]
tot = pd.DataFrame({f: F[fam==f].sum() for f in sorted(set(fam))}); tot['ALL']=tot.sum(axis=1)
COVID=(months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12'); PRE=(months>='2022-11')&(months<='2023-02')
MX = mac[IND].values  # 113 x 8, row i = month idx i
def season(f):
    y = np.log(tot[f].values); s = ~COVID & ~PRE
    if f=='ELA': s &= ~CHIP
    Y = (yr[s][:,None]==np.unique(yr)[None,:]).astype(float); M=(mon[s][:,None]==np.arange(2,13)[None,:]).astype(float)
    b = np.linalg.lstsq(np.column_stack([Y,M]), y[s], rcond=None)[0]; se = np.r_[0,b[Y.shape[1]:]]; se-=se.mean()
    return y - se[mon-1], se
DS = {f: season(f)[0] for f in tot.columns}
def resid(A, s):
    Z = np.column_stack([np.ones(s.sum()), idx[s]]); return A - Z@np.linalg.lstsq(Z, A, rcond=None)[0]
def curves(lo, hi, exind=True, minN=24):
    per=(months>=lo)&(months<=hi); out={}
    for f in tot.columns:
        for k,ind in enumerate(IND):
            cs=[];ns=[]
            for L in range(13):
                xi = idx-L; x = np.where(xi>=0, MX[np.clip(xi,0,None),k], np.nan)
                xc = np.zeros(T,bool); xc[xi>=0] = COVID[np.clip(xi,0,None)][xi>=0] if False else ((months[np.clip(xi,0,None)]>='2020-02')&(months[np.clip(xi,0,None)]<='2020-09'))[xi>=0]
                s = per & ~COVID & ~PRE & ~np.isnan(x)
                if exind: s &= ~xc
                if f=='ELA': s &= ~CHIP
                n=s.sum(); ns.append(n)
                if n<minN: cs.append(np.nan); continue
                ry=resid(DS[f][s],s); rx=resid(x[s],s); cs.append(float(ry@rx/np.sqrt((ry@ry)*(rx@rx))))
            out[(f,ind)] = (np.array(cs), np.array(ns))
    return out
for exind in [True, False]:
    print('######## exclude indicator covid =', exind)
    A = curves('2019-01','2026-10',exind); E = curves('2019-01','2022-12',exind); Lt = curves('2023-01','2026-10',exind)
    rows=[]
    for (f,ind),(c,n) in A.items():
        if np.all(np.isnan(c)): continue
        b = int(np.nanargmax(np.abs(c))); sg = np.sign(c[b])
        def sb(cc):
            if np.all(np.isnan(cc[0])): return (None, np.nan, np.nan)
            v = sg*cc[0]; j=int(np.nanargmax(v)); return (j, cc[0][j], cc[0][b])
        e = sb(E[(f,ind)]); l = sb(Lt[(f,ind)])
        rows.append([f, ind[:12], b, round(c[b],2), n[b], e[0], round(e[1],2), round(e[2],2), l[0], round(l[1],2), round(l[2],2)])
    df = pd.DataFrame(rows, columns=['f','ind','L','r','N','Le','re','re@L','Ll','rl','rl@L'])
    df['a']=df.r.abs()
    print(df.sort_values(['f','a'],ascending=[True,False]).groupby('f').head(4).drop(columns='a').to_string(index=False))
print('time', time.time()-t0)
# print curves for key pairs
A = curves('2019-01','2026-10',True)
for key in [('HYD','ISM_Manufacturing_PMI'),('ELA','New_Vehicle_Orders_Index'),('PTC','Auto_Production_YoY_Pct'),('BSS','Auto_Production_YoY_Pct'),('CSS','Auto_Production_YoY_Pct'),('CSS','Raw_Material_Cost_Index'),('THM','ISM_Manufacturing_PMI'),('THM','Vehicle_Inventory_Days'),('PMP','ISM_Manufacturing_PMI'),('ALL','ISM_Manufacturing_PMI')]:
    print(key, np.round(A[key][0],2))
