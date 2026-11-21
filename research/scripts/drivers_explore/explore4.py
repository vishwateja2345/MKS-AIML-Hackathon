import pandas as pd, numpy as np, sys, itertools
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date'); sp = D.load_series_profile()
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
dem = d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level)
d = d.assign(dem=dem)
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='dem', aggfunc='first')
months = np.array(piv.columns); T=len(months); idx=np.arange(T); mon=np.array([int(x[5:]) for x in months])
bad = sp[(sp.Lost_Account==True)|(sp.Customer_Switches>0)].set_index(['SKU_ID','Region']).index
piv = piv[~piv.index.isin(bad)]
ml = m.set_index('SKU_ID')
def panel(lo, hi):
    cols = (months>=lo)&(months<=hi)
    P = piv.loc[:, cols]
    cov = P.notna().mean(axis=1)
    sku = P.index.get_level_values(0)
    la = ml.Effective_Launch.reindex(sku).values; eo = ml.Effective_EOL.reindex(sku).fillna('9999-12').values
    keep = (cov>=0.95).values & (la<=lo) & (eo>hi)
    F = piv[keep].T.interpolate(limit_direction='both').T
    fam = F.index.get_level_values(0).str[:3]
    tot = pd.DataFrame({f: F[fam==f].sum() for f in sorted(set(fam))}); tot['ALL']=tot.sum(axis=1)
    return tot, keep.sum()
COVID = (months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12'); PRE=(months>='2022-11')&(months<='2023-02')
def xlag(ind, L):
    v = mac[ind]; return np.array([v.get(U.idx_to_ym(i-L), np.nan) if i-L>=0 else np.nan for i in idx])
def covid_ind(L):
    xm = np.array([U.idx_to_ym(i-L) if i-L>=0 else '0000-00' for i in idx]); return (xm>='2020-02')&(xm<='2020-09')
def resid(v, Z):
    return v - Z@np.linalg.lstsq(Z, v, rcond=None)[0]
def dummies(s): return (mon[s][:,None]==np.arange(1,13)[None,:]).astype(float)
def seasonal(y, f, excl_pre):
    s = ~COVID & ~np.isnan(y)
    if f=='ELA': s &= ~CHIP
    if excl_pre: s &= ~PRE
    yr = np.array([int(x[:4]) for x in months])
    Y = (yr[s][:,None]==np.unique(yr)[None,:]).astype(float)
    Z = np.column_stack([Y, dummies(s)[:,1:]])
    b = np.linalg.lstsq(Z, y[s], rcond=None)[0]
    se = np.r_[0, b[Y.shape[1]:]]; se -= se.mean()
    return se[mon-1]
def corr_table(tot, lo, hi, method, excl_pre):
    out = {}
    per = (months>=lo)&(months<=hi)
    for f in tot.columns:
        y = np.log(tot[f].reindex(months).values)
        if method=='B': ys = y - seasonal(np.log(tot[f].reindex(months).values), f, excl_pre)
        for ind in IND:
            for L in range(13):
                x = xlag(ind, L)
                s = per & ~COVID & ~covid_ind(L) & ~np.isnan(x) & ~np.isnan(y)
                if f=='ELA': s &= ~CHIP
                if excl_pre: s &= ~PRE
                if s.sum()<18: out[(f,ind,L)] = np.nan; continue
                if method=='A': Z = np.column_stack([dummies(s), idx[s]]); ry = resid(y[s], Z); rx = resid(x[s], Z)
                else: Z = np.column_stack([np.ones(s.sum()), idx[s]]); ry = resid(ys[s], Z); rx = resid(x[s], Z)
                out[(f,ind,L)] = np.corrcoef(ry, rx)[0,1]
    return pd.Series(out)
def best(s):
    df = s.rename('c').reset_index(); df.columns=['f','ind','L','c']
    df = df.dropna()
    i = df.groupby(['f','ind']).c.apply(lambda v: v.abs().idxmax())
    b = df.loc[i.values].set_index(['f','ind'])
    return b
PER = {'all':('2019-01','2026-10'),'early':('2019-01','2022-12'),'late':('2023-01','2026-10')}
tot_all, n_all = panel('2019-01','2026-10')
print('panel all', n_all)
res = {}
for method, ex in [('A',False),('A',True),('B',False),('B',True)]:
    for p,(lo,hi) in PER.items():
        res[(method,ex,p,'fixed')] = best(corr_table(tot_all, lo, hi, method, ex))
for p,(lo,hi) in PER.items():
    if p=='all': continue
    tp, n = panel(lo,hi); print('panel', p, n)
    res[('A',True,p,'period')] = best(corr_table(tp, lo, hi, 'A', True))
    res[('B',True,p,'period')] = best(corr_table(tp, lo, hi, 'B', True))
keyind = ['ISM_Manufacturing_PMI','New_Vehicle_Orders_Index','Auto_Production_YoY_Pct']
rows=[]
for f in tot_all.columns:
    for ind in keyind:
        r = [f, ind[:10]]
        for k,v in res.items():
            if (f,ind) in v.index: r.append(f"{int(v.loc[(f,ind),'L'])}/{v.loc[(f,ind),'c']:+.2f}")
            else: r.append('')
        rows.append(r)
cols = ['f','ind'] + ['%s%s-%s-%s'%(k[0],'x' if k[1] else '',k[2][:2],k[3][:3]) for k in res]
print(pd.DataFrame(rows, columns=cols).to_string(index=False))
# overall best indicator per family by method
for k,v in res.items():
    if k[2]!='all': continue
    bb = v.reset_index(); bb['a']=bb.c.abs()
    top = bb.sort_values('a', ascending=False).groupby('f').head(1)
    print(k, [(r.f, r.ind[:10], int(r.L), round(r.c,2)) for r in top.itertuples()])
