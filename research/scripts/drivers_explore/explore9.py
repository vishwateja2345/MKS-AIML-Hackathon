import pandas as pd, numpy as np, sys, itertools
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date')
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
d = d.assign(dem=d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level))
g = d.groupby(['SKU_ID','Region'])
attr = g.agg(ch=('Sales_Channel','first'), nc=('Customer_Name','nunique'), cust=('Customer_Name','last'))
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='dem', aggfunc='first')
attr = attr.reindex(piv.index)
months = np.array(piv.columns); T=len(months); idx=np.arange(T); mon=np.array([int(x[5:]) for x in months]); yr=np.array([int(x[:4]) for x in months])
ml = m.set_index('SKU_ID'); sku = piv.index.get_level_values(0)
la = ml.Effective_Launch.reindex(sku).values; eo = ml.Effective_EOL.reindex(sku).fillna('9999-12').values
keep = (piv.notna().mean(axis=1)>=0.95).values & (la<='2019-01') & (eo>'2026-10') & (attr.nc.values==1)
F = piv[keep].T.interpolate(limit_direction='both').T
A = attr[keep]
COVID=(months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12'); PRE=(months>='2022-11')&(months<='2023-02')
MX = mac[IND].values
def lagx(k, L):
    xi = idx-L; x = np.full(T, np.nan); ok = xi>=0; x[ok] = MX[xi[ok],k]
    c = np.zeros(T,bool); c[ok] = (months[xi[ok]]>='2020-02')&(months[xi[ok]]<='2020-09'); return x, c
def fit(y, specs, ela=False):
    s = ~COVID&~PRE
    if ela: s &= ~CHIP
    xs=[]
    for k,L in specs:
        x,c = lagx(k,L); s &= ~np.isnan(x) & ~c; xs.append(x)
    Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]] + [x[s] for x in xs])
    b = np.linalg.lstsq(Z, y[s], rcond=None)[0]
    r = y[s]-Z@b; Z0=Z[:,:13]; r0 = y[s]-Z0@np.linalg.lstsq(Z0,y[s],rcond=None)[0]
    return 1-(r@r)/(r0@r0), b[13:]
def best_single(y, ela=False):
    res=[]
    for k in range(len(IND)):
        for L in range(0,7):
            pr2,b = fit(y,[(k,L)],ela); res.append((round(pr2,3), IND[k][:10], L, round(b[0],4)))
    res.sort(reverse=True); return res[:3]
fam = F.index.get_level_values(0).str[:3]
print('== by channel (all families)')
for ch in sorted(A.ch.unique()):
    sel = (A.ch==ch).values
    y = np.log(F[sel].sum().values)
    print(ch, sel.sum(), best_single(y))
print('== by family x channel')
for f in sorted(set(fam)):
    for ch in sorted(A.ch.unique()):
        sel = (A.ch==ch).values & (fam==f)
        if sel.sum()<15: continue
        y = np.log(F[sel].sum().values)
        print(f, ch, sel.sum(), best_single(y, f=='ELA'))
print('== by region (all families)')
reg = F.index.get_level_values(1)
for r in sorted(set(reg)):
    sel = (reg==r)
    y = np.log(F[sel].sum().values)
    print(r, sel.sum(), best_single(y))
print('== by customer')
for c in sorted(A.cust.unique()):
    sel = (A.cust==c).values
    if sel.sum()<30: continue
    y = np.log(F[sel].sum().values)
    print(c, sel.sum(), best_single(y))
