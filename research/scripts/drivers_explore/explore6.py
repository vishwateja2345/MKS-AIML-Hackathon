import pandas as pd, numpy as np, sys, itertools
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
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
app = ml.Powertrain_Application.reindex(sku).values
which = sys.argv[1]
keep = (piv.notna().mean(axis=1)>=0.95).values & (la<='2019-01') & (eo>'2026-10')
if which=='uni': keep &= (app=='Universal')
if which=='ice': keep &= (app=='ICE')
F = piv[keep].T.interpolate(limit_direction='both').T
fam = F.index.get_level_values(0).str[:3]
print(which, pd.Series(fam).value_counts().to_dict())
tot = pd.DataFrame({f: F[fam==f].sum() for f in sorted(set(fam))}); tot['ALL']=tot.sum(axis=1)
COVID=(months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12'); PRE=(months>='2022-11')&(months<='2023-02')
MX = mac[IND].values
def lagx(k, L):
    xi = idx-L; x = np.full(T, np.nan); ok = xi>=0; x[ok] = MX[xi[ok],k]
    c = np.zeros(T,bool); c[ok] = (months[xi[ok]]>='2020-02')&(months[xi[ok]]<='2020-09'); return x, c
def fit(f, specs, lo='2019-01', hi='2026-10'):
    y = np.log(tot[f].values)
    s = (months>=lo)&(months<=hi)&~COVID&~PRE
    if f=='ELA': s &= ~CHIP
    xs=[]
    for k,L in specs:
        x,c = lagx(k,L); s &= ~np.isnan(x) & ~c; xs.append(x)
    Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]] + [x[s] for x in xs])
    b, *_ = np.linalg.lstsq(Z, y[s], rcond=None)
    r = y[s]-Z@b; Z0 = Z[:, :13]; r0 = y[s]-Z0@np.linalg.lstsq(Z0,y[s],rcond=None)[0]
    return 1-(r@r)/(r0@r0), b[13:], s.sum(), np.sqrt(r@r/(s.sum()-Z.shape[1]))
# common sample for fair comparison: drop demand months whose lag<=6 indicator is covid -> exclude 2020-02..2021-03
for f in tot.columns:
    res=[]
    for k in range(len(IND)):
        for L in range(0,7):
            pr2, b, n, se = fit(f, [(k,L)], lo='2019-01')
            res.append((pr2, IND[k][:10], L, b[0], n, se))
    res.sort(reverse=True)
    top = res[:5]
    # best 2-indicator model
    best2=[]
    for (k1,L1),(k2,L2) in itertools.combinations([(k,L) for k in range(len(IND)) for L in range(0,7)],2):
        if k1==k2: continue
        pr2, b, n, se = fit(f, [(k1,L1),(k2,L2)])
        best2.append((pr2, IND[k1][:10], L1, round(b[0],4), IND[k2][:10], L2, round(b[1],4), n))
    best2.sort(reverse=True)
    print(f, 'single:', [(round(a,3),b_,c,round(dd,4),n) for a,b_,c,dd,n,_ in top[:4]])
    print('   pair:', [(round(x[0],3),)+x[1:] for x in best2[:3]])
