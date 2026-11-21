import pandas as pd, numpy as np, sys
pd.set_option('display.width',300); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date')
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='Demand_Unconstrained', aggfunc='first')
months = list(piv.columns)
cov = piv.notna().mean(axis=1)
full = piv[cov>=0.95]
app = m.set_index('SKU_ID').Powertrain_Application
which = sys.argv[1] if len(sys.argv)>1 else 'all'
if which=='uni': full = full[app.reindex(full.index.get_level_values(0)).values=='Universal']
fi = full.T.interpolate(limit_direction='both').T
# cap one-offs: > 5x centred 13-month median of nonzero
nz = fi.where(fi>0)
med = nz.T.rolling(13, center=True, min_periods=4).median().T
cap = fi > 5*med
print('capped', int(cap.sum().sum()))
fi = fi.where(~cap, med)
fam = full.index.get_level_values(0).str[:3]
tot = pd.DataFrame({f: fi[fam==f].sum() for f in sorted(set(fam))})
tot['ALL'] = tot.sum(axis=1)
idx = np.arange(len(months)); mon = np.array([int(x[5:]) for x in months])
COVID = (np.array(months)>='2020-02')&(np.array(months)<='2020-09')
CHIP = (np.array(months)>='2021-03')&(np.array(months)<='2022-12')
def resid(v, X):
    b = np.linalg.lstsq(X, v, rcond=None)[0]; return v - X@b
def pcorr(fcode, ind, L, lo, hi, excl_ind_covid=True):
    y = np.log(tot[fcode].values)
    xs = mac[ind].reindex([U.idx_to_ym(i-L) if i-L>=0 else None for i in idx]).values if False else None
    xi = idx - L
    x = np.array([mac[ind].get(U.idx_to_ym(j), np.nan) if j>=0 else np.nan for j in xi])
    ok = (np.array(months)>=lo)&(np.array(months)<=hi)&~COVID&~np.isnan(x)
    if fcode=='ELA': ok &= ~CHIP
    if excl_ind_covid:
        xm = np.array([U.idx_to_ym(j) if j>=0 else '0000' for j in xi])
        ok &= ~((xm>='2020-02')&(xm<='2020-09'))
    n = ok.sum()
    if n < 15: return np.nan, n
    M = (mon[ok][:,None]==np.arange(1,13)[None,:]).astype(float)
    X = np.column_stack([M, idx[ok]])
    ey = resid(y[ok], X); ex = resid(x[ok], X)
    return float(np.corrcoef(ey, ex)[0,1]), int(n)
ex = len(sys.argv)>2 and sys.argv[2]=='noex'
for per,(lo,hi) in {'all':('2019-01','2026-10'),'early':('2019-01','2022-12'),'late':('2023-01','2026-10')}.items():
    print('=====', per, 'excl ind covid' if not ex else 'no ind excl')
    rows=[]
    for f in tot.columns:
        for ind in IND:
            cs = [pcorr(f, ind, L, lo, hi, not ex)[0] for L in range(13)]
            rows.append([f, ind[:12]] + [round(c,2) if c==c else np.nan for c in cs])
    df = pd.DataFrame(rows, columns=['F','Ind']+list(range(13)))
    print(df.to_string(index=False))
