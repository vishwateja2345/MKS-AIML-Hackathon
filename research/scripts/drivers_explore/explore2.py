import pandas as pd, numpy as np, sys
pd.set_option('display.width',300); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date')
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
dem = d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level)
d = d.assign(dem=dem)
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='dem', aggfunc='first')
months = np.array(piv.columns)
full = piv[piv.notna().mean(axis=1)>=0.95]
fi = full.T.interpolate(limit_direction='both').T
sku = fi.groupby(level=0).sum()
print('skus', len(sku))
T = len(months); idx = np.arange(T); mon = np.array([int(x[5:]) for x in months])
COVID = (months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12')
ok = ~COVID
Y = np.log(sku.values.T.clip(1))  # T x S
fam = sku.index.str[:3].values
def proj_resid(A, Z):
    b = np.linalg.lstsq(Z, A, rcond=None)[0]; return A - Z@b
res = {}
for ind in IND:
    v = mac[ind]
    for L in range(13):
        x = np.array([v.get(U.idx_to_ym(i-L), np.nan) if i-L>=0 else np.nan for i in idx])
        s = ok & ~np.isnan(x)
        Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]])
        ry = proj_resid(Y[s], Z); rx = proj_resid(x[s][:,None], Z)[:,0]
        c = (ry*rx[:,None]).sum(0)/np.sqrt((ry**2).sum(0)*(rx**2).sum())
        res[(ind,L)] = c
R = pd.DataFrame(res, index=sku.index)  # S x (ind,L)
absR = R.abs()
best = absR.idxmax(axis=1)
bi = pd.DataFrame({'fam':fam, 'ind':[b[0][:12] for b in best], 'L':[b[1] for b in best], 'corr':[R.loc[s,b] for s,b in zip(R.index,best)]}, index=sku.index)
print(pd.crosstab(bi.fam, bi.ind))
for f in sorted(set(fam)):
    sb = bi[bi.fam==f]
    print(f, sb.groupby('ind').L.apply(lambda s: s.value_counts().sort_index().to_dict()).to_dict())
print(bi.corr.abs().describe())
# best within each family-agg of corr means
M = R.groupby(fam).mean()
for f in M.index:
    s = M.loc[f]
    top = s.abs().sort_values(ascending=False).head(5)
    print(f, [(k[0][:10],k[1],round(s[k],2)) for k in top.index])
