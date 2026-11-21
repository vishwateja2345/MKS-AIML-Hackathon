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
T = len(months); idx = np.arange(T); mon = np.array([int(x[5:]) for x in months])
COVID = (months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12')
fam = sku.index.str[:3].values
Y = np.log(sku.values.T.clip(1))
def proj_resid(A, Z):
    b = np.linalg.lstsq(Z, A, rcond=None)[0]; return A - Z@b
res = {}
for ind in IND:
    v = mac[ind]
    for L in range(13):
        x = np.array([v.get(U.idx_to_ym(i-L), np.nan) if i-L>=0 else np.nan for i in idx])
        s = ~COVID & ~np.isnan(x)
        Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]])
        ry = proj_resid(Y[s], Z); rx = proj_resid(x[s][:,None], Z)[:,0]
        res[(ind,L)] = (ry*rx[:,None]).sum(0)/np.sqrt((ry**2).sum(0)*(rx**2).sum())
R = pd.DataFrame(res, index=sku.index)
mx = R.abs().max(axis=1)
print('max|corr| per SKU quantiles', mx.quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
# null: permute? use random walk-ish surrogate: shuffle years? simple: use a fake indicator = shuffled-blocks
rng = np.random.default_rng(0)
nulls=[]
for k in range(20):
    # circular shift of macro by random offset of 24..60 months keeps autocorrelation
    off = rng.integers(24, 60)
    rr = []
    for ind in IND:
        v = mac[ind].values[:T]
        vs = np.roll(v, off)
        for L in range(13):
            x = np.r_[np.full(L, np.nan), vs[:T-L]]
            s = ~COVID & ~np.isnan(x)
            Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]])
            ry = proj_resid(Y[s], Z); rx = proj_resid(x[s][:,None], Z)[:,0]
            rr.append((ry*rx[:,None]).sum(0)/np.sqrt((ry**2).sum(0)*(rx**2).sum()))
    nulls.append(np.abs(np.array(rr)).max(axis=0))
nulls = np.array(nulls)
print('null max|corr| quantiles', np.quantile(nulls, [.1,.25,.5,.75,.9]).round(2))
# By family: share of SKUs whose best is the family's best indicator
for f in sorted(set(fam)):
    sub = R[fam==f]
    print(f, 'median max', round(mx[fam==f].median(),2), ' mean corr top:', sub.mean().abs().sort_values(ascending=False).head(3).round(2).to_dict())
