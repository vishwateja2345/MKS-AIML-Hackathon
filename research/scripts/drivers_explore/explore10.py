import pandas as pd, numpy as np, sys, itertools, time
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300)
from celeris import data as D, utils as U
t0=time.time()
d = D.load_demand(); m = D.load_master(); mac = D.load_macro().set_index('Date'); sp = D.load_series_profile()
IND = ['ISM_Manufacturing_PMI','Auto_Production_YoY_Pct','Vehicle_Inventory_Days','Raw_Material_Cost_Index','New_Vehicle_Orders_Index','Industrial_Util_Rate_Pct','Fuel_Price_Index','EV_Adoption_Index']
d = d[d.Region!='Middle East & Africa']
d = d.assign(dem=d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level))
piv = d.pivot_table(index=['SKU_ID','Region'], columns='Date', values='dem', aggfunc='first')
months = np.array(piv.columns); T=len(months); idx=np.arange(T); mon=np.array([int(x[5:]) for x in months])
spx = sp.set_index(['SKU_ID','Region']).reindex(piv.index)
ok = (piv.notna().mean(axis=1)>=0.97).values & (spx.Zero_Share.values<0.05) & (spx.Customer_Switches.values==0) & ~spx.Lost_Account.values.astype(bool)
P = piv[ok].T.interpolate(limit_direction='both').T
ch = d.groupby(['SKU_ID','Region']).Sales_Channel.first().reindex(P.index)
print('series', len(P))
COVID=(months>='2020-02')&(months<='2020-09'); CHIP=(months>='2021-03')&(months<='2022-12'); PRE=(months>='2022-11')&(months<='2023-02')
MX = mac[IND].values
Y = np.log(P.values.T.clip(1))
fam = P.index.get_level_values(0).str[:3].values
isela = fam=='ELA'
R = {}
for k,ind in enumerate(IND):
    for L in range(0,7):
        xi = idx-L; x = np.full(T,np.nan); okx = xi>=0; x[okx]=MX[xi[okx],k]
        xc = np.zeros(T,bool); xc[okx]=(months[xi[okx]]>='2020-02')&(months[xi[okx]]<='2020-09')
        for grp, sel in [('non', ~isela), ('ela', isela)]:
            s = ~COVID&~PRE&~np.isnan(x)&~xc
            if grp=='ela': s &= ~CHIP
            Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]])
            Pm = np.eye(s.sum()) - Z@np.linalg.pinv(Z)
            ry = Pm@Y[s][:,sel]; rx = Pm@x[s]
            c = (ry*rx[:,None]).sum(0)/np.sqrt((ry**2).sum(0)*(rx@rx))
            R.setdefault((ind,L), np.full(len(P),np.nan))[sel] = c
Rdf = pd.DataFrame(R, index=P.index)
bi = Rdf.abs().idxmax(axis=1)
res = pd.DataFrame({'fam':fam, 'ch':ch.values, 'ind':[b[0] for b in bi], 'L':[b[1] for b in bi], 'r':[Rdf.loc[i,b] for i,b in zip(Rdf.index,bi)]}, index=P.index)
res['sku'] = res.index.get_level_values(0)
# agreement across regions within SKU
g = res.groupby('sku')
pairs_same=[]; 
for s, gg in g:
    if len(gg)<2: continue
    inds = gg.ind.values
    for a,b in itertools.combinations(range(len(inds)),2): pairs_same.append(inds[a]==inds[b])
print('same-SKU agreement of best indicator:', round(np.mean(pairs_same),3), len(pairs_same))
# baseline: same family & channel, different SKU
rng = np.random.default_rng(0); base=[]
arr = res.reset_index(drop=True)
for _ in range(20000):
    i = rng.integers(len(arr)); cand = arr[(arr.fam==arr.fam[i])&(arr.ch==arr.ch[i])&(arr.sku!=arr.sku[i])]
    if len(cand)==0: continue
    j = cand.index[rng.integers(len(cand))]; base.append(arr.ind[i]==arr.ind[j])
print('same fam+channel, diff SKU agreement:', round(np.mean(base),3))
# channel constant per SKU?
print('channels per SKU:', d.groupby('SKU_ID').Sales_Channel.nunique().value_counts().to_dict())
print(pd.crosstab([res.fam,res.ch], res.ind.str[:10]))
# correlation of the full corr profile between regions of same SKU vs. different SKU same fam/channel
V = Rdf.values
V = (V - V.mean(1,keepdims=True))/V.std(1,keepdims=True)
same=[]; diff=[]
skus = res.sku.values
for s in np.unique(skus):
    ii = np.where(skus==s)[0]
    for a,b in itertools.combinations(ii,2): same.append((V[a]*V[b]).mean())
for _ in range(5000):
    a,b = rng.integers(len(V),size=2)
    if skus[a]!=skus[b] and fam[a]==fam[b] and res.ch.values[a]==res.ch.values[b]: diff.append((V[a]*V[b]).mean())
print('profile corr same SKU: %.3f   diff SKU same fam+ch: %.3f' % (np.mean(same), np.mean(diff)))
print('time', time.time()-t0)
