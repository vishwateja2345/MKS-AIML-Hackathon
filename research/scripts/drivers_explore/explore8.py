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
MX = mac[IND].values[:T]  # only history part for surrogates
NM = len(mac)
MXF = mac[IND].values
def lagx(col, L):
    xi = idx-L; x = np.full(T, np.nan); ok = xi>=0; x[ok] = col[xi[ok]]
    c = np.zeros(T,bool); c[ok] = (months[xi[ok]]>='2020-02')&(months[xi[ok]]<='2020-09'); return x, c
def sample(f, L, lo, hi, x):
    s = (months>=lo)&(months<=hi)&~COVID&~PRE&~np.isnan(x)
    _, c = lagx(np.zeros(T), L); s &= ~c
    if f=='ELA': s &= ~CHIP
    return s
def partial(y, X, s):
    Z = np.column_stack([(mon[s][:,None]==np.arange(1,13)[None,:]).astype(float), idx[s]])
    P = np.eye(s.sum()) - Z@np.linalg.pinv(Z)
    ry = P@y[s]; RX = P@X[s]
    return (ry@RX)/np.sqrt((ry@ry)*(RX*RX).sum(0))
# (1) differenced version: dy = diff of deseasonalised log demand ; dx = diff indicator
def diffcorr(f, k, L, lo, hi):
    y = np.log(tot[f].values)
    x,_ = lagx(MXF[:,k], L)
    dy = np.r_[np.nan, np.diff(y)]; dx = np.r_[np.nan, np.diff(x)]
    s = sample(f, L, lo, hi, x) & ~np.isnan(dx) & ~np.isnan(dy)
    # previous month must also be in sample (avoid differencing across excluded months)
    s[1:] &= sample(f, L, lo, hi, x)[:-1]; s[0]=False
    Z = (mon[s][:,None]==np.arange(1,13)[None,:]).astype(float)
    P = np.eye(s.sum()) - Z@np.linalg.pinv(Z)
    a = P@dy[s]; b = P@dx[s]
    return a@b/np.sqrt((a@a)*(b@b)), s.sum()
print('== differenced cross-correlation (all period)')
for f in tot.columns:
    out=[]
    for k,ind in enumerate(IND):
        cs = [diffcorr(f,k,L,'2019-01','2026-10')[0] for L in range(13)]
        out.append((ind[:10], np.round(cs,2)))
    best = sorted(out, key=lambda r: -np.nanmax(np.abs(r[1])))[:3]
    for ind, cs in best: print(f, ind, int(np.nanargmax(np.abs(cs))), cs)
# (2) phase randomised surrogate null for level partial corr
rng = np.random.default_rng(42)
def surrogates(v, n):
    v = v - v.mean(); Fv = np.fft.rfft(v)
    ph = rng.uniform(0, 2*np.pi, (n, len(Fv))); ph[:,0]=0
    if len(v)%2==0: ph[:,-1]=0
    return np.fft.irfft(np.abs(Fv)[None,:]*np.exp(1j*ph), n=len(v), axis=1)
NS=200
print('== null max|corr| over lags (95th pct) vs observed, all period')
for k,ind in enumerate(IND):
    v = MXF[:T+0,k]  # history months only
    # detrend before surrogate (trend added back)
    tt = np.arange(len(v)); b = np.polyfit(tt, v, 1); res = v - np.polyval(b, tt)
    S = surrogates(res, NS) + np.polyval(b, tt)[None,:]
    for f in tot.columns:
        y = np.log(tot[f].values)
        obs=[]; nul=[]
        for L in range(13):
            x,_ = lagx(MXF[:,k], L)
            s = sample(f, L, '2019-01','2026-10', x)
            XS = np.full((T, NS), np.nan)
            for j in range(NS):
                xx,_ = lagx(S[j], L); XS[:,j]=xx
            s2 = s & ~np.isnan(XS).any(1)
            obs.append(partial(y, x[:,None], s2)[0]); nul.append(partial(y, XS, s2))
        obs=np.array(obs); nul=np.array(nul)
        mx = np.abs(obs).max(); nmx = np.abs(nul).max(0)
        p = (nmx>=mx).mean()
        if f in ('HYD','ELA','PTC','BSS','CSS','THM','PMP','ALL') and (mx>0.5):
            print(f, ind[:10], 'L', int(np.abs(obs).argmax()), 'obs %.2f'%obs[np.abs(obs).argmax()], 'null95 %.2f'%np.quantile(nmx,.95), 'p=%.3f'%p)
print('time', time.time()-t0)
