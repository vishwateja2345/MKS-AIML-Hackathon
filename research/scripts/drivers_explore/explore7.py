import pandas as pd, numpy as np, sys
pd.set_option('display.width',300); pd.set_option('display.max_columns',60); pd.set_option('display.max_rows',300); pd.set_option('display.max_colwidth',40)
from celeris import data as D, utils as U
d = D.load_demand(); ev = D.load_events(); em = D.load_event_months()
d = d.assign(mi=U.ym_to_idx(d.Date).values)
d['dem'] = d.Demand_Unconstrained.where(d.Spike_Type.eq(''), d.Level) if 'Spike_Type' in d else d.Demand_Unconstrained
P = d.pivot_table(index=['SKU_ID','Region'], columns='mi', values='dem', aggfunc='first')
T = 94
P = P.reindex(columns=range(T))
A = P.values
prev = np.full_like(A, np.nan); prev[:,12:] = A[:,:-12]
nxt = np.full_like(A, np.nan); nxt[:,:-12] = A[:,12:]
E1 = np.nanmean(np.stack([prev,nxt]),axis=0)
# centred 13-month mean
S = pd.DataFrame(A).T.rolling(13, center=True, min_periods=7).mean().T.values
keys = P.index.to_frame(index=False)
attrs = d.groupby(['SKU_ID','Region']).agg(cust=('Customer_Name','last'), ch=('Sales_Channel','first'), fam=('Product_Family','first')).reindex(P.index)
# customer by month
CU = d.pivot_table(index=['SKU_ID','Region'], columns='mi', values='Customer_Name', aggfunc='first').reindex(index=P.index, columns=range(T))
def scope_mask(e):
    st = e.Scope_Type
    if st=='Global': return np.ones((len(P),T),bool)
    if st=='Region': return np.repeat((keys.Region==e.Scope_Value).values[:,None],T,1)
    if st=='Product_Family': return np.repeat((attrs.fam==e.Scope_Value).values[:,None],T,1)
    if st=='Channel': return np.repeat((attrs.ch==e.Scope_Value).values[:,None],T,1)
    if st=='Customer':
        return (CU.values==e.Scope_Customer) & (keys.Region==e.Scope_Region).values[:,None]
def ratio(mask, cols, base):
    sel = np.zeros((len(P),T),bool); sel[:,cols] = True; sel &= mask
    v = A[sel]; b = base[sel]; ok = ~np.isnan(v)&~np.isnan(b)
    return v[ok].sum()/b[ok].sum() if ok.any() else np.nan, ok.sum(), (v[ok]==0).mean() if ok.any() else np.nan
rows=[]
for e in ev.itertuples():
    if e.Start_Month > '2026-10': continue
    em_ = em[em.Event_ID==e.Event_ID]
    cols = [U.ym_to_idx(x) for x in em_.Date if x<='2026-10']
    m = scope_mask(e)
    r1,n1,z1 = ratio(m, cols, E1); r2,n2,z2 = ratio(m, cols, S)
    nm = [max(cols)+1] if max(cols)+1 < T else []
    rn1 = ratio(m, nm, E1)[0] if nm else np.nan; rn2 = ratio(m, nm, S)[0] if nm else np.nan
    pm = [min(cols)-1]
    rp1 = ratio(m, pm, E1)[0]; 
    per = ';'.join(f"{U.idx_to_ym(c)}:{ratio(m,[c],E1)[0]:.2f}" for c in cols[:6])
    rows.append([e.Event_ID, e.Event_Type, e.Scope_Value[:22], e.Start_Month, e.End_Month, e.Description[:35], n1, round(r1,3), round(r2,3), round(z1,3), round(rp1,3), round(rn1,3), round(rn2,3), per])
df = pd.DataFrame(rows, columns=['ID','Type','Scope','Start','End','Desc','N','R_pm12','R_cma','Z','Prev','Next_pm12','Next_cma','monthly'])
print(df.to_string(index=False))
