"""Monthly unconstrained demand, modeled as a contract calendar times order size.

Public API: predict(history, future, master, macro, events, origin). No disk I/O,
no future demand fields, and no cross-call state. Future macro values are the
supplied planning scenario, not inferred from future sales. All levels are units.
"""
from __future__ import annotations

import calendar
import re
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtri
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


_KEYS = ['SKU_ID', 'Region']
_DRIVERS = ['ISM_Manufacturing_PMI', 'Auto_Production_YoY_Pct',
            'Vehicle_Inventory_Days', 'Raw_Material_Cost_Index',
            'New_Vehicle_Orders_Index', 'Industrial_Util_Rate_Pct',
            'Fuel_Price_Index', 'EV_Adoption_Index']
_RESULT = ['Prediction', 'ML', 'Structural', 'Scale', 'Cadence',
           'Order_Probability', 'Cold_Start', 'Event_Factor']


def _field(df, name, default=''):
    if name in df:
        return df[name]
    return pd.Series(default, index=df.index)


def _month_one(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    m = re.match(r'^(\d{4})[-/](\d{1,2})(?:\D|$)', s)
    if m and 1 <= int(m[2]) <= 12 and 1000 <= int(m[1]) <= 3000:
        return (int(m[1]) - 1970) * 12 + int(m[2]) - 1
    try:
        p = pd.Period(s, freq='M')
        return p.ordinal if 1000 <= p.year <= 3000 else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def _months(s):
    codes, unique = pd.factorize(s, use_na_sentinel=True)
    table = np.array([_month_one(v) for v in unique] + [np.nan])
    return table[codes]


def _med(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _codes(*cols):
    if len(cols) == 1:
        return pd.factorize(cols[0], sort=True)[0]
    return pd.factorize(pd.MultiIndex.from_arrays(cols), sort=True)[0]


def _loc(a, w=1., init=None, clip=.42):
    """Huberized log location; a true missing observation contributes no weight."""
    ok = np.isfinite(a)
    w = ok * w
    n = w.sum(axis=1)
    x = np.where(ok, a, 0.)
    m = _med(a, 1) if init is None else init
    m = np.nan_to_num(m)
    for _ in range(3):
        m = m + (w * np.clip(x - m[:, None], -clip, clip)).sum(1) / np.maximum(n, 1e-8)
    return np.where(n > 0, m, np.nan), n


def _group_mean(v, g, w, n=None):
    n = int(g.max())+1 if n is None else n
    ok = np.isfinite(v) & (w > 0)
    z = np.bincount(g[ok], w[ok], minlength=n)
    out = np.bincount(g[ok], v[ok]*w[ok], minlength=n) / np.maximum(z, 1e-12)
    return out, z


def _factor_labels(history, future, h_key, f_key, ht, ft, K, T, name):
    h = _field(history, name).fillna('').astype(str).to_numpy()
    f = _field(future, name).fillna('').astype(str).to_numpy()
    u = np.unique(np.concatenate((h, f, [''])))
    out = np.full((K, T), -1, np.int32)
    hc = np.searchsorted(u, h); fc = np.searchsorted(u, f)
    out[h_key[h != ''], ht[h != '']] = hc[h != '']
    out[f_key[f != ''], ft[f != '']] = fc[f != '']
    # Carry metadata, never demand. Leading unknown labels stay unknown.
    j = np.maximum.accumulate(np.where(out >= 0, np.arange(T), -1), axis=1)
    out = np.where(j >= 0, np.take_along_axis(out, np.maximum(j, 0), axis=1), np.searchsorted(u, ''))
    return out.astype(np.int32), u


def _prepare(history, future, master, origin):
    origin_n = _month_one(origin)
    if not np.isfinite(origin_n):
        raise ValueError('origin must identify the last observed month')
    o = int(origin_n)
    ht0 = _months(_field(history, 'Date'))
    # The 15-year cap limits stale contracts and bounds memory for malformed input.
    take = np.isfinite(ht0) & (ht0 <= o) & (ht0 >= o-179)
    h = history.loc[take].copy(deep=False); ht0 = ht0[take].astype(int)
    ft0 = _months(_field(future, 'Date'))
    # Missing/non-forward dates get the first-step estimate, not a historical fit.
    ft0 = np.where(np.isfinite(ft0) & (ft0 > o) & (ft0 <= o+180), ft0, o+1).astype(int)
    start = int(ht0.min()) if ht0.size else o
    axis = np.arange(start, ft0.max()+1); H = o-start+1
    def keys(df):
        return pd.DataFrame({c: _field(df, c).fillna('').astype(str).to_numpy() for c in _KEYS})
    hk, fk = keys(h), keys(future)
    kd = pd.concat((hk, fk), ignore_index=True).drop_duplicates().sort_values(_KEYS).reset_index(drop=True)
    ki = pd.MultiIndex.from_frame(kd); K, T = len(kd), len(axis)
    hi = ki.get_indexer(pd.MultiIndex.from_frame(hk)); fi = ki.get_indexer(pd.MultiIndex.from_frame(fk))
    ht, ft = ht0-start, ft0-start
    y = np.full((K, H), np.nan)
    vals = pd.to_numeric(_field(h, 'Demand', np.nan), errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    y[hi, ht] = np.where((vals >= 0) & np.isfinite(vals), vals, np.nan)
    mm = master.drop_duplicates('SKU_ID', keep='last').set_index('SKU_ID') if 'SKU_ID' in master else pd.DataFrame()
    for c in ['Product_Family', 'Powertrain_Application', 'Size_Class', 'Launch_Date', 'EOL_Date', 'Replaces_SKU']:
        ma = kd.SKU_ID.map(mm[c]) if c in mm else pd.Series(np.nan, index=kd.index)
        if c == 'Product_Family':
            fb = pd.concat((hk.assign(_v=_field(h, c).to_numpy()), fk.assign(_v=_field(future, c).to_numpy())))
            fb = fb[fb._v.notna() & (fb._v != '')].drop_duplicates(_KEYS, keep='last').set_index(_KEYS)._v
            ma = ma.where(ma.notna(), pd.Series(fb.reindex(ki).to_numpy(), index=kd.index))
        kd[c] = ma.fillna('').astype(str)
    cu, cun = _factor_labels(h, future, hi, fi, ht, ft, K, T, 'Customer_Name')
    ch, chn = _factor_labels(h, future, hi, fi, ht, ft, K, T, 'Sales_Channel')
    known = cun[cu[:, :H]] != ''
    sw = np.zeros((K,H), bool)
    sw[:, 1:] = (cu[:,1:H] != cu[:,:H-1]) & known[:,1:] & known[:,:-1]
    return kd, axis, H, y, cu, cun, ch, chn, sw, fi, ft


def _patterns(y, month, switches):
    """Sticky hidden contract schedule; Viterbi history and filtered final state.

    A rare positive in an otherwise empty phase may be a carried shipment.
    Missing labels never supply evidence for either a sale or a no-order month.
    """
    K, H = y.shape; m = np.arange(12)
    bank = [np.ones(12, bool), np.zeros(12, bool)]
    for period in (2, 3, 4, 6, 12):
        for pos in range(period):
            z = m % period == pos
            bank.extend([z, ~z])
    ones = np.array([(y[:, month == j] > 0).sum(1) for j in m]).T
    zeros = np.array([(y[:, month == j] == 0).sum(1) for j in m]).T
    # Add repeated bespoke calendars only when observed across independent keys.
    counts = ones+zeros; reliable = (counts >= 2).sum(1) >= 11
    if reliable.any():
        rough = np.where(counts[reliable] > 0, ones[reliable] > zeros[reliable], True)
        u, n = np.unique(rough, axis=0, return_counts=True)
        for j in np.argsort(-n)[:28]:
            if n[j] >= max(3, reliable.sum()*.002):
                bank.append(u[j])
    # Deterministic tie-break: the all-monthly model is first.
    _, first = np.unique(np.asarray(bank), axis=0, return_index=True)
    masks = np.asarray(bank)[np.sort(first)]; M = len(masks)
    err = ones @ (~masks).T + zeros @ masks.T
    base = np.full(M, .15); base[0] = 12.; base[1] = .10
    base[masks.sum(1) == 11] = .7
    best = (err - .25*np.log(base)[None,:]).argmin(1)
    prior = base + np.bincount(best[(counts.sum(1) >= 12)], minlength=M)
    prior[1] = max(.30, min(prior[1], prior.sum()*.012)); prior /= prior.sum()
    lp = np.log(prior).astype('float32'); prob = np.broadcast_to(prior,(K,M)).copy()
    score = np.broadcast_to(lp, (K,M)).copy(); reset = np.zeros((H,K,M), bool)
    prev = np.zeros((H,K), np.int16); rows = np.arange(K)
    posmed = np.nan_to_num(_med(np.where(y>0, y, np.nan),1), nan=1.)
    for t in range(H):
        mask = masks[:, month[t]][None, :]; yt = y[:,t,None]
        hit = np.clip(np.nan_to_num(yt)/np.maximum(posmed[:,None], .5)/.32, .12, 1.)
        # An ambiguous tiny positive weakly favors a scheduled order.
        em = np.where(yt > 0, np.where(mask, .985, np.exp(-3.9*hit)),
                      np.where(yt == 0, np.where(mask, .022, .985), 1.)).astype('float32')
        hazard = np.where(switches[:, t], .26, .0022).astype('float32')[:,None]
        prob = ((1-hazard)*prob + hazard*prior)*em
        prob /= np.maximum(prob.sum(1,keepdims=True), 1e-100)
        if t:
            prev[t] = score.argmax(1)
            jumps = score[rows,prev[t],None] + np.log(hazard) + lp
            stay = score + np.log1p(-hazard)
            reset[t] = jumps > stay
            score = np.maximum(stay, jumps)
        score += np.log(em); score -= score.max(1,keepdims=True)
    path = np.zeros((K,H),np.int16); path[:,-1] = score.argmax(1)
    for t in range(H-1,0,-1):
        state = path[:,t]
        path[:,t-1] = np.where(reset[t,rows,state], prev[t], state)
    gap = np.ones((M,12))
    for j, mask in enumerate(masks):
        if mask.any():
            for k in range(12):
                gap[j,k] = next(s for s in range(1,13) if mask[(k-s)%12])
    on = masks[path, month]; hg = gap[path, month]
    return masks, gap, path, on, hg, prob, prior


def _customer_impacts(kd, axis, H, y, on, hg, cu, cun, events):
    """Shrink event-vs-peer log contrasts using only observations up to origin."""
    log_rate = np.where(on & np.isfinite(y), np.log(np.maximum(y/hg,.25)), np.nan)
    regs = kd.Region.str.strip().str.casefold().to_numpy(); cust = np.array([x.strip().casefold() for x in cun])
    impacts, eligible = {}, []
    for i, ev in enumerate(events.to_dict('records')):
        if str(ev.get('Scope_Type','')).casefold() != 'customer': continue
        txt = str(ev.get('Description','')).casefold(); vals = str(ev.get('Scope_Value','')).casefold().split('|')
        c = vals[0].strip(); in_reg = regs==vals[1].strip() if len(vals)>1 else np.ones(len(kd),bool)
        if 'strike' in txt or 'shutdown' in txt or 'stoppage' in txt: kind, assumption = 'stop', .30
        elif 'capacity increase' in txt or 'second' in txt: kind, assumption = 'expand', 1.25
        else: continue
        s = _month_one(ev.get('Start_Date')); e = _month_one(ev.get('End_Date'))
        e = e if np.isfinite(e) else axis[H-1]; t = axis[:H]
        before = (t<s)&(t>=s-15); active = (t>=s)&(t<=e); deltas = []
        if before.any() and active.any():
            b = log_rate[:,before]; base = _med(b,1); base[np.isfinite(b).sum(1)<3] = np.nan
            for j in np.flatnonzero(active):
                scope = cust[cu[:,j]] == c; r = log_rate[:,j]-base
                ctl = r[in_reg & ~scope & np.isfinite(r)]; treated = r[in_reg & scope & np.isfinite(r)]
                if len(ctl)>=8 and len(treated): deltas.extend((treated-np.median(ctl)).tolist())
        if deltas:
            lo,hi = (.06,.85) if kind=='stop' else (.85,2.)
            estimate = np.clip(np.median(deltas),np.log(lo),np.log(hi)); n = min(len(deltas),180)
            impacts[i] = np.exp((n*estimate+15*np.log(assumption))/(n+15))
            if len(deltas)>=10: eligible.append((kind,impacts[i],n))
        else: impacts[i] = assumption
    for i, ev in enumerate(events.to_dict('records')):
        if i not in impacts or _month_one(ev.get('Start_Date'))<=axis[H-1]: continue
        d = str(ev.get('Description','')).casefold()
        if not ('shutdown' in d or 'stoppage' in d or 'strike' in d): continue
        peers = [(v,w) for kind,v,w in eligible if kind=='stop']
        if peers:
            x,w = np.asarray(peers).T
            impacts[i] = np.exp(.60*np.average(np.log(x),weights=w)+.40*np.log(impacts[i]))
    return impacts


def _event_offsets(kd, axis, cu, cun, ch, chn, events, impacts):
    """Demand shocks only. ERP, supply, freight and publicity are not demand.

    Event magnitudes are planning assumptions: a planned customer stoppage is
    not an assertion of zero orders or of observed future shutdown severity.
    """
    K, T = cu.shape; out = np.ones((K,T)); entry = np.full((K,T),1.)
    reg = kd.Region.str.casefold().to_numpy(); fam = kd.Product_Family.str.casefold().to_numpy()
    customers = np.array([x.casefold() for x in cun]); channels = np.array([x.casefold() for x in chn]); rows = np.arange(K)
    for i, ev in enumerate(events.to_dict('records')):
        s = _month_one(ev.get('Start_Date', '')); e = _month_one(ev.get('End_Date', ''))
        if not np.isfinite(s): continue
        typ = str(ev.get('Event_Type','')).casefold(); d = str(ev.get('Description','')).casefold()
        sc = str(ev.get('Scope_Type','')).strip().casefold(); val = str(ev.get('Scope_Value','')).strip().casefold()
        a,b = (v.strip() for v in (val+'|').split('|')[:2]); segment = axis >= s
        if typ == 'market entry':
            if sc == 'region':
                # Early market entry is a gradual ramp, not a second product launch.
                dt = np.maximum(axis-s+1,0)
                entry[reg == a] *= np.where(axis < s, 0., 1-np.exp(-dt/6.))
            continue
        if np.isfinite(e): segment &= axis <= e
        elif 'permanent' not in d and 'capacity' not in d: segment &= axis == s
        mult = None; by_days = None
        if typ == 'holiday':
            if 'lunar' in d: mult, by_days = .70, 10.
            elif 'ramadan' in d: mult, by_days = .76, 30.
            elif 'summer plant shutdown' in d: mult = .66
            elif 'summer retool' in d: mult = .81
        elif typ == 'disruption' and ('lockdown' in d or 'plant closure' in d): mult = .61
        elif typ == 'customer event':
            mult = impacts.get(i)
        elif typ == 'announcement' and 'price' in d:
            # The announced large hike was pulled forward by stocking channels.
            interested = np.isin(channels, ['aftermarket','tier-1 distributor'])
            for dt, rate in [(1,1.52),(2,.65),(3,.84)]:
                for k in np.flatnonzero(axis == s+dt): out[interested[ch[:,k]],k] *= rate
            continue
        if mult is None: continue
        if sc == 'global': scope = np.ones(K,bool)
        elif sc == 'region': scope = reg == a
        elif sc in ('product_family','product family'): scope = fam == a
        elif sc == 'customer': scope = (reg == b) if b else np.ones(K,bool)
        elif sc == 'channel': scope = np.ones(K,bool)
        else: continue
        ds, de = str(ev.get('Start_Date','')), str(ev.get('End_Date',''))
        for k in np.flatnonzero(segment):
            use = scope
            if sc == 'customer': use = use & (customers[cu[:,k]] == a)
            if sc == 'channel': use = use & (channels[ch[:,k]] == a)
            frac = 1.
            if by_days and len(ds)>=10 and len(de)>=10:
                yr, mo = 1970+int(axis[k])//12, int(axis[k])%12+1
                try:
                    startday = int(ds[8:10]) if axis[k] == s else 1
                    endday = int(de[8:10]) if axis[k] == e else calendar.monthrange(yr,mo)[1]
                    frac = np.clip((endday-startday+1)/by_days,0,1)
                except ValueError: pass
            out[rows[use],k] *= mult**frac
    return out, entry


def _macro_panel(macro, axis, H):
    """Distributed lags: one month, two/three, four/five, and six months."""
    full = np.arange(axis[0]-6, axis[-1]+1); t = _months(_field(macro,'Date'))
    vals = []
    for c in _DRIVERS:
        x = pd.to_numeric(_field(macro,c,np.nan),errors='coerce').to_numpy(dtype=float,na_value=np.nan)
        ok = np.isfinite(t)&np.isfinite(x)
        if not ok.any(): vals.append(np.zeros(len(full))); continue
        source = pd.Series(x[ok], index=t[ok].astype(int)).groupby(level=0).median().sort_index()
        # Impute missing historical measurements without looking into the forecast window.
        train = source[source.index <= axis[H-1]]
        if train.empty: vals.append(np.zeros(len(full))); continue
        def interp(src, idx): return np.interp(idx, src.index.to_numpy(), src.to_numpy())
        hmask = full <= axis[H-1]; arr = np.empty(len(full)); arr[hmask] = interp(train,full[hmask]); arr[~hmask] = interp(source,full[~hmask]); vals.append(arr)
    arr = np.stack(vals,axis=1)
    med = np.median(arr[6:6+H],axis=0); scale = np.percentile(arr[6:6+H],80,axis=0)-np.percentile(arr[6:6+H],20,axis=0)
    scale = np.maximum(scale, np.array([2.,2.,4.,5.,4.,2.,4.,6.])); arr = np.clip((arr-med)/scale,-4,4)
    lag = [arr[6-k:len(arr)-k] for k in range(1,7)]
    X = np.column_stack([lag[0],(lag[1]+lag[2])*.5,(lag[3]+lag[4])*.5,lag[5]])
    ev = .5*(lag[1][:,7]+lag[2][:,7]); X -= X[:H].mean(0)
    return X, ev


def _season(y, reg, month, masks, gaps, path, prob):
    """Learn the partial rebound as well as the paused month itself.

    A contract that skips a July shutdown may order more in August, but not
    necessarily two full months. Its peers identify that adjustment even with
    only a handful of August observations in the particular key.
    """
    K,H = y.shape; mh = month[:H]; mu,_ = _loc(y)
    res = np.clip(y-mu[:,None],-.70,.70); ok = np.isfinite(res)
    ngr = reg.max()+1; g = reg[:,None]*12+mh
    tot = np.bincount(g[ok],res[ok],minlength=ngr*12).reshape(ngr,12)
    cnt = np.bincount(g[ok],minlength=ngr*12).reshape(ngr,12)
    glob = tot.sum(0)/np.maximum(cnt.sum(0),1)
    sea = (tot+16*glob)/(cnt+18); sea = np.clip(sea-sea.mean(1,keepdims=True),-.45,.45)
    freq = masks.sum(1)[:,None]; cls = np.select(
        [(freq==11)&(gaps>=2),(freq==8)&(gaps==1),(freq==8)&(gaps>=2),freq==6,freq==4,(freq<11)&(freq!=8)],
        [1,2,3,4,5,6],default=0).astype(int)
    hc = cls[path,mh]; idx = (reg[:,None]*7+hc)*12+mh
    rem = np.clip(y-mu[:,None]-sea[reg[:,None],mh],-.70,.70)
    tot = np.bincount(idx[ok],rem[ok],minlength=ngr*7*12).reshape(ngr,7,12)
    cnt = np.bincount(idx[ok],minlength=ngr*7*12).reshape(ngr,7,12)
    ct = cnt.sum((0,2)); cmain = tot.sum((0,2))/(ct+20)
    cmonth = (tot.sum(0)+30*cmain[:,None])/(cnt.sum(0)+30)
    rcmain = (tot.sum(2)+25*cmain[None,:])/(cnt.sum(2)+25)
    adj = np.clip((tot+12*cmonth[None,:,:]+12*rcmain[:,:,None])/(cnt+24),-.60,.60)
    hist = sea[reg[:,None],mh]+adj[reg[:,None],hc,mh]
    p = prob@masks; future = np.zeros((K,12)); mm = np.arange(12)
    for k,mask in enumerate(masks):
        future += (prob[:,k,None]*mask)*adj[reg[:,None],cls[k],mm]
    future = sea[reg]+future/np.maximum(p,1e-8)
    # Retain a strongly repeated key-specific month effect; shrink noisy cells.
    rem = y-hist; center,_ = _loc(rem); rem = np.clip(rem-center[:,None],-.70,.70)
    extra = np.zeros((K,12))
    for j in mm:
        r = rem[:,mh==j][:,-6:]; n = np.isfinite(r).sum(1); m = np.nansum(r,axis=1)/np.maximum(n,1)
        extra[:,j] = np.sign(m)*np.maximum(abs(m)-.34/np.sqrt(np.maximum(n,1)),0)*n/(n+6)*(n>=3)
    return np.column_stack((hist+extra[:,mh], (future+extra)[:,month[H:]]))


def _design(kd, axis, H, X, ev):
    fc = _codes(kd.Product_Family); rc = _codes(kd.Region); ac = _codes(kd.Powertrain_Application)
    tuples, ids = np.unique(np.stack([fc,rc,ac],axis=1),axis=0,return_inverse=True); f,r,a = tuples.T
    G, T = len(tuples),len(axis)
    tt = (axis-axis[H-1]).astype(float); tt = np.where(tt>0, 20*(1-np.exp(-np.maximum(tt,0)/20)),tt)/42
    # Booking typically precedes delivery by two to three months. Prefer that
    # lag and shrink ancillary cost/fuel associations. A common EV slope is
    # confounded with time: reserve adoption changes for technology interactions.
    anc = np.array([1.,1.,1.,.35,1.,1.,.35]); lag23 = X[:,8:15]*anc
    macro_x = np.column_stack([.32*X[:,:7]*anc,.75*lag23,.07*X[:,16:23]*anc])
    trend = np.column_stack([.08*tt, ev, np.maximum(ev,0), np.maximum(ev-.65,0)])
    cyc = np.eye(12)[axis%12]; cyc -= cyc[:H].mean(0)
    feats = []
    def block(z, group, strength):
        z = np.asarray(z)*strength
        basis = sparse.csr_matrix((np.ones(G), (np.arange(G),group)),shape=(G,int(group.max())+1))
        feats.append(sparse.kron(basis, sparse.csr_matrix(z),format='csr'))
    # Macro effects are pooled; weaker family/regional interactions shrink to the global slope.
    all_g = np.zeros(G,int)
    block(np.column_stack([macro_x,.08*tt]),all_g,1.)
    block(macro_x, f,.37); block(.75*lag23,r,.11)
    block(trend,a,1.15); block(tt[:,None],f,.28)
    block(cyc, all_g,.9); block(cyc,r,.68); block(cyc,f,.35)
    return ids, sparse.hstack(feats, format='csr')


def _drivers(kd, axis, H, L, X, ev):
    """Robust fixed-effects panel ridge on collapsed group-month sufficient statistics."""
    g, design = _design(kd,axis,H,X,ev); G, T = g.max()+1,len(axis)
    gid = g[:,None]*H+np.arange(H); hrows = np.broadcast_to(np.arange(T)<H,(G,T)).ravel()
    design_h = design[hrows]; ok = np.isfinite(L); gi = gid[ok]
    d = np.zeros((G,T)); m,_ = _loc(L)
    volume = np.exp(np.clip(np.nan_to_num(m,nan=2.),0,7)); seen = np.isfinite(m)
    typical = np.median(volume[seen]) if seen.any() else 1.
    w0 = np.sqrt(np.clip(volume/max(typical,1),.2,5))[:,None] * np.exp((np.arange(H)-H+1)/100)[None,:]
    for _ in range(4):
        mu,_ = _loc(L-d[g,:H],w0)
        yy = L-mu[:,None]; resid = (yy-d[g,:H])[ok]; wt = np.broadcast_to(w0,L.shape)[ok]*np.minimum(1.,.36/np.maximum(np.abs(resid),1e-6))
        cnt = np.bincount(gi,wt,minlength=G*H); tar = np.bincount(gi,wt*yy[ok],minlength=G*H)/np.maximum(cnt,1e-10)
        if not (cnt>0).any(): return np.zeros((len(kd),T))
        fit = Ridge(alpha=12.,fit_intercept=False,solver='lsqr',tol=4e-4,max_iter=100)
        fit.fit(design_h,tar,sample_weight=np.minimum(cnt,110.)/8.)
        d = np.clip(fit.predict(design).reshape(G,T),-2.8,2.8)
    D = d[g]; base,_ = _loc(L-D[:,:H]); rr = np.clip(L-D[:,:H]-base[:,None],-.55,.55)
    # Share a SKU's remaining sensitivity across regions. Estimate only deviations
    # from the pooled slopes, with hard shrinkage for SKUs with short histories.
    sk = _codes(kd.SKU_ID); S = sk.max()+1; idx = sk[:,None]*H+np.arange(H); valid = np.isfinite(rr)
    wt = np.bincount(idx[valid],minlength=S*H).reshape(S,H)
    val = np.bincount(idx[valid],rr[valid],minlength=S*H).reshape(S,H)/np.maximum(wt,1)
    xx = X[:,np.r_[0:7, 8:15, 16:23]]; h = xx[:H]
    sw = wt.sum(1,keepdims=True); hm = wt@h/np.maximum(sw,1); vv = (wt*val).sum(1,keepdims=True)/np.maximum(sw,1)
    h0 = h[None,:,:]-hm[:,None,:]; xw = h0*wt[:,:,None]
    mat = xw.transpose(0,2,1) @ h0 + np.eye(h.shape[1])[None,:,:]*115.
    rhs = (xw.transpose(0,2,1) @ (val-vv)[:,:,None]); beta = np.linalg.solve(mat,rhs)[:,:,0]
    sku_adj = np.clip(beta@xx.T-(beta*hm).sum(1,keepdims=True),-.28,.28)
    return D + sku_adj[sk]


def _analog(kd, mu, n):
    w = np.minimum(n/9,1); use = np.isfinite(mu)&(w>0)
    if not use.any(): return np.zeros(len(kd))
    center = np.median(mu[use]); mu = np.clip(mu,center-3.0,center+3.0)
    pg = _codes(kd.Region,kd.Product_Family); v,c = _group_mean(mu,pg,w)
    peer = ((v*c+center*2)/(c+2))[pg]
    for cols, strength in [(['Region','Product_Family','Powertrain_Application'],4.),
                          (['Product_Family','Size_Class'],4.), (['SKU_ID'],1.6)]:
        g = _codes(*[kd[col] for col in cols]); x,c = _group_mean(mu-peer,g,w)
        peer = peer + (x*c/(c+strength))[g]
    ix = pd.MultiIndex.from_frame(kd[_KEYS]); pi = ix.get_indexer(pd.MultiIndex.from_arrays([kd.Replaces_SKU,kd.Region]))
    valid = (pi >= 0) & (n[np.maximum(pi,0)]>=3) & np.isfinite(mu[np.maximum(pi,0)])
    peer[valid] = .55*mu[pi[valid]]+.45*peer[valid]
    return peer


def _project(kd,L,axis,H,sw,driver=None):
    K,T = len(kd),len(axis); D = np.zeros((K,T)) if driver is None else driver
    r = L-D[:,:H]; age = H-1-np.arange(H); ok = np.isfinite(r); n = ok.sum(1)
    ds = np.where(sw,np.arange(H),-1000).max(1)
    # A new account is a change in evidence, not an automatic loss of demand.
    cw = np.where(np.arange(H)[None,:] < ds[:,None],.30,1.)
    mu,nw = _loc(r,np.exp(-age/(26. if driver is not None else 15.))[None,:]*cw)
    long,_ = _loc(r, np.exp(-age/40)[None,:]*cw); prior = _analog(kd,long,n)
    med = np.where(np.isfinite(mu),mu,prior)
    mu = (med*nw+prior*1.15)/(nw+1.15)
    recent,nr = _loc(r,(age<9)*cw); older,no = _loc(r,((age>=9)&(age<30))*cw)
    diff = np.nan_to_num(recent-older); trust = (nr/(nr+3))*(no/(no+5))
    # Large persistent changes re-anchor the current level; modest moves are damped.
    shift = np.clip((np.abs(diff)-.26)/.34,0,1)*trust
    mu += shift*(np.nan_to_num(recent,nan=0.)-mu)
    grp = _codes(kd.Powertrain_Application); w = trust*np.isfinite(recent)*np.isfinite(older)
    gdiff,gn = _group_mean(np.clip(diff,-.45,.45),grp,w)
    gs = gdiff[grp]*gn[grp]/(gn[grp]+8)
    if driver is None:
        slope = np.clip((.60*gs+.19*diff*trust)/14.5,-.018,.018)
    else:
        slope = np.clip((.20*gs+.13*diff*trust)/14.5,-.010,.010)
    slope *= 1-shift
    # The level estimator is a trailing weighted location, not today's spot rate.
    obs_age = ((ok * np.exp(-age/20)*cw)*age).sum(1)/np.maximum((ok*np.exp(-age/20)*cw).sum(1),1)
    horizon = np.maximum(axis-axis[H-1],0); projected = (mu+slope*np.minimum(obs_age,12))[:,None] + slope[:,None]*(13*(1-np.exp(-horizon/13)))
    return np.exp(np.clip(projected+D,-2.5,15)),n


def _cadence(mask):
    n = int(mask.sum())
    if n == 0: return 'Inactive / lost'
    if n == 12: return 'Monthly'
    if n == 11: return 'Monthly with annual skip'
    if n == 8 and np.array_equal(mask,np.roll(mask,3)): return 'Two of three months'
    if n and 12 % n == 0 and np.array_equal(mask,np.roll(mask,12//n)):
        return {1:'Annual',2:'Semiannual',3:'Every four months',4:'Quarterly',6:'Alternate months'}.get(n,'Periodic')
    return 'Mixed calendar'


def predict(history, future, master, macro, events, origin):
    """Forecast future rows as-of ``origin`` without mutating or sorting the inputs.

    ``ML`` is global distributed-lag panel ridge plus shrunken SKU slopes;
    ``Structural`` uses only local levels, trends, calendar and explicit events.
    ``Prediction`` is a fixed, ML-led blend. ``Scale`` is conditional on ordering
    (also positive off cycle); all three point forecasts target median demand.
    Unknown/non-forward dates use the origin's first forecast month. Cold_Start
    means no measured demand (a measured zero is not a missing observation).
    """
    if future.empty:
        return pd.DataFrame({c:pd.Series(index=future.index,dtype=('object' if c=='Cadence' else 'bool' if c=='Cold_Start' else 'float64')) for c in _RESULT}, index=future.index)
    master = pd.DataFrame() if master is None else master
    macro = pd.DataFrame() if macro is None else macro
    events = pd.DataFrame() if events is None else events
    kd,axis,H,y,cu,cun,ch,chn,sw,fi,ft = _prepare(history,future,master,origin)
    month = axis%12; reg = _codes(kd.Region)
    with threadpool_limits(limits=1):
        masks,gaps,path,on,hg,prob,prior = _patterns(y,month[:H],sw)
        impacts = _customer_impacts(kd,axis,H,y,on,hg,cu,cun,events)
        evt,entry = _event_offsets(kd,axis,cu,cun,ch,chn,events,impacts)
        launch = _months(kd.Launch_Date); eol = _months(kd.EOL_Date)
        age = axis[None,:]-launch[:,None]; remaining = eol[:,None]-axis[None,:]
        live = (~np.isfinite(age)|(age>=0)) & (~np.isfinite(remaining)|(remaining>=0)) & (entry>0)
        ramp = np.where(np.isfinite(age), 1-np.exp(-(np.maximum(age,0)+.85)/5.),1.)
        taper = np.where(np.isfinite(remaining),np.clip(.34+.112*remaining,.34,1.),1.)
        known_effect = ramp*taper*entry*evt
        exposure = np.where(np.isfinite(age[:,:H]),np.minimum(hg,np.maximum(1,age[:,:H]+1)),hg)
        positive = on & live[:,:H] & (y>0); L = np.full_like(y,np.nan)
        den = exposure*known_effect[:,:H]
        L[positive] = np.log(y[positive]/np.maximum(den[positive],.005))
        season = _season(L,reg,month,masks,gaps,path,prob)
        r = L-season[:,:H]; xm, ev = _macro_panel(macro,axis,H)
        structural,n = _project(kd,r,axis,H,sw)
        drivers = _drivers(kd,axis,H,r,xm,ev)
        ml,_ = _project(kd,r,axis,H,sw,drivers)
        # A previously unseen buyer is not evidence that the lost buyer's contract resumes.
        p = prob @ masks; gp = prob @ (masks*gaps)
        gp = np.divide(gp,np.maximum(p,1e-9)); gg = (prob @ (12/np.maximum(masks.sum(1),1)))
        ordprob = p[fi,month[ft]]; gap = gp[fi,month[ft]]
        old = cu[fi,H-1]; new = cu[fi,ft]; changed = (old != new)&(cun[old]!='')&(cun[new]!='')
        if changed.any():
            basep = prior@masks; baseg = prior@(masks*gaps); j = month[ft[changed]]
            w = np.where(prob[fi[changed],1]>.70,.95,.50); a = ordprob[changed]*(1-w); b = basep[j]*w
            gap[changed] = (a*gap[changed]+w*baseg[j])/np.maximum(a+b,1e-9); ordprob[changed]=a+b
        aa = age[fi,ft]; gap = np.where(np.isfinite(aa),np.minimum(gap,np.maximum(1,aa+1)),gap)
        factor = known_effect[fi,ft]*np.exp(season[fi,ft]); enabled = live[fi,ft]
        q = np.clip(1-.5/np.maximum(ordprob,.500001),.0001,.5)
        shift = np.where(ordprob>.5,np.exp(.34*ndtri(q)),0.)
        sm = structural[fi,ft]*factor; mm = ml[fi,ft]*factor
        has_reference = positive.any()
        structural_point = np.where(enabled & has_reference,sm*gap*shift,0.)
        ml_point = np.where(enabled & has_reference,mm*gap*shift,0.)
        pred = .82*ml_point+.18*structural_point
        uncond_gap = np.where(ordprob>.50,np.maximum(gap,1),np.clip(gg[fi],1,6))
        scale = np.maximum(1.,(.82*mm+.18*sm)*uncond_gap)
        names = np.array([_cadence(z) for z in masks],dtype=object)
        states = prob.argmax(1)[fi]; label = names[states]; unseen = ~np.isfinite(y).any(1)[fi]
        label[(n[fi]==0) & ~unseen & (states!=1)] = 'No positive order yet'
        label[unseen] = 'Unobserved / peer prior'
        return pd.DataFrame({'Prediction':pred,'ML':ml_point,'Structural':structural_point,'Scale':scale,
                             'Cadence':label,'Order_Probability':np.where(enabled,ordprob,0.),
                             'Cold_Start':unseen,'Event_Factor':evt[fi,ft]},index=future.index)


def _self_check():
    """Run `python src/model.py` for a deterministic, data-free contract check."""
    months = pd.period_range('2017-01','2024-12',freq='M').astype(str)
    target = pd.period_range('2025-01','2026-07',freq='M').astype(str)
    t = np.arange(len(months)); common = dict(Region='North',Product_Family='Parts',Sales_Channel='OEM')
    series = {'annual':np.where(t%12==6,0,np.where(t%12==7,80,50)),
              'changed':np.where(t<80,40,np.where(t%3==0,120,0)),
              'lost':np.where(t<83,65,0), 'missing':np.where(t%2==0,80,0)}
    h = pd.concat([pd.DataFrame(dict(Date=months,SKU_ID=k,Customer_Name=k,Demand=v,**common))
                   for k,v in series.items()],ignore_index=True)
    h.loc[(h.SKU_ID=='missing')&(h.Date>='2024-01'),'Demand'] = np.nan
    f = pd.concat([pd.DataFrame(dict(Date=target,SKU_ID=k,Customer_Name=k,**common))
                   for k in [*series,'new']],ignore_index=True)
    f.index = np.arange(len(f))[::-1]
    master = pd.DataFrame({'SKU_ID':['new','annual'],'Launch_Date':['2025-05','2010-02'],
                           'EOL_Date':['','2025-12'],'Replaces_SKU':['annual','']})
    events = pd.DataFrame([dict(Start_Date='2025-07',End_Date='2025-08',Scope_Type='Customer',
                                Scope_Value='changed | North',Event_Type='Customer Event',Description='Planned shutdown')])
    p = predict(h,f,master,None,events,'2024-12'); r = f.join(p)
    assert p.index.equals(f.index) and np.isfinite(p[['Prediction','ML','Structural','Scale']]).all().all()
    assert (p.Scale>0).all() and r.loc[r.SKU_ID=='lost','Prediction'].eq(0).all()
    def point(s,d): return r.loc[(r.SKU_ID==s)&(r.Date==d),'Prediction'].iloc[0]
    assert point('annual','2025-07')==0 and point('annual','2025-08')>55 and point('annual','2026-01')==0
    assert point('changed','2025-01')>80 and point('changed','2025-02')==0
    assert point('missing','2025-01')>50 and point('missing','2025-02')==0
    assert point('new','2025-03')==0 and point('new','2025-12')>10
    assert r.loc[r.SKU_ID!='changed','Event_Factor'].eq(1).all()
    assert r.loc[(r.SKU_ID=='changed') & (r.Date=='2025-07'),'Event_Factor'].iloc[0]<.7
    h2 = pd.concat((h,h.iloc[:2].assign(Date='2025-03',Demand=999999.)))
    p2 = predict(h2,f.assign(Demand=-1e6),master,None,events,'2024-12')
    pd.testing.assert_frame_equal(p,p2)


if __name__ == '__main__':
    _self_check()
    print('Contract checks passed.')
