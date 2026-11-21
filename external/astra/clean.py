"""Reconcile the Celeris ERP extract without borrowing sales from later delivery months."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd


KEY = ['Date', 'SKU_ID', 'Region']
PAIR = ['SKU_ID', 'Region']
FILES = ['train', 'test', 'sku_master', 'macro_indicators', 'events_calendar',
         'inventory_stockouts', 'sample_submission']
STOCK = ['Requested_Units', 'Carried_In_Units', 'Shipped_Units', 'Backordered_Units', 'Lost_Units']
FAMILY, BU, CUSTOMER, CHANNEL = 'Product_Family', 'Business_Unit', 'Customer_Name', 'Sales_Channel'
UNITS, PRICE, REVENUE = 'Units_Sold', 'Unit_Price_USD', 'Revenue_USD'
TRAIN, MASTER, MACRO, LEDGER, EVENTS = [s + '.csv' for s in
    ('train', 'sku_master', 'macro_indicators', 'inventory_stockouts', 'events_calendar')]
REGIONS = {
    'North America': ['NA', 'N. America'], 'Europe': ['EU'], 'Asia Pacific': ['APAC'],
    'Latin America': ['LATAM'], 'Middle East & Africa': ['MEA', 'ME&A', 'Middle East and Africa'],
    'India': [],
}
CHANNELS = {'Direct OEM': ['OEM Direct'], 'Tier-1 Distributor': ['T1 Distributor'],
            'Aftermarket': [], 'Export': []}
ANOM_COLS = KEY + ['Type', 'Reason', 'Action', 'File', 'Class', 'Record_ID', 'Raw_Value', 'Clean_Value']


def token(s):
    return re.sub(r'[^a-z0-9]+', '', str(s).casefold())


def canon_dict(d):
    return {token(v): target for target, aliases in d.items() for v in [target, *aliases]}


def canon(s, d):
    lookup = canon_dict(d)
    return s.map({v: lookup.get(token(v), '') for v in s.dropna().unique()})


def skucode(v):
    m = re.fullmatch(r'\s*([A-Za-z]{3})[-_]?([0-9]{1,3})\s*', str(v))
    return m[1].upper() + '-' + m[2].zfill(3) if m else ''


def month(v):
    s = str(v).strip()
    if not s:
        return ''
    for pattern in ('%Y-%m', '%Y-%m-%d', '%Y/%m', '%m/%Y', '%m-%Y', '%b %Y', '%b-%Y'):
        try:
            return datetime.strptime(s, pattern).strftime('%Y-%m')
        except ValueError:
            continue
    return ''


def map_month(s):
    return s.map({v: month(v) for v in s.dropna().unique()}).fillna('')


def num(s):
    return pd.to_numeric(s.astype('string').str.replace(',', '', regex=False), errors='coerce').astype(float)


def close(a, b, tol=0.011):
    return (a - b).abs() <= tol


def near_invoice(rev, units, per_unit):
    return close(rev, units * per_unit)


def info_string(s):
    return s.fillna('').astype(str) if isinstance(s, pd.Series) and not pd.api.types.is_numeric_dtype(s) else s


class Audit:
    def __init__(self):
        self.metrics = []
        self.register = []
        self.profile = []

    def q(self, file, issue, rows, action, stage='cleaning', after=None):
        self.metrics.append((file, issue, int(rows), action, stage, after))

    def flag(self, df, mask, file, issue, reason, action, category='data error', raw=None,
             clean=None, quality=True, after=None):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        if quality:
            self.q(file, issue, mask.sum(), action, category, after)
        if not mask.any():
            return
        keys = [k for k in KEY + ['Record_ID'] if k in df]
        a = df.loc[mask, keys].copy()
        for name, value in [('Type', issue), ('Reason', reason), ('Action', action), ('Class', category),
                            ('File', file), ('Raw_Value', raw), ('Clean_Value', clean)]:
            a[name] = value.reindex(a.index) if isinstance(value, pd.Series) else value
        self.register.append(a.reindex(columns=ANOM_COLS))

    def add_profile(self, df, file, stage):
        numeric = {'Year', 'Month', UNITS, PRICE, REVENUE, 'Demand', 'Demand_Estimate',
                   'Fill_Rate_Pct', 'Stockout_Days', 'Units_Sold_Forecast', *STOCK}
        if file in (MACRO, 'macro.csv'):
            numeric.update(set(df) - {'Date'})
        for c in df:
            s = df[c]
            missing = s.isna()
            if not pd.api.types.is_numeric_dtype(s):
                ss = s.astype('string').str.strip()
                missing = missing | ss.eq('').fillna(False)
            dash = int(s.eq('-').sum()) if c == UNITS else 0
            n = num(s) if c in numeric and not pd.api.types.is_numeric_dtype(s) else s if c in numeric else None
            self.profile.append((file, stage, c, len(s), int(missing.sum()), dash,
                                 int(s[~missing].nunique()), int(n.eq(0).sum()) if n is not None else None,
                                 int(n.lt(0).sum()) if n is not None else None,
                                 n.min() if n is not None else None, n.max() if n is not None else None))

    def save(self, out):
        a = pd.concat(self.register, ignore_index=True) if self.register else pd.DataFrame(columns=ANOM_COLS)
        a = a.sort_values(KEY + ['Type', 'File', 'Record_ID'], kind='stable', na_position='last')
        write(a, out / 'anomalies.csv.gz')
        q = pd.DataFrame(self.metrics, columns=['File', 'Issue', 'Rows', 'Action', 'Stage', 'Remaining'])
        q['Remaining'] = q['Remaining'].astype('Int64')
        write(q, out / 'quality.csv')
        profile = pd.DataFrame(self.profile, columns=['File', 'Stage', 'Column', 'Rows', 'Blank_Rows',
            'Dash_Sentinels', 'Distinct_Nonblank', 'Numeric_Zeros', 'Numeric_Negative', 'Min', 'Max'])
        write(profile, out / 'profiles.csv')
        return len(a)


def write(df, path):
    compression = {'method': 'gzip', 'compresslevel': 5, 'mtime': 0} if path.suffix == '.gz' else None
    df.to_csv(path, index=False, compression=compression, float_format='%.10g', lineterminator='\n')


def customers(s, clean_keys):
    # Resolve only unambiguous one-character deletions after case, whitespace and legal suffix normalization.
    lex = {token(c): c for c in clean_keys if str(c).strip()}
    variants = defaultdict(set)
    for k, c in lex.items():
        for i in range(len(k)):
            variants[k[:i] + k[i+1:]].add(c)
    def resolve(v):
        norm = token(re.sub(r'\s+inc\.?$', '', str(v).strip(), flags=re.I))
        match = variants.get(norm, set())
        return lex.get(norm, next(iter(match)) if len(match) == 1 else '')
    return s.map({v: resolve(v) for v in s.dropna().unique()})


def prepare_history(raw, test, audit, through=None, load_as_of=None):
    d = raw.copy()
    ts = pd.to_datetime(d.Load_Timestamp, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    if ts.isna().any() or d.Record_ID.eq('').any():
        raise ValueError('Missing/invalid Record_ID or Load_Timestamp prevents a safe latest-load decision.')
    if load_as_of is not None:
        cutoff = pd.Timestamp(load_as_of) + pd.Timedelta(days=1)
        d = d.loc[ts < cutoff].copy()
        ts = ts.loc[d.index]
    d['_load'] = ts
    d['_order'] = np.arange(len(d))
    d['_rawdate'] = d.Date
    d['Date'] = map_month(d.Date)
    year = num(d.Year).astype('Int64').astype(str)
    mon = num(d.Month).astype('Int64').astype(str).str.zfill(2)
    exported = year + '-' + mon
    previous = (d._load.dt.to_period('M') - 1).astype(str)
    test_start = min(map_month(test.Date))
    invalid = d.Date.eq('') | d.Date.ge(test_start) | d.Date.str[:4].lt('2000')
    # Date normally wins. The sole exception is an impossible/out-of-window year with two independent checks.
    transposed = d.Date.str[:2].eq(year.str[:2]) & d.Date.str[2:4].eq(year.str[2:4].str[::-1])
    can_fix = invalid & exported.eq(previous) & previous.lt(test_start) & (
        (transposed & d.Date.str[5:7].eq(mon)) | d.Date.eq(''))
    d.loc[can_fix, 'Date'] = exported[can_fix]
    if through is not None:
        keep = d.Date.le(through) | (invalid & ~can_fix)
        d = d.loc[keep].copy()
    d = d.sort_values(['Record_ID', '_load', '_order'], kind='stable')
    tie = d.duplicated(['Record_ID', '_load'], keep=False)
    if tie.any() and d.loc[tie].drop(columns=['_order']).drop_duplicates().duplicated(['Record_ID', '_load']).any():
        raise ValueError('Conflicting versions at the same ERP load time: no authoritative winner.')
    discard = d.duplicated('Record_ID', keep='last')
    later = d.Record_ID.map(d.groupby('Record_ID')['_load'].max()).gt(d._load)
    audit.flag(d, discard & later, TRAIN, 'Superseded load', 'A later Load_Timestamp exists for this Record_ID.',
               'Discard this version; latest load wins.', raw=d.Load_Timestamp, after=0)
    audit.q(TRAIN, 'Identical same-timestamp replay', (discard & ~later).sum(), 'Remove byte-equivalent duplicate payloads.', after=0)
    d = d.loc[~discard].copy()
    audit.flag(d, can_fix.reindex(d.index), TRAIN, 'Out-of-window date repaired',
               'Date year is impossible for this extract; calendar fields and prior warehouse-load month agree.',
               'Repair the transposition; do not use load date for ordinary periods.', raw=d._rawdate, clean=d.Date, after=0)
    bad = invalid.reindex(d.index) & ~can_fix.reindex(d.index)
    audit.flag(d, bad, TRAIN, 'Unresolved delivery month', 'Cannot independently corroborate a valid month.',
               'Quarantine; do not guess a date.')
    d = d.loc[~bad].copy()
    mismatch = d.Date.ne(exported.reindex(d.index))
    audit.flag(d, mismatch, TRAIN, 'Year / Month disagreement', 'Exported Year / Month disagrees with authoritative Date.',
               'Use calendar components from Date.', raw=exported, clean=d.Date, after=0)
    audit.q(TRAIN, 'Mixed date formats', (d.Date.ne(d._rawdate) & ~can_fix.reindex(d.index)).sum(),
            'Normalize seven supported month/day representations to YYYY-MM.', after=0)
    orig = d.SKU_ID.copy()
    d['SKU_ID'] = d.SKU_ID.map({v: skucode(v) for v in d.SKU_ID.unique()})
    audit.q(TRAIN, 'SKU identifier aliases', d.SKU_ID.ne(orig).sum(), 'Normalize case, delimiter, padding and whitespace.', after=0)
    for col, normalized in [('Region', canon(d.Region, REGIONS)), (CHANNEL, canon(d[CHANNEL], CHANNELS)),
                            (CUSTOMER, customers(d[CUSTOMER], test[CUSTOMER].unique()))]:
        changed = d[col].ne(normalized) & normalized.ne('')
        audit.q(TRAIN, col + ' aliases', changed.sum(), 'Standardize against canonical key labels; ambiguous spellings are never force-matched.', after=0)
        d[col] = normalized
    d['_u'] = num(d[UNITS]); d['_p'] = num(d[PRICE]); d['_r'] = num(d[REVENUE])
    audit.q(TRAIN, 'Thousands-delimited units', d[UNITS].str.contains(',', regex=False).sum(),
            'Parse thousands separators before arithmetic tests.', after=0)
    audit.q(TRAIN, 'Missing unit token', d['_u'].isna().sum(), 'Blank or dash is unknown, not an observed zero.')
    return d


def prepare_events(raw, audit):
    e = raw.copy()
    e['Start_Month'] = map_month(e.Start_Date)
    e['End_Month'] = map_month(e.End_Date)
    if e.Event_ID.duplicated().any() or e.Start_Month.eq('').any() or ((e.End_Date != '') & (e.End_Month < e.Start_Month)).any():
        raise ValueError('Invalid/duplicate event definitions; cannot apply scope safely.')
    audit.q(EVENTS, 'Day-level event boundaries', e.Start_Date.str.len().gt(7).sum(),
            'Keep precise dates and add inclusive delivery-month bounds.', 'reference')
    audit.q(EVENTS, 'Open-ended event', e.End_Month.eq('').sum(), 'Apply from start only within the exact stated scope.', 'reference')
    return e


def prepare_ledger(raw, audit, end):
    l = raw.copy()
    l['Date'] = map_month(l.Date); l['Region'] = canon(l.Region, REGIONS)
    l['SKU_ID'] = l.SKU_ID.map(skucode)
    l = l[l.Date.le(end)].copy()
    if l.duplicated(KEY).any() or l[KEY].eq('').any(axis=None):
        raise ValueError('Inventory ledger must have one valid key per delivery month, SKU and region.')
    for c in STOCK + ['Fill_Rate_Pct', 'Stockout_Days']:
        l[c] = num(l[c])
    ok = l[STOCK].notna().all(axis=1) & l[STOCK].ge(0).all(axis=1) & l[STOCK].mod(1).eq(0).all(axis=1)
    avail = l.Requested_Units + l.Carried_In_Units
    ok &= avail.eq(l.Shipped_Units + l.Backordered_Units + l.Lost_Units)
    audit.flag(l, ~ok, LEDGER, 'Unbalanced stockout ledger', 'Missing, fractional, negative or unbalanced unit movements.',
               'Quarantine inventory evidence; do not overwrite shipments or infer requests.')
    l = l[ok].copy(); avail = avail.reindex(l.index)
    l['Reported_Fill_Rate_Pct'] = l.Fill_Rate_Pct
    l['Fill_Rate_Pct'] = (100 * l.Shipped_Units / avail.where(avail > 0)).round(1)
    audit.q(LEDGER, 'Reported fill rate differs from integer ledger', (avail.gt(0) & l.Fill_Rate_Pct.ne(l.Reported_Fill_Rate_Pct)).sum(),
            'Recompute percent from shipped / (requested + carry-in); retain the supplied rate separately.', 'reference', 0)
    audit.q(LEDGER, 'Undefined fill rate on no-order month', avail.eq(0).sum(), 'Zero / zero is undefined, not zero or 100%.', 'reference', 0)
    prev = l[KEY + ['Backordered_Units']].rename(columns={'Backordered_Units': 'Previous_Backorder_Units'}).copy()
    prev['Date'] = (pd.PeriodIndex(prev.Date, freq='M') + 1).astype(str)
    probe = l.merge(prev, on=KEY, how='left', validate='1:1')
    audit.flag(probe, probe.Carried_In_Units.gt(0) & probe.Previous_Backorder_Units.isna(), LEDGER,
               'Unlogged prior stockout evidenced by carry-in', 'This month reports carry-in but its previous month is absent from the partial ledger.',
               'Keep current requested units. Do not reconstruct or retroactively edit the previous target.', 'supply evidence', raw=probe.Carried_In_Units)
    audit.flag(probe, probe.Previous_Backorder_Units.notna() & probe.Previous_Backorder_Units.ne(probe.Carried_In_Units), LEDGER,
               'Ledger carry disagreement', 'Adjacent ledger entries disagree on carry-in.',
               'Use current explicit requests; do not double-subtract the prior shortfall.', 'reference')
    return l, prev


def market_entries(e):
    return dict(e[e.Event_Type.eq('Market Entry') & e.Scope_Type.eq('Region')][['Scope_Value', 'Start_Month']].itertuples(index=False, name=None))


def resolve_regions(d, ledger, test, e, audit):
    present = d[d.Region.ne('')]
    # Descriptive keys, not quantities, identify assignments. No assignment is invented if two candidates survive.
    roster_df = pd.concat([present[PAIR], ledger[PAIR], test[PAIR]]).drop_duplicates()
    roster = roster_df.groupby('SKU_ID').Region.agg(set).to_dict()
    occupied = present.groupby(['Date', 'SKU_ID']).Region.agg(set).to_dict()
    lookup = pd.concat([present[PAIR + [CUSTOMER, CHANNEL]], test[PAIR + [CUSTOMER, CHANNEL]]]).drop_duplicates()
    attrs = lookup.groupby(['SKU_ID', CUSTOMER, CHANNEL]).Region.agg(set).to_dict()
    entries = market_entries(e)
    repaired = []
    for (dt, sku), group in d[d.Region.eq('')].groupby(['Date', 'SKU_ID']):
        remaining = {r for r in roster.get(sku, set()) if dt >= entries.get(r, '')} - occupied.get((dt, sku), set())
        todo = {i: attrs.get((sku, customer, channel), set()) for i, customer, channel in
                group[[CUSTOMER, CHANNEL]].itertuples(name=None)}
        while todo and remaining:
            choices = {i: ((c & remaining) or remaining) for i, c in todo.items()}
            singles = {i: next(iter(c)) for i, c in choices.items() if len(c) == 1}
            unique = [(i, r) for i, r in singles.items() if list(singles.values()).count(r) == 1]
            if not unique:
                break
            for i, r in unique:
                d.at[i, 'Region'] = r
                repaired.append(i); remaining.remove(r); del todo[i]
    audit.flag(d, d.index.isin(repaired), TRAIN, 'Missing region resolved',
               'Only one unoccupied active SKU/region assignment remains, optionally disambiguated by customer and channel.',
               'Restore the uniquely supported key; no sales outcome used.', clean=d.Region, after=0)
    bad = d.Region.eq('') | d.SKU_ID.eq('')
    audit.flag(d, bad, TRAIN, 'Unresolved transaction key', 'Key could not be identified uniquely.',
               'Quarantine with Record_ID; never invent an Unknown region series.')
    d = d.loc[~bad].copy()
    dup = d.duplicated(KEY, keep=False)
    audit.flag(d, dup, TRAIN, 'Distinct records collide on canonical key', 'Different Record_IDs share a canonical monthly key.',
               'Quarantine competing lines; neither summing nor arbitrarily choosing a line is justified.')
    return d.loc[~dup].copy()


def prepare_master(raw, d, test, audit):
    m = raw.copy()
    for c in m:
        m[c] = m[c].str.strip()
    m['SKU_ID'] = m.SKU_ID.map(skucode); m['Replaces_SKU'] = m.Replaces_SKU.map(skucode)
    for c in ['Launch_Date', 'EOL_Date']:
        before = m[c].copy(); m[c] = map_month(m[c])
        if (before.ne('') & m[c].eq('')).any():
            raise ValueError(f'Unparseable {c}')
    if m.SKU_ID.duplicated().any() or m.SKU_ID.eq('').any() or not set(d.SKU_ID) <= set(m.SKU_ID):
        raise ValueError('Master must cover all canonical transaction SKUs uniquely.')
    if not set(m.Replaces_SKU) - {''} <= set(m.SKU_ID) or m.SKU_ID.eq(m.Replaces_SKU).any():
        raise ValueError('Unresolved or self-referential Replaces_SKU.')
    pair = m.groupby([FAMILY, BU]).size().rename('count').reset_index().sort_values('count', ascending=False)
    owned = pair.drop_duplicates(FAMILY).set_index(FAMILY)[BU]
    corroboration = pd.concat([d[['SKU_ID', BU]], test[['SKU_ID', BU]]]).drop_duplicates()
    confirmed = set(corroboration.itertuples(index=False, name=None))
    proposed = m[FAMILY].map(owned)
    wrong = m[BU].ne(proposed) & pd.Series([(s, b) in confirmed for s, b in zip(m.SKU_ID, proposed)], index=m.index)
    audit.flag(m, wrong, MASTER, 'Master business unit contradiction', 'Master contradicts family ownership and transaction/roster dimensions.',
               'Use the corroborated family business unit in master and history.', 'reference', m[BU], proposed, after=0)
    m.loc[wrong, BU] = proposed[wrong]
    # Only independently invoiced sales from multiple regions in the SAME delivery month can override launch metadata.
    good = d._u.gt(0) & d._p.gt(0) & near_invoice(d._r, d._u, d._p)
    active = d.loc[good].groupby(['SKU_ID', 'Date']).Region.nunique().rename('regions').reset_index()
    proven = active[active.regions.ge(2)].groupby('SKU_ID').Date.min()
    earliest = m.SKU_ID.map(proven)
    bad = earliest.notna() & m.Launch_Date.gt(earliest) & m.Lifecycle_Status.ne('Planned Launch')
    ref = m.assign(Date=earliest)
    audit.flag(ref, bad, MASTER, 'Master launch later than corroborated sales',
               'Multiple regions have positive invoice-reconciled shipments before the recorded launch.',
               'Use first corroborated sales month as provisional launch; request master-owner confirmation.',
               'reference', m.Launch_Date, earliest, after=0)
    m.loc[bad, 'Launch_Date'] = earliest[bad]
    return m


def prepare_macro(raw, audit):
    d = raw.copy(); cols = list(d)
    d['Date'] = map_month(d.Date)
    if d.Date.eq('').any():
        raise ValueError('Unparseable macro date.')
    d['Year'] = d.Date.str[:4].astype(int); d['Month'] = d.Date.str[5:7].astype(int)
    metrics = [c for c in cols if c not in ['Date', 'Year', 'Month']]
    for c in metrics:
        d[c] = num(d[c])
    c = 'Auto_Production_YoY_Pct'
    # The 2019 source block uses three-decimal fractions; later sub-1 percentage-point values are legitimate.
    f = d.Date.str.startswith('2019-') & d[c].abs().lt(1) & raw[c].str.fullmatch(r'-?0\.\d{3}').fillna(False)
    audit.flag(d, f, MACRO, '2019 fractional auto YoY', '2019 source uses decimal fractions in a percent column.',
               'Multiply this dated source block by 100; leave later small percentage-point changes intact.',
               'reference', d[c], (100*d[c]).round(3), after=0)
    d.loc[f, c] = (100*d.loc[f, c]).round(3)
    c = 'ISM_Manufacturing_PMI'
    lag = d.sort_values('Date').drop_duplicates('Date').set_index('Date')[c].shift().rolling(3, min_periods=2).median()
    anchor = d.Date.map(lag)
    f = d[c].between(2, 9) & (d[c]*10-anchor).abs().le(8) & (d[c]-anchor).abs().gt(20)
    audit.flag(d, f, MACRO, 'PMI decimal-place slip', 'A 10x restoration agrees with preceding PMI scale.',
               'Restore the decimal point; do not smooth genuine macro shocks.', 'reference', d[c], 10*d[c], after=0)
    d.loc[f, c] *= 10
    repeats = d.duplicated('Date', keep=False)
    for dt, group in d[repeats].groupby('Date'):
        dif = [c for c in metrics if group[c].nunique(dropna=False) > 1]
        audit.flag(group.iloc[:1], True, MACRO, 'Ambiguous duplicate macro month',
                   f'{len(group)} unversioned rows; conflicting: {", ".join(dif)}.',
                   'Keep identical fields, use same-month median for conflicting indicators; no vintage is privileged.', 'reference')
    d = d.groupby('Date', as_index=False)[metrics].median().sort_values('Date').reset_index(drop=True)
    d['Year'] = d.Date.str[:4].astype(int); d['Month'] = d.Date.str[5:].astype(int)
    for c in metrics:
        missing = d[c].isna(); prior = d[c].ffill(limit=1)
        audit.flag(d, missing, MACRO, 'Missing indicator: ' + c, 'Missing source measurement.',
                   'Carry the last observation for one month at most; do not interpolate from later values.',
                   'reference', clean=prior, after=int((missing & prior.isna()).sum()))
        d[c] = prior
    return d[cols]


def build_grid(d, l, master, events, start, end, audit):
    g = pd.concat([d[PAIR], l[PAIR]]).drop_duplicates().merge(master, on='SKU_ID', validate='m:1')
    months = pd.DataFrame({'Date': pd.period_range(start, end, freq='M').astype(str)})
    g = g.merge(months, how='cross')
    entry = g.Region.map(market_entries(events)).fillna('')
    expected = g.Date.ge(entry) & (g.Launch_Date.eq('') | g.Date.ge(g.Launch_Date)) & (g.EOL_Date.eq('') | g.Date.le(g.EOL_Date))
    # Keep surprising observed keys for review; do not manufacture gaps/synthetic zeros outside the lifecycle.
    actual = pd.concat([d[KEY], l[KEY]]).drop_duplicates().assign(_actual=True)
    g = g.merge(actual, on=KEY, how='left', sort=False, validate='1:1')
    g['Within_Lifecycle'] = expected.to_numpy(dtype=bool)
    g = g[g.Within_Lifecycle | g._actual.eq(True)].drop(columns='_actual')
    for field in [FAMILY, BU, 'SKU_Description']:
        ref = d.SKU_ID.map(master.set_index('SKU_ID')[field]); missing = d[field].eq('')
        audit.q(TRAIN, 'Missing ' + field, missing.sum(), 'Recover static attribute from reconciled SKU master.', after=0)
        wrong = ~missing & d[field].ne(ref)
        audit.flag(d, wrong, TRAIN, 'Incorrect ' + field, 'ERP attribute disagrees with reconciled SKU assignment.',
                   'Use reconciled master attribute.', 'reference', d[field], ref, after=0)
    keep = KEY + ['Record_ID','Load_Timestamp',CUSTOMER,CHANNEL,UNITS,PRICE,REVENUE,'_u','_p','_r']
    g = g.merge(d[keep], on=KEY, how='left', validate='1:1').sort_values(PAIR+['Date']).reset_index(drop=True)
    g = g.merge(l.rename(columns={'Reason':'Stockout_Reason'}), on=KEY, how='left', sort=False, validate='1:1')
    g['Is_ERP_Row'] = g.Record_ID.notna(); g['Is_Ledger'] = g.Requested_Units.notna()
    g['Row_Source'] = np.select([g.Is_ERP_Row & g.Is_Ledger, g.Is_ERP_Row, g.Is_Ledger],
                                ['erp+ledger','erp','ledger_only'], default='missing_row')
    for c in [CUSTOMER, CHANNEL]:
        g[c] = g[c].replace('', np.nan)
        g[c] = g.groupby(PAIR,sort=False)[c].ffill()
    return g


def add_calendar(g, e):
    dates = g.Date
    g['Event_IDs'] = ''; g['_event_context'] = ''; g['_announce'] = False
    g['_entry'] = False; g['_migration'] = False; g['Supply_Exposed'] = False
    g['_surcharge'] = 1.0
    for r in e.itertuples(index=False):
        d = dates.ge(r.Start_Month) & (dates.le(r.End_Month) if r.End_Month else True)
        if r.Scope_Type == 'Region':
            d &= g.Region.eq(r.Scope_Value)
        elif r.Scope_Type == 'Product_Family':
            d &= g[FAMILY].eq(r.Scope_Value)
        elif r.Scope_Type == 'Channel':
            d &= g[CHANNEL].eq(r.Scope_Value)
            if 'to europe and mea' in r.Description.casefold():
                d &= g.Region.isin(['Europe','Middle East & Africa'])
        elif r.Scope_Type == 'Customer':
            customer, sep, region = r.Scope_Value.partition('|')
            d &= g[CUSTOMER].eq(customer.strip())
            if sep:
                d &= g.Region.eq(region.strip())
        elif r.Scope_Type != 'Global':
            raise ValueError(f'Unknown event scope {r.Scope_Type}')
        if not d.any():
            continue
        old = g.loc[d,'Event_IDs']
        g.loc[d,'Event_IDs'] = old.where(old.eq(''),old+';') + r.Event_ID
        if r.Event_Type == 'Supply Constraint':
            g.loc[d,'Supply_Exposed'] = True
        if r.Event_Type == 'Market Entry':
            g.loc[d,'_entry'] = True
        if 'migration' in r.Description.casefold():
            g.loc[d,'_migration'] = True
        if r.Event_Type in {'Holiday','Disruption','Logistics','Customer Event'}:
            g.loc[d,'_event_context'] = r.Event_ID + ': ' + r.Description
        if r.Event_Type == 'Price Change' and 'surcharge' in r.Description.casefold():
            match = re.search(r'(\d+(?:\.\d+)?)\s*%', r.Description)
            if not match:
                raise ValueError('Cannot quantify stated invoice surcharge.')
            g.loc[d,'_surcharge'] *= 1 + float(match[1])/100
        if r.Event_Type == 'Announcement' and 'price increase' in r.Description.casefold() and r.Scope_Type == 'Global':
            before = dates.ge(r.Start_Month) & dates.le(r.Start_Month[:4]+'-12')
            g.loc[before,'_announce'] = True
    return g


def price_schedule(g, events):
    # Regional peers in a delivery month are contemporaneous. No later month votes on today's SKU-year price.
    erp = g[g.Is_ERP_Row & g._p.gt(0)].copy()
    uy, p, r = erp._u, erp._p, erp._r
    euro = erp.Date.between('2022-01','2022-03') & erp.Region.eq('Europe') & erp[CHANNEL].eq('Direct OEM')
    pack = erp.Date.between('2021-07','2021-12') & erp.Region.eq('India') & erp[CHANNEL].eq('Aftermarket')
    ambiguous100 = uy.notna() & uy.ne(0) & near_invoice(r, uy, p/100)
    erp['cents'] = (100*p).round().astype(int)
    erp['weight'] = np.where(near_invoice(r,uy,p), 3, 1)
    def by_month(z):
        counts = z.groupby(['SKU_ID','Date','cents'], sort=False).weight.sum()
        votes = defaultdict(Counter)
        for (sku,dt,c), n in counts.items():
            votes[(sku,dt)][c] = int(n)
        return votes
    stable = by_month(erp[~(euro|pack|ambiguous100)])
    alternate = erp[euro | pack].copy()
    alternate['cents'] = np.where(euro.reindex(alternate.index), (alternate._p*100/.89).round(),
                                (alternate._p*10).round()).astype(int)
    secondary = by_month(alternate)
    dates = g[['SKU_ID','Date','_surcharge']].drop_duplicates().sort_values(['SKU_ID','Date'])
    inc = {}
    for rr in events[events.Event_Type.eq('Price Change')].itertuples():
        m = re.search(r'annual list-price increase of about ([\d.]+)%',rr.Description,flags=re.I)
        if m:
            inc[int(rr.Start_Month[:4])] = 1 + float(m[1])/100
    rows = []
    for sku, group in dates.groupby('SKU_ID', sort=False):
        votes, fallbacks, previous = defaultdict(Counter), defaultdict(Counter), {}
        for dt, mult in group[['Date','_surcharge']].itertuples(index=False,name=None):
            yr = int(dt[:4]); reg = (yr, mult)
            votes[reg].update(stable.get((sku,dt), {})); fallbacks[reg].update(secondary.get((sku,dt), {}))
            pred = previous.get((yr,1.0), np.nan) * mult if mult != 1 else np.nan
            if np.isnan(pred):
                pred = previous.get((yr-1,1.0),np.nan) * inc.get(yr,1.0) * mult
            if votes[reg]:
                mx = max(votes[reg].values()); best = [k for k,n in votes[reg].items() if n == mx]
                if len(best)==1 or np.isfinite(pred):
                    cents = min(best,key=lambda n:(abs(n-pred),n)) if len(best)>1 else best[0]
                    source = 'sku_year_regime_to_date'
                else:
                    cents, source = np.nan, 'ambiguous_price'
            elif mult != 1 and (yr,1.0) in previous:
                cents, source = round(previous[yr,1.0]*mult), 'prior_list_plus_surcharge'
            elif fallbacks[reg] and np.isfinite(pred):
                cand = min(fallbacks[reg],key=lambda n:(abs(n-pred),n))
                cents, source = (cand,'batch_conversion_provisional') if abs(cand/pred-1)<.05 else (np.nan,'no_price_reference')
            else:
                cents, source = np.nan, 'no_price_reference'
            if np.isfinite(cents):
                previous[reg] = cents
            rows.append((sku,dt,cents/100,source))
    return pd.DataFrame(rows, columns=['SKU_ID','Date','_ref','Price_Source'])


def reconcile(g, previous, events, audit):
    g = g.merge(price_schedule(g,events),on=['SKU_ID','Date'],how='left',sort=False,validate='m:1')
    g = g.merge(previous,on=KEY,how='left',sort=False,validate='1:1')
    u,p,r,ref = g._u.copy(),g._p,g._r,g._ref
    logged, erp = g.Is_Ledger,g.Is_ERP_Row
    us = pd.Series(np.where(u.notna(),'erp','unknown'),index=g.index)
    fx = g.Date.between('2022-01','2022-03') & g.Region.eq('Europe') & g[CHANNEL].eq('Direct OEM') & close(p,(ref*.89).round(2))
    pack = g.Date.between('2021-07','2021-12') & g.Region.eq('India') & g[CHANNEL].eq('Aftermarket') & close(p,ref*10)
    cents = ref.gt(0) & close(p,100*ref)
    audit.flag(g,fx,TRAIN,'Currency batch: 0.89 of USD', 'Europe Direct OEM Q1 2022 price agrees with 0.89 × the regional-peer USD list.',
               'Restore USD list price and recompute USD revenue; preserve physical quantity.',raw=p,clean=ref,after=0)
    audit.flag(g,pack,TRAIN,'Cartons of ten', 'India Aftermarket H2 2021 reports price per 10-pack and rounded carton counts.',
               'Convert cartons ×10 (approximate); exact inventory shipments supersede the estimate.',raw=u,clean=(u*10).where(~logged,g.Shipped_Units),after=0)
    audit.flag(g,cents,TRAIN,'Unit price in cents','Price is exactly 100× the point-in-time SKU list.',
               'Convert to USD each; do not shrink the shipped volume.',raw=p,clean=ref,after=0)
    negative = u.lt(0)
    sign = negative & r.lt(0) & near_invoice(r,u,ref)
    u.loc[negative] = np.nan; us.loc[negative] = 'unknown'
    u.loc[sign] = -g.loc[sign,'_u']; us.loc[sign] = 'sign_reversal'
    audit.flag(g,negative,TRAIN,'Negative shipment', 'Signed shipment violates nonnegative sales semantics; matching negative invoice identifies a paired sign reversal.',
               'Reverse only a corroborated pair; use ledger where available, otherwise withhold ambiguous volume.',raw=g._u,
               clean=u.where(~logged,g.Shipped_Units))
    for factor in (10,100):
        ne = close(p,ref) & u.gt(0) & (u % factor).eq(0) & near_invoice(r,u/factor,ref)
        old = u.copy(); u.loc[ne] /= factor; us.loc[ne] = 'invoice_quantity_scale'
        audit.flag(g,ne,TRAIN,f'Quantity inflated {factor}x', 'Whole-unit divisor and independent invoice at the USD list agree exactly.',
                   f'Divide reported units by {factor}; retain source Record_ID.',raw=old,clean=u,after=0)
    # 0/0 invoices cannot establish zero units: this same source also has positive shipments with 0/0 invoices.
    denom = ref.where(~(fx|pack),p)
    candidate = (r/denom.where(denom.gt(0))).round()
    infer = erp & g._u.isna() & r.gt(0) & denom.gt(0) & candidate.gt(0) & near_invoice(r,candidate,denom)
    u.loc[infer] = candidate[infer]; us.loc[infer] = 'invoice_reconstructed'
    audit.flag(g,infer,TRAIN,'Missing units recovered from invoice', 'Positive amount exactly supports an integer quantity at its verified billing price.',
               'Restore invoiced quantity, then apply any evidenced pack conversion.',raw=g[UNITS],clean=u.where(~pack,u*10),after=0)
    u.loc[pack] *= 10; us.loc[pack & u.notna()] = 'carton_estimate'
    mismatch = logged & (u.isna() | u.ne(g.Shipped_Units))
    audit.flag(g,mismatch,LEDGER,'Shipment recovered from ledger','ERP was absent, missing, inconsistent or rounded relative to balanced shipped units.',
               'Use exact ledger shipment; keep shipment separate from the requested-demand target.', 'source reconciliation',u,g.Shipped_Units,after=0)
    u.loc[logged] = g.loc[logged,'Shipped_Units']; us.loc[logged] = 'inventory_ledger'
    unexplained_p = erp & p.gt(0) & ref.notna() & ~close(p,ref) & ~(fx|pack|cents)
    audit.flag(g,unexplained_p,TRAIN,'Other invoice price mismatch','ERP price differs from the regional SKU/year/surcharge consensus.',
               'Use the point-in-time list and review invoice.',raw=p,clean=ref,after=0)
    audit.flag(g,erp & p.eq(0) & u.gt(0),TRAIN,'Zero price on positive shipment', 'A positive shipment has a zero invoice price.',
               'Restore known SKU list; recompute revenue without zeroing shipment.',raw=p,clean=ref)
    audit.q(TRAIN,'Zero-price placeholder on no-order row',(erp & p.eq(0) & u.eq(0)).sum(),
            'Preserve observed zero shipment and zero revenue; attach contemporaneous SKU list when known.','reference')
    rev = (u * ref).round(2).where(u.ne(0),0.0)
    badr = erp & rev.notna() & (r.isna() | ~close(r,rev))
    money_only = badr & ~(fx|pack|cents|negative|mismatch|p.eq(0))
    audit.flag(g,money_only,TRAIN,'Revenue does not reconcile','Missing or inconsistent USD amount after verifying units and SKU list.',
               'Recompute shipment revenue = cleaned Units_Sold × Unit_Price_USD (not Demand × price).',raw=r,clean=rev,after=0)
    audit.flag(g,erp & u.isna(),TRAIN,'Unresolved shipment quantity','No independent positive integer invoice evidence or balanced ledger shipment.',
               'Keep units, revenue and target missing; zero amount alone does not prove zero orders.')
    g[UNITS],g[PRICE],g[REVENUE],g['Units_Source'] = u,ref,rev,us
    g['Is_Stockout'] = logged & (g.Requested_Units + g.Carried_In_Units > g.Shipped_Units)
    audit.flag(g,g.Is_Stockout,LEDGER,'Recorded stockout',g.Stockout_Reason.fillna('') + ': shipped less than requested plus carry-in.',
               'Use this month’s Requested_Units, never requested + carry-in.', 'supply evidence',u,g.Requested_Units)
    audit.flag(g,logged & ~g.Is_Stockout,LEDGER,'Ledger month without measured shortfall', 'Balanced ledger; shipped equals requests plus carry-in (including no-order rows).',
               'Use explicit Requested_Units; do not inflate zeros.', 'supply evidence',u,g.Requested_Units)
    demand = u.copy(); ds = pd.Series('shipment_proxy',index=g.index)
    ds.loc[u.isna()] = 'unknown_shipment'; ds.loc[u.eq(0)] = 'observed_zero'
    ds.loc[us.eq('carton_estimate')] = 'carton_estimate'
    carry = g.Previous_Backorder_Units
    subtract = ~logged & carry.gt(0) & u.ge(carry)
    demand.loc[subtract] -= carry[subtract]; ds.loc[subtract] = 'prior_backorder_removed'
    audit.flag(g,subtract,LEDGER,'Prior backorder shipped', 'Prior calendar month explicitly carried backlog to this delivery month; no current ledger entry.',
               'Subtract prior Backordered_Units from shipments to count new demand once.', 'supply evidence',u,demand)
    impossible = ~logged & carry.gt(0) & u.lt(carry)
    demand.loc[impossible] = np.nan; ds.loc[impossible] = 'carry_exceeds_shipments'
    audit.flag(g,impossible,LEDGER,'Backorder exceeds current shipment','Known prior backorder is larger than current shipments; partial ledger may hide another constraint.',
               'Withhold unconstrained target; do not clip a negative difference to a spurious zero.', 'supply evidence',carry,u)
    demand.loc[logged] = g.loc[logged,'Requested_Units']; ds.loc[logged] = 'ledger_requested'
    cens = ~logged & g.Supply_Exposed & u.notna()
    demand.loc[cens] = np.nan; ds.loc[cens] = 'supply_censored'
    g['Demand_Estimate'] = np.nan
    peers = g[logged & g.Supply_Exposed & g.Stockout_Reason.eq('Semiconductor allocation')].copy()
    peers['_available'] = peers.Requested_Units + peers.Carried_In_Units
    if len(peers):
        grp = ['Date',FAMILY,'Region']
        peer = peers.groupby(grp).agg(N=('Shipped_Units','size'), ship=('Shipped_Units','sum'), avail=('_available','sum'))
        rate = (peer.ship/peer.avail.where(peer.avail.gt(0))).where(peer.N.ge(10))
        fill = pd.Series(pd.MultiIndex.from_frame(g[grp]).map(rate),index=g.index,dtype=float)
        estimated = (u/fill - carry.fillna(0)).round()
        may = cens & u.gt(0) & fill.between(.2,1.) & estimated.gt(0) & ~impossible
        g.loc[may,'Demand_Estimate'] = estimated[may]
    audit.flag(g,cens,LEDGER,'Unlogged supply-exposed month','Electrical Assemblies allocation event overlaps delivery; incomplete ledger cannot certify requests.',
               'Demand stays NA; optional positive-shipment estimate uses only same-month, same-family/region ledger peers. Not evaluation truth.',
               'supply uncertainty',u,g.Demand_Estimate)
    outside = ~g.Within_Lifecycle
    audit.flag(g,outside,MASTER,'Transaction outside stated lifecycle','Observed key falls outside recorded launch/EOL interval after reference reconciliation.',
               'Preserve shipment evidence for review; exclude from demand labels.', 'reference',u)
    demand.loc[outside] = np.nan; ds.loc[outside] = 'lifecycle_conflict'
    ds.loc[g.Row_Source.eq('missing_row')] = 'missing_row'
    g['Demand'] = demand; g['Demand_Source'] = ds
    conservative = us.isin(['carton_estimate','sign_reversal']) | (
        us.isin(['invoice_reconstructed','invoice_quantity_scale']) & g.Price_Source.eq('batch_conversion_provisional'))
    g['Score_Eligible'] = (demand.notna() & ~conservative).astype('int8')
    return g


def gap_outputs(g, audit, out):
    first = g.Date.where(g.Is_ERP_Row).groupby([g.SKU_ID,g.Region]).transform('min')
    last = g.Date.where(g.Is_ERP_Row).groupby([g.SKU_ID,g.Region]).transform('max')
    gaps = g.loc[~g.Is_ERP_Row,KEY+[FAMILY,CUSTOMER,CHANNEL,'Row_Source',UNITS,'Demand','Event_IDs']].copy()
    gaps['Gap_Position'] = np.select([gaps.Date.lt(first.reindex(gaps.index)),gaps.Date.gt(last.reindex(gaps.index))],
                                     ['leading','trailing'],default='interior')
    mig = g._migration.reindex(gaps.index)
    gaps['Reason'] = np.where(mig,'Within documented Latin America ERP migration; association, not proof.',
                               'Expected active pair/month has no ERP record; cause unconfirmed.')
    gaps['Action'] = np.where(gaps.Row_Source.eq('ledger_only'),'Recover shipment and request from balanced ledger.',
                              'Retain explicit missing row; never count as an observed zero.')
    audit.flag(gaps,gaps.Row_Source.eq('missing_row'),TRAIN,'Missing active ERP month',gaps.Reason,
               'Preserve an NA target and separate it from no-order months.', 'coverage')
    audit.flag(gaps,gaps.Row_Source.eq('ledger_only'),TRAIN,'ERP gap recovered from supply ledger',gaps.Reason,
               'Recover supplied measures only; no synthetic transaction or revenue from estimated demand.', 'coverage')
    audit.q(TRAIN,'Absent ERP rows in Latin America migration',mig.sum(),
            'Audit separately; no blanket interpolation or assumption of lost demand.','coverage')
    write(gaps.sort_values(KEY),out/'missing_gaps.csv.gz')
    cc = g[KEY+[FAMILY]].copy()
    cc['Expected_Keys'] = g.Within_Lifecycle.astype(int); cc['ERP_Rows'] = g.Is_ERP_Row.astype(int)
    cc['Ledger_Rows'] = g.Is_Ledger.astype(int); cc['Ledger_Only'] = g.Row_Source.eq('ledger_only').astype(int)
    cc['Missing_ERP'] = (~g.Is_ERP_Row).astype(int); cc['Unknown_Demand'] = g.Demand.isna().astype(int)
    cc['Known_Zero_Demand'] = g.Demand.eq(0).astype(int); cc['Score_Eligible'] = g.Score_Eligible
    write(cc.drop(columns='SKU_ID').groupby(['Date','Region',FAMILY],as_index=False).sum(numeric_only=True),out/'coverage.csv')


def business_anomalies(g, events, audit):
    keys = [g.SKU_ID,g.Region]
    prior_customer = g.groupby(PAIR,sort=False)[CUSTOMER].shift()
    switch = g.Is_ERP_Row & g[CUSTOMER].notna() & prior_customer.notna() & g[CUSTOMER].ne(prior_customer)
    audit.flag(g,switch,TRAIN,'Customer switch','Observed customer assignment changes for the same SKU/region.',
               'Keep the dated account change; never overwrite historical customer with the newest roster.',
               'business observation',prior_customer,g[CUSTOMER])
    prior_channel = g.groupby(PAIR,sort=False)[CHANNEL].shift()
    ch = g.Is_ERP_Row & g[CHANNEL].notna() & prior_channel.notna() & g[CHANNEL].ne(prior_channel)
    audit.flag(g,ch,TRAIN,'Channel switch','Observed sales channel changes for the same SKU/region.',
               'Retain dated channel attribution.', 'business observation',prior_channel,g[CHANNEL])
    for event in events[events.Description.str.contains('permanent capacity increase',case=False)].itertuples():
        f = g.Date.eq(event.Start_Month) & g.Event_IDs.str.split(';').map(lambda v:event.Event_ID in v)
        audit.flag(g,f,EVENTS,'Documented capacity step',event.Event_ID+': '+event.Description,
                   'Keep genuine sales; model as a step only for this customer and region from the stated month.', 'business event')
    # Demand outlier features only look backwards. Positive-order baselines do not mistake scheduled zeros for drops.
    y = g.Demand.where(g.Score_Eligible.eq(1))
    pos = y.where(y>0).groupby(keys,sort=False).shift()
    roll = pos.groupby(keys,sort=False).rolling(12,min_periods=5)
    def aligned(s):
        return s.droplevel([0,1]).reindex(g.index)
    med,lo,hi = [aligned(s) for s in (roll.median(),roll.quantile(.25),roll.quantile(.75))]
    good = y.notna() & ~g.Is_Ledger & ~g.Supply_Exposed
    high = good & (y >= 2.4*med) & (y-med>=20) & (y>hi+2.5*(hi-lo))
    regular = aligned(pos.groupby(keys,sort=False).rolling(12,min_periods=1).count()).ge(10)
    low = good & (y<.4*med) & (med-y>=12) & ((y.gt(0) & (y < lo-(hi-lo))) | (y.eq(0)&regular))
    # Explicit evidence of a price announcement; comparison to trailing orders is not a claim of causation.
    front = good & g._announce & y.gt(1.30*med) & (y-med>10)
    audit.flag(g,front,TRAIN,'Buying ahead of announced price rise',
               'Positive volume >1.30× trailing positive-order median in the announced Nov–Dec 2022 pre-increase window.',
               'Retain as a possible timing shift, not a data error or confirmed causal effect.', 'business hypothesis',med,y)
    prevfront = front.groupby(keys,sort=False).shift().fillna(False)
    payback = good & prevfront & g.Date.str.endswith('-01') & y.lt(.75*med)
    audit.flag(g,payback,TRAIN,'Post-increase payback candidate','Lower January demand follows an elevated December order before the announced increase.',
               'Keep the observed demand; consider together with prior buying.', 'business hypothesis',med,y)
    context = g._event_context.ne(''); unusual = high | low
    audit.flag(g,unusual & context & ~front & ~payback,TRAIN,'Unusual demand during scoped event',
               'Compared with prior positive orders; coincides with '+g._event_context+' (association, not proof).',
               'Retain genuine demand; do not "correct" a holiday, strike, lockdown or capacity effect.', 'business context',med,y)
    audit.flag(g,high & ~context & ~front,TRAIN,'Large order / one-off candidate','Volume ≥2.4× trailing 12-month positive-order median and beyond a robust spread threshold.',
               'Retain the verified quantity; isolated orders are not recurring baseline by default.', 'business hypothesis',med,y)
    audit.flag(g,low & ~context & ~payback,TRAIN,'Unusually low order; cause unverified',
               'Large negative deviation from past orders; no exact ledger or scoped calendar explanation.',
               'Review for unlogged supply or account change; do not infer a lost unit count solely from a dip.', 'unverified anomaly',med,y)


def scan_order_patterns(g, audit):
    """Register stable binary-calendar changes, separate from the forecast and target corrections."""
    yy = g.Demand.where(g.Score_Eligible.eq(1))
    wide = g.assign(_y=yy).pivot(index=PAIR,columns='Date',values='_y').sort_index(axis=1)
    periods = pd.period_range(wide.columns.min(),wide.columns.max(),freq='M')
    dates = periods.astype(str).to_numpy(); wide = wide.reindex(columns=dates)
    a = wide.to_numpy(dtype=float); valid = np.isfinite(a); order = valid & (a>0)
    # Nine elapsed months with at least eight actual zeros; missing rows are not evidence of no orders.
    loss = []
    for i,(sku,region) in enumerate(wide.index):
        positives = np.flatnonzero(order[i]); validrow = valid[i]
        for k, wh in enumerate(positives):
            to = positives[k+1] if k+1<len(positives) else len(dates)
            if to-wh<=9 or wh<6 or order[i,max(0,wh-11):wh+1].sum()<3:
                continue
            for conf in range(wh+9,to):
                n = int(validrow[wh+1:conf+1].sum())
                if n>=8 and validrow[conf]:
                    loss.append((dates[conf],sku,region,dates[wh],n,conf-wh)); break
    if loss:
        v = pd.DataFrame(loss,columns=KEY+['last','zeros','elapsed'])
        why = 'Last positive '+v['last']+'; '+v.zeros.astype(str)+' observed zeros in '+v.elapsed.astype(str)+' elapsed months; prior year had ≥3 orders.'
        audit.flag(v,True,TRAIN,'Sustained inactivity / possible account loss',why,
                   'Recognition date shown. Retain genuine zeros; closure is not confirmed, and demand can resume.', 'business hypothesis')
    else:
        audit.q(TRAIN,'Sustained inactivity / possible account loss',0,'No supported dry spells.','business hypothesis')
    w = 18
    if len(dates)<2*w:
        return
    def rolling(mask):
        cs = np.pad(mask.astype(np.int16).cumsum(1,dtype=np.int16),((0,0),(1,0)))
        return cs[:,w:] - cs[:,:-w]
    nvalid, norder = rolling(valid),rolling(order)
    residues = periods.month.to_numpy()-1
    patterns = [(1,(0,))]
    for p in (2,3,4,6):
        patterns += [(p,(r,)) for r in range(p)]
    patterns += [(3,tuple(i for i in range(3) if i!=r)) for r in range(3)]
    pred = [np.isin(residues % p, phases) for p,phases in patterns]
    scores = np.stack([rolling(valid & (order != exp[None,:])) for exp in pred])
    best = scores.argmin(axis=0); err = scores.min(axis=0)
    identifiable = (scores==err).sum(axis=0)==1
    best = np.where((nvalid >= 15) & (norder>=3) & (err<=1) & identifiable,best,-1)
    shifts = []
    names = []
    for p, ph in patterns:
        residues_txt = ','.join(str(r+1) for r in ph)
        names.append('monthly' if p==1 else f'{len(ph)} in {p} months; phase(s) {residues_txt} (Jan=1)')
    for i,(sku,region) in enumerate(wide.index):
        left, right = best[i,:-w],best[i,w:]
        candidates = np.flatnonzero((left>=0)&(right>=0)&(left!=right))
        last_conf = -w
        for j in candidates:
            conf = j+2*w-1
            if conf-last_conf<w:
                continue
            old,new = int(left[j]),int(right[j]); last_conf=conf
            # Refine the transition interval using only observations already present at confirmation.
            cuts = np.arange(j+w-5,j+w+6)
            diff = []
            for cut in cuts:
                d1 = (order[i,j:cut]!=pred[old][j:cut]) & valid[i,j:cut]
                d2 = (order[i,cut:conf+1]!=pred[new][cut:conf+1]) & valid[i,cut:conf+1]
                diff.append(int(d1.sum()+d2.sum()))
            compatible = cuts[np.array(diff)==min(diff)]
            why = (f'{names[old]} → {names[new]}; best-fitting new-regime onset {dates[compatible[0]]}..{dates[compatible[-1]]}. '
                   f'Confirmed {dates[conf]} from two 18-month windows, {nvalid[i,j]} and {nvalid[i,j+w]} known months; '
                   f'{err[i,j]} and {err[i,j+w]} monthly pattern mismatches.')
            shifts.append((dates[conf],sku,region,why))
    if shifts:
        v = pd.DataFrame(shifts,columns=KEY+['explanation'])
        audit.flag(v,True,TRAIN,'Ordering-cycle change',v.explanation,
                   'Date is confirmation, not backdated availability. Keep all demand; review dated ordering cadence.', 'business observation')
    else:
        audit.q(TRAIN,'Ordering-cycle change',0,'No sustained distinct phases meet the two-window test.','business observation')


def validate_final(g, master, macro):
    if g.duplicated(KEY).any() or g[KEY].isna().any(axis=None) or not g.Date.str.fullmatch(r'\d{4}-\d{2}').all():
        raise AssertionError('Unclean history keys.')
    if master.SKU_ID.duplicated().any() or macro.Date.duplicated().any():
        raise AssertionError('Reference key collision.')
    for c in [UNITS,'Demand','Demand_Estimate']:
        vals = g[c].dropna()
        if (vals.lt(0)|vals.mod(1).ne(0)).any():
            raise AssertionError('Invalid count: '+c)
    priced = g[UNITS].notna() & g[PRICE].notna()
    if not close(g.loc[priced,REVENUE],(g.loc[priced,UNITS]*g.loc[priced,PRICE]).round(2)).all():
        raise AssertionError('Clean financial identity failed.')
    if g.loc[g.Row_Source.eq('missing_row'),[UNITS,REVENUE,'Demand']].notna().any(axis=None):
        raise AssertionError('Missing ERP/ledger key became an observation.')
    active_ledger = g.Is_Ledger & g.Within_Lifecycle
    if not g.loc[active_ledger,'Demand'].equals(g.loc[active_ledger,'Requested_Units']):
        raise AssertionError('Current requested volume must override shipment/carry.')
    eligible = g.Score_Eligible.eq(1)
    if (eligible & (g.Demand.isna() | g.Units_Source.eq('carton_estimate') | g.Demand_Source.eq('supply_censored'))).any():
        raise AssertionError('Unknown/estimated demand leaked into scoring.')


def execute(input_dir, out, through=None, load_as_of=None):
    out.mkdir(parents=True,exist_ok=True)
    audit = Audit()
    source = {f:pd.read_csv(input_dir/(f+'.csv'),dtype=str,keep_default_na=False) for f in FILES}
    for f,df in source.items():
        audit.add_profile(df,f+'.csv','input')
        audit.q(f+'.csv','Input rows',len(df),'Count before normalization; see profiles.csv for every field.','input profile')
    test = source['test']; sample = source['sample_submission']
    if test.duplicated(KEY).any() or test[KEY].eq('').any(axis=None):
        raise ValueError('Test must have unique nonblank keys.')
    if load_as_of:
        if re.fullmatch(r'\d{4}-\d{2}',load_as_of):
            load_as_of = str(pd.Period(load_as_of,freq='M').end_time.date())
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',load_as_of):
            raise ValueError('--load-as-of is YYYY-MM-DD (or YYYY-MM for month end).')
        last_closed = str(pd.Timestamp(load_as_of).to_period('M')-1)
        through = min(through,last_closed) if through else last_closed
    if through and (not re.fullmatch(r'\d{4}-\d{2}',through) or month(through)!=through):
        raise ValueError('--through must be YYYY-MM.')
    e = prepare_events(source['events_calendar'],audit)
    d = prepare_history(source['train'],test,audit,through,load_as_of)
    if d.empty:
        raise ValueError('No ERP rows are available by the requested origin.')
    start,end = d.Date.min(),d.Date.max()
    l,previous = prepare_ledger(source['inventory_stockouts'],audit,end)
    d = resolve_regions(d,l,test,e,audit)
    m = prepare_master(source['sku_master'],d,test,audit)
    macro = prepare_macro(source['macro_indicators'],audit)
    test_life = test.merge(m[['SKU_ID','Launch_Date','EOL_Date']],on='SKU_ID',how='left',validate='m:1')
    forbidden = test_life.Date.lt(test_life.Launch_Date) | (test_life.EOL_Date.ne('') & test_life.Date.gt(test_life.EOL_Date))
    audit.q('test.csv','Test keys outside lifecycle',forbidden.sum(),
            'Keep all test keys; forecaster must set post-EOL or pre-launch predictions to zero.','reference')
    audit.q('sample_submission.csv','Example not a complete forecast grid',len(sample),
            'Check example schema only; use test.csv as the actual submission key roster.','reference')
    g = build_grid(d,l,m,e,start,end,audit)
    g = reconcile(add_calendar(g,e),previous,e,audit)
    audit.q(LEDGER,'Ledger is incomplete',len(l),'Absence is not evidence of no constraint. Use only explicit requests or a labeled proxy; estimates are separate.','limitation')
    audit.q(TRAIN,'Genuine/observed zero demand',g.Demand.eq(0).sum(),'Keep zeros; distinguish from gap, censored and unknown quantities.','output profile')
    audit.q(TRAIN,'Unresolved / censored demand',g.Demand.isna().sum(),'Exclude missing truth; no forward/backward demand imputation.','output profile',int(g.Demand.isna().sum()))
    audit.q(TRAIN,'Nonmissing but conservative score exclusion',(g.Demand.notna() & g.Score_Eligible.eq(0)).sum(),
            'Exclude approximate carton conversion, provisional invoice recovery and unconfirmed signed reversals from score.','output profile')
    validate_final(g,m,macro)
    cols = KEY+[FAMILY,BU,CUSTOMER,CHANNEL,UNITS,PRICE,REVENUE,'Demand','Score_Eligible','Demand_Estimate','Demand_Source',
        'Units_Source','Price_Source','Row_Source','Is_ERP_Row','Is_Ledger','Is_Stockout','Supply_Exposed','Within_Lifecycle',
        'Record_ID','Load_Timestamp','SKU_Description','Event_IDs',*STOCK,'Previous_Backorder_Units','Fill_Rate_Pct','Stockout_Days','Stockout_Reason']
    h = g[cols].sort_values(KEY,kind='stable')
    write(m.sort_values('SKU_ID'),out/'master.csv'); write(macro,out/'macro.csv'); write(e,out/'events.csv')
    write(l.sort_values(KEY),out/'stockouts.csv')
    write(h,out/'history.csv.gz')
    print(f'History written: {len(h):,} unique keys; {h.Score_Eligible.sum():,} score-eligible; {h.Demand.isna().sum():,} unknown/censored.',flush=True)
    gap_outputs(g,audit,out)
    business_anomalies(g,e,audit)
    scan_order_patterns(g,audit)
    for f,df in [('history.csv.gz',h),('master.csv',m),('macro.csv',macro),('events.csv',e),('stockouts.csv',l)]:
        audit.add_profile(df,f,'output'); audit.q(f,'Output rows',len(df),'Validated clean records.','output profile')
    n = audit.save(out)
    print(f'Wrote {n:,} register entries, profiles and gap coverage to {out}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path,help='Directory containing the seven named CSV files')
    parser.add_argument('--out',required=True,type=Path,help='Results directory')
    parser.add_argument('--through',help='Optional last requested delivery month (YYYY-MM)')
    parser.add_argument('--as-of','--load-as-of',dest='load_as_of',help='Optional inclusive ERP warehouse vintage, YYYY-MM-DD or YYYY-MM; ledger assumed available after month close')
    a = parser.parse_args(); execute(a.input,a.out,a.through,a.load_as_of)


if __name__=='__main__':
    main()
