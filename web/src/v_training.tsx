import { useMemo, useState } from "react";
import { Data, drillBy, histTotals, maskOfAnomalies, mixBy, seasonality, zeroShareByMonth } from "./data";
import { BarList, Col, Heat, TBand, TLine, TMark, TimeBars, TimeChart, VTable } from "./charts";
import { RangePresets, VP, eventPins, useRange } from "./common";
import { CAT_COLOR, famColor, fmtCompact, fmtInt, fmtPct, monthName, tintTone } from "./lib";
import { useUI } from "./store";
import { Card, Empty, Legend, PageHead, Seg, Stat } from "./ui";

const sum = (a: ArrayLike<number>, i0: number, i1: number) => { let s = 0; for (let i = i0; i < i1; i++) if (a[i] === a[i]) s += a[i]; return s; };
export const CatPill = ({ c }: { c: string }) => <span className="pill"><i style={{ background: CAT_COLOR[c] ?? "var(--text-3)" }} />{c}</span>;

// ================================================================================================================
// Data health
// ================================================================================================================
export function DataHealth({ D }: VP) {
  const dq = D.raw.facts.dq, q = dq.quality, S = dq.summary, t = D.raw.dq;
  const filters = useUI((s) => s.filters);
  const total = (S.rows as number[]).reduce((a, b) => a + b, 0);
  const checks = Object.entries(dq.checks as Record<string, unknown>), nb = checks.filter(([, v]) => typeof v === "boolean").length, ok = checks.filter(([, v]) => v === true).length;
  const top = useMemo(() => (S.rows as number[]).map((r, i) => ({ r, i })).sort((a, b) => b.r - a.r).slice(0, 14), [S]);
  const ba: [string, number, number][] = [
    ["Region labels", q.region_labels_before, q.region_labels_after], ["Channel labels", q.channel_labels_before, q.channel_labels_after],
    ["Customer spellings", q.customer_labels_before, q.customer_labels_after], ["SKU_ID spellings", q.sku_labels_before, q.sku_labels_after],
    ["Date strings", q.date_labels_before, q.date_labels_after], ["Duplicate Record_IDs", q.duplicate_record_ids_before, q.duplicate_record_ids_after],
    ["Negative units", q.negative_units_before, q.negative_units_after], ["Blank units", q.blank_units_before, q.blank_units_after],
  ];
  const [file, setFile] = useState(-1), [typ, setTyp] = useState(-1), [search, setSearch] = useState("");
  const skuIdx = useMemo(() => (t.skus as string[]).map((s) => D.dims.sku.indexOf(s)), [t, D]);
  const rows = useMemo(() => {
    const out: number[] = [], sk = new Set(filters.sku), rg = new Set(filters.region.map((i) => D.dims.region[i])), fm = new Set(filters.family);
    const needle = search.trim().toLowerCase();
    for (let i = 0; i < t.n; i++) {
      if (file >= 0 && t.file[i] !== file) continue;
      if (typ >= 0 && t.type[i] !== typ) continue;
      const si = t.sku[i] >= 0 ? skuIdx[t.sku[i]] : -1;
      if (sk.size && !sk.has(si)) continue;
      if (fm.size && !(si >= 0 && fm.has(D.raw.skus.family[si]))) continue;
      if (rg.size && !rg.has(t.regions[t.region[i]])) continue;
      if (needle && !(`${t.types[t.type[i]]} ${t.record[i]} ${t.skus[t.sku[i]] ?? ""} ${t.before[i]} ${t.after[i]}`.toLowerCase().includes(needle))) continue;
      out.push(i);
    }
    return out;
  }, [t, file, typ, search, filters, skuIdx, D]);
  const cols: Col<number>[] = [
    { key: "file", label: "File", w: "130px", render: (i) => t.files[t.file[i]] },
    { key: "type", label: "Issue type", w: "minmax(220px,2fr)", render: (i) => t.types[t.type[i]] },
    { key: "action", label: "Action", w: "minmax(160px,1.4fr)", render: (i) => t.actions[t.action[i]] },
    { key: "sku", label: "SKU", w: "84px", render: (i) => t.skus[t.sku[i]] ?? "" },
    { key: "region", label: "Region", w: "120px", render: (i) => t.regions[t.region[i]] ?? "" },
    { key: "date", label: "Date", w: "80px", render: (i) => t.dates[t.date[i]] ?? "" },
    { key: "before", label: "Before", w: "100px", align: "r", render: (i) => t.before[i] },
    { key: "after", label: "After", w: "100px", align: "r", render: (i) => t.after[i] },
    { key: "rows", label: "Rows", w: "56px", align: "r", sort: (a, b) => t.rows[a] - t.rows[b], render: (i) => fmtInt(t.rows[i]) },
  ];
  return (
    <>
      <PageHead title="Data health" sub="What was wrong in the raw files, what was done about it and what the data looks like after cleaning. Filters apply to the issue log at the bottom." />
      <div className="stats">
        <Stat label="Raw rows" value={q.rows_before} fmt={fmtInt} sub={<><b>{fmtInt(q.observed_rows_after)}</b> after de-duplication</>} />
        <Stat label="Issues fixed or flagged" value={total} fmt={fmtInt} sub={<><b>{S.issue.length}</b> issue types in {new Set(S.file).size} files</>} />
        <Stat label="Revenue reconciles" value={q.revenue_reconciliation_rate_after} fmt={(v) => fmtPct(v, 0)} sub={<>was <b>{fmtPct(q.revenue_reconciliation_rate_before, 1)}</b> in the raw extract</>} />
        <Stat label="Missing months recovered" value={q.record_id_gaps} fmt={fmtInt} sub="kept as missing, never as zero" />
        <Stat label="Validation checks passed" value={ok} fmt={(v) => `${Math.round(v)}/${nb}`} sub="one row per date, SKU and region" />
      </div>
      <div className="grid">
        <Card className="s7" title="Rows affected by issue type" sub="The fourteen largest of the issue types found across the five files.">
          <BarList aColor="var(--text-3)" bColor="var(--accent)" lead rows={top.map(({ r, i }) => ({ key: i, label: S.issue[i], hint: `${S.file[i]} | ${S.issue[i]} | ${S.action[i]}`, a: r, vv: fmtInt(r) }))} />
        </Card>
        <Card className="s5" title="Before and after cleaning" sub="train.csv">
          <dl className="kv" style={{ gridTemplateColumns: "1fr 64px 64px" }}>
            <dt className="muted small">Measure</dt><dd className="muted small" style={{ fontFamily: "var(--sans)" }}>Before</dd><dd className="muted small" style={{ fontFamily: "var(--sans)" }}>After</dd>
            {ba.map(([l, b, a]) => (
              <div key={l} style={{ display: "contents" }}><dt>{l}</dt><dd className="muted">{fmtInt(b)}</dd><dd>{fmtInt(a)}</dd></div>
            ))}
          </dl>
          <hr className="hr" />
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {checks.filter(([, v]) => typeof v === "boolean").map(([k, v]) => <span key={k} className="pill" title={k}><i style={{ background: v ? "var(--pos)" : "var(--neg)" }} />{k.replace(/_/g, " ").slice(0, 34)}</span>)}
          </div>
        </Card>
      </div>
      <Card title="Issue log" sub={`${fmtInt(rows.length)} records in scope. Every fix is logged with its rule, the value before and the value after.`}
        tools={<><Seg label="File" value={String(file)} onChange={(v) => setFile(+v)} options={[{ value: "-1", label: "All files" }, ...(t.files as string[]).map((f, i) => ({ value: String(i), label: f.replace(".csv", "") }))]} /></>} pad={false}>
        <div className="tbl-bar">
          <input className="inp" placeholder="Search the log" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search the issue log" />
          <select className="sel" value={typ} onChange={(e) => setTyp(+e.target.value)} aria-label="Issue type" style={{ maxWidth: 360 }}>
            <option value={-1}>All issue types</option>
            {(t.types as string[]).map((n, i) => <option key={i} value={i}>{n.slice(0, 80)}</option>)}
          </select>
        </div>
        <VTable rows={rows} cols={cols} height={420} />
      </Card>
    </>
  );
}

// ================================================================================================================
// Demand explorer
// ================================================================================================================
export function Demand({ D, sel }: VP) {
  const [range, setRange] = useRange(D);
  const hr: [number, number] = [range[0], Math.min(range[1], D.nH - 1)];
  const filters = useUI((s) => s.filters), setFilters = useUI((s) => s.setFilters), clear = useUI((s) => s.clearFilters);
  const h = histTotals(D, sel), pins = useMemo(() => eventPins(D), [D]);
  const last12 = sum(h.dem, D.nH - 12, D.nH), prev12 = sum(h.dem, D.nH - 24, D.nH - 12);
  const level = filters.sku.length && filters.region.length ? "customer" : filters.sku.length ? "region" : filters.family.length ? "sku" : "family";
  const drill = drillBy(D, sel, level);
  const zero = zeroShareByMonth(D, sel), seas = seasonality(D, sel);
  const zAll = drill.reduce((a, r) => a + r.zero12 * r.series, 0) / Math.max(1, drill.reduce((a, r) => a + r.series, 0));
  const cyc = useMemo(() => { const c = new Float64Array(D.dims.cycle.length); for (let s = 0; s < D.S; s++) if (sel.mask[s] && D.raw.series.cycle12[s] >= 0) c[D.raw.series.cycle12[s]]++; return c; }, [D, sel]);
  const pw = mixBy(D, sel, "powertrain").filter((r) => r.hist > 0);
  const rows = useMemo(() => { const o: number[] = []; for (let s = 0; s < D.S; s++) if (sel.mask[s]) o.push(s); return o; }, [D, sel]);
  const lines: TLine[] = [{ id: "ship", label: "Shipped", y: h.ship, color: "var(--text-3)", w: 1.25 }, { id: "dem", label: "Demand, stockouts corrected", y: h.dem, color: "var(--text)", w: 1.9 }];
  const drillCols: Col<(typeof drill)[number]>[] = [
    { key: "label", label: level === "family" ? "Family" : level === "sku" ? "SKU" : level === "region" ? "Region" : "Customer", w: "minmax(140px,1.6fr)", sort: (a, b) => a.label.localeCompare(b.label), render: (r) => r.label },
    { key: "series", label: "Series", w: "64px", align: "r", sort: (a, b) => a.series - b.series, render: (r) => fmtInt(r.series) },
    { key: "last12", label: "Last 12 months", w: "110px", align: "r", sort: (a, b) => a.last12 - b.last12, render: (r) => fmtInt(r.last12) },
    { key: "chg", label: "Change", w: "76px", align: "r", sort: (a, b) => (a.last12 / (a.prev12 || 1)) - (b.last12 / (b.prev12 || 1)),
      render: (r) => <span className={r.last12 >= r.prev12 ? "pos" : "neg"}>{fmtPct(r.prev12 ? r.last12 / r.prev12 - 1 : NaN, 1, true)}</span> },
    { key: "zero", label: "Zero months", w: "88px", align: "r", sort: (a, b) => a.zero12 - b.zero12, render: (r) => fmtPct(r.zero12, 0) },
  ];
  const pick = (key: number) => setFilters(level === "family" ? { family: [key] } : level === "sku" ? { sku: [key] } : level === "region" ? { region: [key] } : { customer: [key] });
  const profCols: Col<number>[] = [
    { key: "sku", label: "SKU", w: "84px", sort: (a, b) => D.skuOf[a] - D.skuOf[b], render: (s) => D.dims.sku[D.skuOf[s]] },
    { key: "region", label: "Region", w: "130px", render: (s) => D.dims.region[D.reg[s]] },
    { key: "fam", label: "Family", w: "minmax(140px,1.4fr)", render: (s) => D.dims.family[D.fam[s]] },
    { key: "cust", label: "Customer", w: "minmax(130px,1.2fr)", render: (s) => D.dims.customer[D.cust[s]] ?? "" },
    { key: "cls", label: "Class", w: "100px", render: (s) => D.dims.cls[D.cls[s]] ?? "" },
    { key: "cycle", label: "Ordering cycle", w: "130px", render: (s) => D.dims.cycle[D.raw.series.cycle12[s]] ?? "" },
    { key: "zero", label: "Zero, 12m", w: "80px", align: "r", sort: (a, b) => D.raw.series.zero12[a] - D.raw.series.zero12[b], render: (s) => fmtPct(D.raw.series.zero12[s], 0) },
    { key: "mean", label: "Per month", w: "84px", align: "r", sort: (a, b) => D.last12[a] - D.last12[b], render: (s) => fmtInt(D.last12[s] / 12) },
    { key: "lost", label: "Status", w: "130px", render: (s) => (D.raw.series.lostAcct[s] ? "Lost account" : D.raw.series.switches[s] > 1 ? "Customer switch" : D.raw.skus.statuses[D.raw.skus.status[D.skuOf[s]]] ?? "") },
  ];
  const crumbs = [["All", () => clear()] as const, ...(filters.family.length ? [[D.dims.family[filters.family[0]], () => setFilters({ sku: [], region: [], customer: [] })] as const] : []),
    ...(filters.sku.length ? [[D.dims.sku[filters.sku[0]], () => setFilters({ region: [], customer: [] })] as const] : []), ...(filters.region.length ? [[D.dims.region[filters.region[0]], () => setFilters({ customer: [] })] as const] : [])];
  const tone = (v: number) => (v >= 1 ? tintTone("--fam-0", Math.min(0.75, (v - 1) * 2.4)) : tintTone("--fam-4", Math.min(0.75, (1 - v) * 2.4)));
  const zmax = Math.max(0.01, ...zero);
  return (
    <>
      <PageHead title="Demand explorer" sub="Drill from family to SKU to region to customer with the shared filters. Seasonality, zero months, ordering cycles and lifecycle for whatever is in scope." />
      <div className="stats">
        <Stat label="Series in scope" value={sel.n} fmt={fmtInt} sub={`of ${fmtInt(D.S)} SKU-region series`} />
        <Stat label="Last 12 months" value={last12} fmt={(v) => fmtCompact(v, 2)} delta={last12 / prev12 - 1} vs="vs previous 12 months" />
        <Stat label="Zero-order months, last 12" value={zAll} fmt={(v) => fmtPct(v, 0)} sub="months with no order, kept as zero" />
        <Stat label="Ordering cycles" value={cyc.filter((v) => v > 0).length} fmt={(v) => String(Math.round(v))} sub="distinct cycles among the series in scope" />
      </div>
      <Card title="Monthly demand and shipments" sub="Unconstrained demand against what was shipped. Pins mark events from the calendar." tools={<RangePresets D={D} hist />}>
        <TimeChart label="Monthly demand" months={D.months} range={hr} height={300} lines={lines} pins={pins} onBrush={(a, b) => setRange([a, b])} onReset={() => setRange(null)} />
        <div style={{ marginTop: 12 }}><Legend items={[{ label: "Demand, stockouts corrected", color: "var(--text)" }, { label: "Shipped", color: "var(--text-3)" }]} /></div>
      </Card>
      <div className="grid">
        <Card className="s7" title={`Drill down by ${level === "sku" ? "SKU" : level}`} sub="Pick a row to go one level deeper. Sort on any column."
          tools={<div style={{ display: "flex", gap: 4, alignItems: "center" }}>{crumbs.map(([l, f], i) => <button key={i} className="btn ghost" onClick={f}>{i ? "/ " : ""}{l}</button>)}</div>} pad={false}>
          <VTable rows={drill} cols={drillCols} height={344} onRow={(r) => pick(r.key)} />
        </Card>
        <Card className="s5" title="Seasonality" sub="Each month against its own year's average, 1.00 is an average month.">
          <Heat rows={seas.years} cols={Array.from({ length: 12 }, (_, k) => monthName(k))} values={seas.grid} tone={tone} fmt={(v) => v.toFixed(2).replace(/^0/, "")} rowW={44} cellH={30}
            title={(r, c, v) => `${seas.years[r]} ${monthName(c)}: ${v.toFixed(2)}`} />
        </Card>
      </div>
      <div className="grid">
        <Card className="s4" title="Zero months by calendar month" sub="Share of SKU-region months with no order.">
          <div style={{ display: "grid", gridTemplateColumns: "repeat(12, 1fr)", gap: 6, alignItems: "end", height: 150 }}>
            {zero.map((v, k) => (
              <div key={k} style={{ display: "flex", flexDirection: "column", justifyContent: "flex-end", alignItems: "center", height: "100%", gap: 4 }} title={`${monthName(k)}: ${fmtPct(v, 1)}`}>
                <span className="mono small muted">{(v * 100).toFixed(0)}</span>
                <div style={{ width: "100%", height: `${(v / zmax) * 100}%`, minHeight: 2, background: "var(--text-3)", borderRadius: 2, transition: "height 420ms var(--ease)" }} />
                <span className="mono small muted">{monthName(k)[0]}</span>
              </div>
            ))}
          </div>
        </Card>
        <Card className="s4" title="Ordering cycle" sub="Cycle of each series over the last 12 months.">
          <BarList aColor="var(--text-2)" rows={D.dims.cycle.map((c, i) => ({ key: i, label: c, a: cyc[i], vv: fmtInt(cyc[i]) })).filter((r) => r.a > 0)} />
        </Card>
        <Card className="s4" title="Powertrain" sub="Last 19 months against the next 19, EV against combustion.">
          <BarList rows={pw.map((r) => ({ key: r.key, label: r.label, a: r.hist, b: r.fc, vv: <span className={r.fc >= r.hist ? "pos" : "neg"}>{fmtPct(r.fc / r.hist - 1, 0, true)}</span> }))} />
        </Card>
      </div>
      <Card title="Series profile" sub="Every SKU-region in scope. Select a row to filter to that series." pad={false}>
        <VTable rows={rows} cols={profCols} height={380} onRow={(s) => setFilters({ sku: [D.skuOf[s]], region: [D.reg[s]] })} />
      </Card>
    </>
  );
  void famColor; void Empty;
}

// ================================================================================================================
// Anomaly monitor
// ================================================================================================================
const DEFAULT_CATS = ["Supply constraint", "Real demand", "Structural change", "Data error", "Unexplained"];
export function Anomalies({ D, sel }: VP) {
  const t = D.raw.anomalies;
  const [range, setRange] = useRange(D);
  const hr: [number, number] = [range[0], Math.min(range[1], D.nH - 1)];
  const [cats, setCats] = useState<string[]>(DEFAULT_CATS);
  const [search, setSearch] = useState("");
  const keep = useMemo(() => maskOfAnomalies(D, sel, t), [D, sel, t]);
  const h = histTotals(D, sel);
  const inCat = (i: number) => cats.includes(t.cats[t.cat[i]]);
  const stats = useMemo(() => {
    let n = 0, err = 0, real = 0, unx = 0, wide = 0;
    for (let i = 0; i < t.n; i++) {
      if (keep[i] === 2) { wide++; continue; }
      if (keep[i] !== 1) continue;
      n++; if (t.err[i]) err++; else real++; if (t.cats[t.cat[i]] === "Unexplained") unx++;
    }
    return { n, err, real, unx, wide };
  }, [keep, t]);
  const idx = useMemo(() => { const o: number[] = []; for (let i = 0; i < t.n; i++) if (keep[i] === 1 && inCat(i)) o.push(i); return o; }, [keep, cats, t]);  // eslint-disable-line react-hooks/exhaustive-deps
  const wideRows = useMemo(() => { const o: number[] = []; for (let i = 0; i < t.n; i++) if (keep[i] === 2) o.push(i); return o; }, [keep, t]);
  const counts = useMemo(() => cats.map((c) => { const v = new Float64Array(D.nH); for (const i of idx) if (t.cats[t.cat[i]] === c && t.m[i] >= 0 && t.m[i] < D.nH) v[t.m[i]]++; return { id: c, label: c, color: CAT_COLOR[c] ?? "var(--text-3)", v }; }), [cats, idx, D, t]);
  const byType = useMemo(() => { const m = new Map<string, { c: string; n: number }>(); for (const i of idx) { const k = `${t.cats[t.cat[i]]}|${t.types[t.type[i]]}`; const e = m.get(k) ?? { c: t.cats[t.cat[i]], n: 0 }; e.n++; m.set(k, e); } return [...m.entries()].map(([k, v]) => ({ k, label: k.split("|")[1], c: v.c, n: v.n })).sort((a, b) => b.n - a.n).slice(0, 14); }, [idx, t]);
  const single = sel.n <= 6;
  const marks: TMark[] = single ? idx.filter((i) => t.m[i] >= 0 && t.m[i] < D.nH).map((i) => ({ m: t.m[i], y: h.dem[t.m[i]], color: CAT_COLOR[t.cats[t.cat[i]]] ?? "var(--text-3)", r: 5, label: `${t.types[t.type[i]]}: ${t.reason[i]} (${t.actions[t.action[i]]})` })) : [];
  const lines: TLine[] = [{ id: "ship", label: "Shipped", y: h.ship, color: "var(--text-3)", w: 1.25 }, { id: "dem", label: "Demand, stockouts corrected", y: h.dem, color: "var(--text)", w: 1.9 }];
  const tbl = useMemo(() => { const n = search.trim().toLowerCase(); return n ? idx.filter((i) => `${t.types[t.type[i]]} ${t.reason[i]} ${D.dims.sku[t.sku[i]] ?? ""} ${t.actions[t.action[i]]}`.toLowerCase().includes(n)) : idx; }, [idx, search, t, D]);
  const cols: Col<number>[] = [
    { key: "date", label: "Date", w: "76px", sort: (a, b) => t.m[a] - t.m[b], render: (i) => D.months[t.m[i]] ?? "" },
    { key: "sku", label: "SKU", w: "84px", render: (i) => D.dims.sku[t.sku[i]] ?? "" },
    { key: "region", label: "Region", w: "124px", render: (i) => D.dims.region[t.region[i]] ?? "" },
    { key: "cat", label: "Category", w: "164px", render: (i) => <CatPill c={t.cats[t.cat[i]]} /> },
    { key: "type", label: "Type", w: "minmax(150px,1.2fr)", render: (i) => t.types[t.type[i]] },
    { key: "obs", label: "Observed", w: "76px", align: "r", sort: (a, b) => t.obs[a] - t.obs[b], render: (i) => (t.obs[i] == null ? "" : fmtInt(t.obs[i])) },
    { key: "exp", label: "Expected", w: "76px", align: "r", sort: (a, b) => t.exp[a] - t.exp[b], render: (i) => (t.exp[i] == null ? "" : fmtInt(t.exp[i])) },
    { key: "reason", label: "Reason", w: "minmax(200px,2fr)", render: (i) => t.reason[i] },
    { key: "action", label: "Action", w: "minmax(160px,1.2fr)", render: (i) => t.actions[t.action[i]] },
  ];
  const wcols: Col<number>[] = [
    { key: "date", label: "Date", w: "76px", render: (i) => D.months[t.m[i]] ?? "" }, { key: "cat", label: "Category", w: "150px", render: (i) => <CatPill c={t.cats[t.cat[i]]} /> },
    { key: "type", label: "Type", w: "minmax(120px,1fr)", render: (i) => t.types[t.type[i]] }, { key: "reason", label: "Reason", w: "minmax(180px,2fr)", render: (i) => t.reason[i] },
  ];
  const toggle = (c: string) => setCats(cats.includes(c) ? cats.filter((x) => x !== c) : [...cats, c]);
  return (
    <>
      <PageHead title="Anomaly monitor" sub="Every flagged point, split into data errors that were fixed and real events that were kept and modelled or left out of the training target. Markers sit on the demand of the selection." />
      <div className="stats">
        <Stat label="Register entries in scope" value={stats.n} fmt={fmtInt} sub={<>plus <b>{stats.wide}</b> series-wide events</>} />
        <Stat label="Data errors, fixed" value={stats.err} fmt={fmtInt} sub="unit, price, revenue, duplicate and date errors" />
        <Stat label="Real events" value={stats.real} fmt={fmtInt} sub="stockouts, spikes, dips and structural changes" />
        <Stat label="Unexplained dips" value={stats.unx} fmt={fmtInt} sub="kept as demand, listed for review" />
      </div>
      <Card title={single ? "Demand with flagged points" : "Demand and flagged months"} sub={single ? "Each marker is a flagged month of the selected series. Hover for type, reason and action." : "Bars count flagged SKU-region months. Select one SKU and one region to see each flag on its own series."}
        tools={<RangePresets D={D} hist />}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
          {(t.cats as string[]).map((c) => <button key={c} className="chip" data-on={cats.includes(c)} onClick={() => toggle(c)} aria-pressed={cats.includes(c)}><span className="dot" style={{ background: CAT_COLOR[c] ?? "var(--text-3)" }} />{c}</button>)}
        </div>
        <TimeChart label="Demand with flagged points" months={D.months} range={hr} height={single ? 340 : 240} lines={lines} marks={marks} onBrush={(a, b) => setRange([a, b])} onReset={() => setRange(null)} />
        {!single && <TimeBars label="Flagged SKU-region months per month" months={D.months} range={hr} height={180} stacks={counts} yFmt={(v) => fmtInt(v)} />}
        <div style={{ marginTop: 12 }}><Legend items={[...cats.map((c) => ({ label: c, color: CAT_COLOR[c], kind: "sq" as const }))]} /></div>
      </Card>
      <div className="grid">
        <Card className="s5" title="Entries by type" sub="The fourteen most frequent types in scope."><BarList aColor="var(--text-2)" rows={byType.map((r) => ({ key: r.k, label: r.label, color: CAT_COLOR[r.c], a: r.n, vv: fmtInt(r.n) }))} /></Card>
        <Card className="s7" title="Series-wide events" sub="Market entry, capacity step, strike, pre-buy, COVID, master data and lifecycle." pad={false}>
          <VTable rows={wideRows} cols={wcols} height={404} />
        </Card>
      </div>
      <Card title="Register" sub={`${fmtInt(tbl.length)} entries. Type, reason and action for each.`} pad={false}
        tools={<input className="inp" placeholder="Search the register" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search the register" />}>
        <VTable rows={tbl} cols={cols} height={400} />
      </Card>
    </>
  );
  void Empty;
}
