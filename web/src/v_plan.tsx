import { X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Data, Sel, fcTotals, histTotals, quarterOf } from "./data";
import { BarList, Col, LineXY, TBand, TLine, TimeChart, VTable } from "./charts";
import { RangePresets, VP, eventPins, useRange } from "./common";
import { download, famColor, fmtCompact, fmtInt, fmtMonth, fmtPct, fmtUsd, toCsv, useSize } from "./lib";
import { useUI } from "./store";
import { Card, Empty, Legend, PageHead, Seg, Stat } from "./ui";
import { METHOD } from "./v_forecast";

const IND_LABEL = (n: string) => n.replace(/_/g, " ").replace("Pct", "%");
const WHATIF_INDS = ["ISM_Manufacturing_PMI", "New_Vehicle_Orders_Index", "Auto_Production_YoY_Pct", "Fuel_Price_Index", "Industrial_Util_Rate_Pct", "Vehicle_Inventory_Days"];

// ================================================================================================================
// What-if: shift an indicator and see the forecast move through each family's measured sensitivity and lead
// ================================================================================================================
export function WhatIf({ D, sel }: VP) {
  const dr = D.raw.drivers, sens = dr.sens, nF = D.nF, nH = D.nH;
  const [ind, setInd] = useState(WHATIF_INDS[0]);
  const [shock, setShock] = useState(-3);
  const [start, setStart] = useState(0);
  const [mode, setMode] = useState<"own" | "led">("own");
  const f = fcTotals(D, sel), h = histTotals(D, sel);
  const nFam = D.dims.family.length;
  const fam = useMemo(() => {
    const p = new Float64Array(nFam * nF), r = new Float64Array(nFam * nF);
    for (let s = 0; s < D.S; s++) { if (!sel.mask[s]) continue; const k = D.fam[s] * nF; for (let m = 0; m < nF; m++) { p[k + m] += D.A.f_p50[s * nF + m]; r[k + m] += D.A.f_rev50[s * nF + m]; } }
    return { p, r };
  }, [D, sel, nF, nFam]);
  const ii = dr.indicators.indexOf(ind);
  const par = useMemo(() => Array.from({ length: nFam }, (_, k) => { for (let i = 0; i < sens.lag.length; i++) if (sens.family[i] === k + 1 && sens.ind[i] === ii) return { el: sens.elasticity[i] as number, lag: sens.lag[i] as number, lead: !!sens.leading[i] }; return { el: 0, lag: 0, lead: false }; }), [sens, ii, nFam]);
  const sc = useMemo(() => {
    const base = new Float64Array(nF), scen = new Float64Array(nF);
    const byFam = Array.from({ length: nFam }, () => ({ b: 0, s: 0, rev: 0 }));
    let revImpact = 0;
    for (let k = 0; k < nFam; k++) {
      const q = par[k], el = mode === "led" && !q.lead ? 0 : q.el;
      for (let m = 0; m < nF; m++) {
        const mult = m >= start + q.lag ? Math.exp(el * shock) : 1, p = fam.p[k * nF + m];
        base[m] += p; scen[m] += p * mult; byFam[k].b += p; byFam[k].s += p * mult; revImpact += fam.r[k * nF + m] * (mult - 1);
      }
    }
    return { base, scen, byFam, revImpact };
  }, [fam, par, shock, start, mode, nF, nFam]);
  const tb = sc.base.reduce((a, b) => a + b, 0), ts = sc.scen.reduce((a, b) => a + b, 0);
  const demA = new Float64Array(D.M).fill(NaN), baseA = new Float64Array(D.M).fill(NaN), scenA = new Float64Array(D.M).fill(NaN);
  for (let i = 0; i < nH; i++) demA[i] = h.dem[i];
  for (let m = 0; m < nF; m++) { baseA[nH + m] = sc.base[m]; scenA[nH + m] = sc.scen[m]; }
  baseA[nH - 1] = h.dem[nH - 1]; scenA[nH - 1] = h.dem[nH - 1];
  const rows = useMemo(() => D.dims.family.map((n, k) => ({ k, n, b: sc.byFam[k].b, s: sc.byFam[k].s, el: par[k].el, lag: par[k].lag })).filter((r) => r.b > 0), [D, sc, par]);
  const cols: Col<(typeof rows)[number]>[] = [
    { key: "n", label: "Family", w: "minmax(160px,1.6fr)", render: (r) => r.n }, { key: "b", label: "Base", w: "100px", align: "r", sort: (a, b) => a.b - b.b, render: (r) => fmtInt(r.b) },
    { key: "s", label: "Scenario", w: "100px", align: "r", sort: (a, b) => a.s - b.s, render: (r) => fmtInt(r.s) },
    { key: "c", label: "Change", w: "80px", align: "r", sort: (a, b) => a.s / a.b - b.s / b.b, render: (r) => <span className={r.s >= r.b ? "pos" : "neg"}>{fmtPct(r.s / r.b - 1, 1, true)}</span> },
    { key: "e", label: "Per point", w: "84px", align: "r", render: (r) => fmtPct(r.el, 1, true) }, { key: "l", label: "Lead", w: "64px", align: "r", render: (r) => `${r.lag} mo` },
  ];
  return (
    <>
      <PageHead title="What-if: macro shock" sub="Shift an indicator from a chosen month and watch the forecast move through each family's measured sensitivity and lead. Linear in log demand, with sensitivities measured outside the pandemic months." />
      <div className="grid">
        <Card className="s4" title="Scenario">
          <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
            <div className="field"><label htmlFor="wi-ind">Indicator</label><select id="wi-ind" className="sel" value={ind} onChange={(e) => setInd(e.target.value)}>{WHATIF_INDS.map((n) => <option key={n} value={n}>{IND_LABEL(n)}</option>)}</select></div>
            <div className="field"><label htmlFor="wi-shock">Shock, in indicator points: <b className="num" style={{ color: "var(--text)" }}>{shock > 0 ? "+" : ""}{shock.toFixed(1)}</b></label>
              <input id="wi-shock" type="range" min={-10} max={10} step={0.5} value={shock} onChange={(e) => setShock(+e.target.value)} /></div>
            <div className="field"><label htmlFor="wi-start">Shock starts</label><select id="wi-start" className="sel" value={start} onChange={(e) => setStart(+e.target.value)}>{D.months.slice(nH).map((m, i) => <option key={m} value={i}>{fmtMonth(m)}</option>)}</select></div>
            <div className="field"><span className="lab">Which sensitivities</span>
              <Seg label="Sensitivities" value={mode} onChange={setMode} options={[{ value: "own", label: "Every family" }, { value: "led", label: "Led by this indicator" }]} /></div>
            <p className="note" style={{ marginTop: 0 }}>Indicators move together, so every family's own estimate is the broad view. The second option shocks only the families whose strongest lead is this indicator.</p>
          </div>
        </Card>
        <div className="s8" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="stats" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
            <Stat label="Base 19-month forecast" value={tb} fmt={(v) => fmtCompact(v, 2)} sub="P50, units" />
            <Stat label="Scenario" value={ts} fmt={(v) => fmtCompact(v, 2)} delta={ts / tb - 1} vs="vs base" />
            <Stat label="Revenue impact" value={sc.revImpact} fmt={(v) => fmtUsd(v, 2)} sub="at forecast list prices" />
          </div>
          <Card title={`${IND_LABEL(ind)} ${shock > 0 ? "+" : ""}${shock.toFixed(1)} points from ${fmtMonth(D.months[nH + start])}`} sub="Base forecast against the scenario, with the last two years of demand for context.">
            <TimeChart label="Scenario against base" months={D.months} range={[nH - 24, D.M - 1]} cut={nH} height={300}
              lines={[{ id: "d", label: "Demand", y: demA, color: "var(--text)", w: 1.9, to: nH - 1 }, { id: "b", label: "Base P50", y: baseA, color: "var(--text-2)", w: 1.5, dash: "5 4", from: nH - 1, tipFrom: nH }, { id: "s", label: "Scenario", y: scenA, color: "var(--accent)", w: 2.4, from: nH - 1, tipFrom: nH, end: "Scenario" }]} />
            <div style={{ marginTop: 12 }}><Legend items={[{ label: "Demand", color: "var(--text)" }, { label: "Base P50", color: "var(--text-2)", kind: "dash" }, { label: "Scenario", color: "var(--accent)" }]} /></div>
          </Card>
        </div>
      </div>
      <Card title="Impact by family" sub="Sorted on any column." pad={false}><VTable rows={rows} cols={cols} height={300} /></Card>
    </>
  );
}

// ================================================================================================================
// Procurement plan (P90)
// ================================================================================================================
function QuarterStack({ quarters, fams, p90, p50, labels }: { quarters: string[]; fams: number[]; p90: number[][]; p50: number[]; labels: string[] }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hi, setHi] = useState<number | null>(null);
  const h = 300, m = { l: 56, r: 16, t: 16, b: 32 }, iw = Math.max(60, w - m.l - m.r), ih = h - m.t - m.b;
  const tot = p90.map((r) => r.reduce((a, b) => a + b, 0)), mx = Math.max(1, ...tot) * 1.08, bw = Math.min(72, iw / quarters.length - 16);
  const x = (i: number) => m.l + ((i + 0.5) / quarters.length) * iw, y = (v: number) => m.t + ih - (v / mx) * ih;
  const step = (() => { const raw = mx / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; })();
  const ticks = Array.from({ length: Math.floor(mx / step) + 1 }, (_, i) => i * step);
  return (
    <div className="chart" ref={ref} style={{ height: h }}>
      {w > 0 && (
        <svg width={w} height={h} role="img" aria-label="P90 units by quarter and family">
          {ticks.map((t) => <g key={t}><line className="gl" x1={m.l} x2={m.l + iw} y1={y(t)} y2={y(t)} /><text className="ax" x={m.l - 10} y={y(t) + 4} textAnchor="end">{fmtCompact(t, 1)}</text></g>)}
          {quarters.map((q, i) => {
            let acc = 0;
            return (
              <g key={q} opacity={hi !== null && hi !== i ? 0.5 : 1} onPointerEnter={() => setHi(i)} onPointerLeave={() => setHi(null)}>
                {fams.map((f, k) => { const v = p90[i][k]; const y1 = y(acc + v), hh = y(acc) - y(acc + v); acc += v; return v > 0 ? <rect key={k} x={x(i) - bw / 2} y={y1} width={bw} height={hh} fill={famColor(f)} /> : null; })}
                <line x1={x(i) - bw / 2 - 4} x2={x(i) + bw / 2 + 4} y1={y(p50[i])} y2={y(p50[i])} stroke="var(--text)" strokeWidth="2" />
                <text className="ax hi" x={x(i)} y={h - 10} textAnchor="middle">{q}</text>
                <rect x={x(i) - bw / 2 - 8} y={m.t} width={bw + 16} height={ih} fill="transparent" />
              </g>
            );
          })}
        </svg>
      )}
      {hi !== null && (
        <div className="tip" style={{ top: 12, left: Math.min(w - 220, x(hi) + bw / 2 + 12) }}>
          <div className="th">{quarters[hi]}</div>
          {fams.map((f, k) => p90[hi][k] > 0 && <div className="tr2" key={k}><span><i style={{ background: famColor(f) }} />{labels[k]}</span><b>{fmtInt(p90[hi][k])}</b></div>)}
          <div className="tn">P90 {fmtInt(tot[hi])} against P50 {fmtInt(p50[hi])}</div>
        </div>
      )}
    </div>
  );
}

export function Procurement({ D, sel }: VP) {
  const nF = D.nF, nH = D.nH, setF = useUI((s) => s.setFilters);
  const quarters = useMemo(() => { const q: string[] = []; for (let m = 0; m < nF; m++) { const k = quarterOf(D.months[nH + m]); if (!q.includes(k)) q.push(k); } return q; }, [D, nF, nH]);
  const qi = (m: number) => quarters.indexOf(quarterOf(D.months[nH + m]));
  const nFam = D.dims.family.length;
  const agg = useMemo(() => {
    const p90 = quarters.map(() => new Array(nFam).fill(0)), p50 = new Array(quarters.length).fill(0), rows: { s: number; p50: number; p90: number; v90: number; v50: number }[] = [];
    let u90 = 0, u50 = 0, v90 = 0, v50 = 0;
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      let a = 0, b = 0, c = 0, d = 0;
      for (let m = 0; m < nF; m++) {
        const e = D.A.f_p50[s * nF + m], g = D.A.f_p90[s * nF + m], q = qi(m);
        p90[q][D.fam[s]] += g; p50[q] += e; a += e; b += g; c += D.A.f_rev90[s * nF + m]; d += D.A.f_rev50[s * nF + m];
      }
      u50 += a; u90 += b; v90 += c; v50 += d;
      if (b > 0) rows.push({ s, p50: a, p90: b, v90: c, v50: d });
    }
    return { p90, p50, rows: rows.sort((x, y) => y.v90 - x.v90), u90, u50, v90, v50 };
  }, [D, sel, quarters]);  // eslint-disable-line react-hooks/exhaustive-deps
  const famsUsed = D.dims.family.map((_, i) => i).filter((i) => agg.p90.some((r) => r[i] > 0));
  const cols: Col<(typeof agg.rows)[number]>[] = [
    { key: "sku", label: "SKU", w: "84px", render: (r) => D.dims.sku[D.skuOf[r.s]] }, { key: "region", label: "Region", w: "130px", render: (r) => D.dims.region[D.reg[r.s]] },
    { key: "fam", label: "Family", w: "minmax(150px,1fr)", render: (r) => D.dims.family[D.fam[r.s]] },
    { key: "p50", label: "P50", w: "84px", align: "r", sort: (a, b) => a.p50 - b.p50, render: (r) => fmtInt(r.p50) }, { key: "p90", label: "P90", w: "84px", align: "r", sort: (a, b) => a.p90 - b.p90, render: (r) => fmtInt(r.p90) },
    { key: "buf", label: "Buffer", w: "84px", align: "r", sort: (a, b) => a.p90 - a.p50 - (b.p90 - b.p50), render: (r) => fmtInt(r.p90 - r.p50) },
    { key: "v", label: "P90 value", w: "110px", align: "r", sort: (a, b) => a.v90 - b.v90, render: (r) => "$" + fmtInt(r.v90) },
  ];
  const csv = () => {
    const out: unknown[][] = [];
    for (const r of agg.rows) { const q = quarters.map(() => [0, 0]); for (let m = 0; m < nF; m++) { const i = qi(m); q[i][0] += D.A.f_p50[r.s * nF + m]; q[i][1] += D.A.f_p90[r.s * nF + m]; } quarters.forEach((qn, i) => out.push([D.dims.family[D.fam[r.s]], D.dims.sku[D.skuOf[r.s]], D.dims.region[D.reg[r.s]], qn, q[i][0], q[i][1], q[i][1] - q[i][0]])); }
    download("procurement_plan_p90.csv", toCsv(["Product_Family", "SKU_ID", "Region", "Quarter", "P50", "P90", "Safety_Buffer"], out));
  };
  return (
    <>
      <PageHead title="Procurement plan, P90" sub="Plan to the P90 forecast to cover nine months in ten. The safety buffer is P90 minus P50. Values are at selling price, because standard cost is not in the data. SKU-level buffers add up to an upper bound; the portfolio buffer is much smaller." />
      <div className="stats">
        <Stat label="P90 units, 19 months" value={agg.u90} fmt={(v) => fmtCompact(v, 2)} sub="sum of SKU-region P90" />
        <Stat label="Safety buffer" value={agg.u90 - agg.u50} fmt={(v) => fmtCompact(v, 2)} sub={<><b>{fmtPct(agg.u90 / agg.u50 - 1, 0)}</b> above P50</>} />
        <Stat label="P90 value" value={agg.v90} fmt={(v) => fmtUsd(v, 2)} sub="at selling price" />
        <Stat label="Buffer value" value={agg.v90 - agg.v50} fmt={(v) => fmtUsd(v, 2)} sub="P90 value minus P50 value" />
      </div>
      <Card title="P90 units by quarter and family" sub="Stacked columns are P90; the bar across each column is P50." tools={<button className="btn" onClick={csv}>Download quarterly plan</button>}>
        <QuarterStack quarters={quarters} fams={famsUsed} p90={agg.p90.map((r) => famsUsed.map((i) => r[i]))} p50={agg.p50} labels={famsUsed.map((i) => D.dims.family[i])} />
        <div style={{ marginTop: 12 }}><Legend items={famsUsed.map((i) => ({ label: D.dims.family[i], color: famColor(i), kind: "sq" as const }))} /></div>
      </Card>
      <Card title="SKU-region plan, highest value first" sub="Select a row to filter to that series." pad={false}>
        <VTable rows={agg.rows} cols={cols} height={400} onRow={(r) => setF({ sku: [D.skuOf[r.s]], region: [D.reg[r.s]] })} />
      </Card>
    </>
  );
}

// ================================================================================================================
// Lifecycle: launches and end of life
// ================================================================================================================
function skuSeries(D: Data, sku: number): Float64Array {
  const a = new Float64Array(D.nH);
  for (let s = 0; s < D.S; s++) if (D.skuOf[s] === sku) for (let m = 0; m < D.nH; m++) { const v = D.A.h_dem[s * D.nH + m]; if (v === v) a[m] += v; }
  return a;
}
export function Lifecycle({ D }: VP) {
  const lc = D.raw.lifecycle, fs = D.raw.facts.forecast, nH = D.nH;
  const pairs = useMemo(() => {
    const g = new Map<string, number[]>();
    for (let i = 0; i < lc.n; i++) g.set(lc.pair[i], [...(g.get(lc.pair[i]) ?? []), i]);
    return [...g.entries()].map(([pair, ix]) => {
      const [pred, succ] = pair.split("->").map((x: string) => x.trim()), pi = D.dims.sku.indexOf(pred), si = D.dims.sku.indexOf(succ);
      const mk = (role: string) => { const y = new Float64Array(D.M).fill(NaN); for (const i of ix) if (lc.role[i] === role && lc.m[i] >= 0) y[lc.m[i]] = lc.p50[i]; return y; };
      const hist = skuSeries(D, pi), yh = new Float64Array(D.M).fill(NaN); for (let m = 0; m < nH; m++) yh[m] = hist[m];
      const pf = mk("predecessor"), sf = mk("successor");
      if (Number.isFinite(pf[nH]) ) pf[nH - 1] = hist[nH - 1];
      return { pair, pred, succ, pi, si, yh, pf, sf, launch: D.months.indexOf(lc.launch[ix[0]]), eol: D.months.indexOf(lc.eol[ix[0]]) };
    });
  }, [D, lc, nH]);
  const ramp = fs.launch_ramp ? Object.entries(fs.launch_ramp as Record<string, number>).map(([k, v]) => [+k, +v] as [number, number]).sort((a, b) => a[0] - b[0]) : [];
  const down = fs.rundown_curve ? Object.entries(fs.rundown_curve as Record<string, number>).map(([k, v]) => [+k, +v] as [number, number]).sort((a, b) => a[0] - b[0]) : [];
  const sk = D.raw.skus;
  const rows = useMemo(() => { const o: number[] = []; for (let i = 0; i < sk.n; i++) if (sk.statuses[sk.status[i]] !== "Active" || sk.replaces[i] >= 0) o.push(i); return o; }, [sk]);
  const cols: Col<number>[] = [
    { key: "sku", label: "SKU", w: "84px", render: (i) => sk.id[i] }, { key: "fam", label: "Family", w: "minmax(150px,1fr)", render: (i) => D.dims.family[sk.family[i]] },
    { key: "desc", label: "Description", w: "minmax(200px,2fr)", render: (i) => sk.desc[i] }, { key: "pw", label: "Powertrain", w: "100px", render: (i) => D.dims.powertrain[sk.powertrain[i]] },
    { key: "st", label: "Status", w: "130px", render: (i) => sk.statuses[sk.status[i]] }, { key: "l", label: "Launch", w: "76px", render: (i) => sk.effLaunch[i] }, { key: "e", label: "EOL", w: "76px", render: (i) => sk.effEol[i] },
    { key: "r", label: "Replaces", w: "84px", render: (i) => (sk.replaces[i] >= 0 ? sk.id[sk.replaces[i]] : "") },
  ];
  return (
    <>
      <PageHead title="Lifecycle: launches and EOL" sub={`${pairs.length} SKUs reach end of life in the forecast window and ${pairs.length} successors launch with no history. Successors take the predecessor's level times a launch ramp learned from past replacements; nothing is forecast after an EOL date.`} />
      <div className="grid">
        {pairs.map((p) => (
          <Card key={p.pair} className="s4" title={`${p.pred} to ${p.succ}`} sub={`${D.raw.skus.desc[p.pi]} replaced by ${D.dims.powertrain[sk.powertrain[p.si]]} successor, launch ${fmtMonth(D.months[p.launch])}, predecessor EOL ${fmtMonth(D.months[p.eol])}`}>
            <TimeChart label={`${p.pred} to ${p.succ}`} months={D.months} range={[nH - 24, D.M - 1]} cut={nH} height={260}
              pins={[...(p.launch >= 0 ? [{ id: "l" + p.pair, from: p.launch, to: p.launch, label: `${p.succ} launch` }] : []), ...(p.eol >= 0 ? [{ id: "e" + p.pair, from: p.eol, to: p.eol, label: `${p.pred} EOL` }] : [])]}
              lines={[{ id: "h", label: `${p.pred} history`, y: p.yh, color: "var(--text)", w: 1.9, to: nH - 1 }, { id: "pf", label: `${p.pred} forecast`, y: p.pf, color: "var(--text-2)", w: 1.75, dash: "5 4", from: nH - 1, tipFrom: nH },
                { id: "sf", label: `${p.succ} forecast`, y: p.sf, color: "var(--accent)", w: 2.25, from: nH, end: p.succ }]} />
          </Card>
        ))}
      </div>
      <div className="grid">
        <Card className="s6" title="Launch ramp" sub="Successor level against the predecessor's, by months since launch. Learned from the past replacements.">
          {ramp.length ? <LineXY label="Launch ramp" xs={ramp.map((r) => r[0])} series={[{ id: "r", label: "Successor / predecessor", y: ramp.map((r) => r[1]), color: "var(--accent)" }]} yFmt={(v) => v.toFixed(1)} xFmt={(v) => `${v}`} ref0={1} /> : <Empty>No ramp in the forecast summary</Empty>}
        </Card>
        <Card className="s6" title="Run-down before end of life" sub="Predecessor level against its prior level, in the months before EOL.">
          {down.length ? <LineXY label="Run-down" xs={down.map((r) => r[0])} series={[{ id: "d", label: "Predecessor / prior level", y: down.map((r) => r[1]), color: "var(--text)" }]} yFmt={(v) => v.toFixed(2)} xFmt={(v) => `${v}`} ref0={1} /> : <Empty>No run-down in the forecast summary</Empty>}
        </Card>
      </div>
      <Card title="SKUs with lifecycle events" sub="Not active, or replacing another SKU." pad={false}><VTable rows={rows} cols={cols} height={320} /></Card>
    </>
  );
}

// ================================================================================================================
// Planner exceptions
// ================================================================================================================
const REVIEW_KEY = "celeris-reviewed";
const loadReviewed = (): string[] => { try { return JSON.parse(localStorage.getItem(REVIEW_KEY) ?? "[]"); } catch { return []; } };
export function Exceptions({ D, sel }: VP) {
  const ex = D.raw.exceptions;
  const [types, setTypes] = useState<number[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  const [rev, setRev] = useState<string[]>(loadReviewed);
  const key = (i: number) => `${ex.sku[i]}|${ex.s[i]}|${ex.type[i]}`;
  const toggleRev = (i: number) => { const k = key(i), n = rev.includes(k) ? rev.filter((x) => x !== k) : [...rev, k]; setRev(n); try { localStorage.setItem(REVIEW_KEY, JSON.stringify(n)); } catch { /* private mode */ } };
  const idx = useMemo(() => { const o: number[] = []; for (let i = 0; i < ex.n; i++) if (sel.mask[ex.s[i]] && (!types.length || types.includes(ex.type[i]))) o.push(i); return o.sort((a, b) => ex.priority[a] - ex.priority[b] || ex.units[b] - ex.units[a]); }, [ex, sel, types]);
  const per = useMemo(() => ex.types.map((t: string, k: number) => { let n = 0, u = 0; for (let i = 0; i < ex.n; i++) if (sel.mask[ex.s[i]] && ex.type[i] === k) { n++; u += ex.units[i]; } return { t, k, n, u }; }).filter((r: any) => r.n > 0).sort((a: any, b: any) => b.u - a.u), [ex, sel]);
  const cols: Col<number>[] = [
    { key: "p", label: "Priority", w: "72px", sort: (a, b) => ex.priority[b] - ex.priority[a], render: (i) => <span className="pill"><i style={{ background: ex.priority[i] === 1 ? "var(--accent)" : "var(--text-3)" }} />P{ex.priority[i]}</span> },
    { key: "t", label: "Type", w: "minmax(170px,1.2fr)", render: (i) => ex.types[ex.type[i]] }, { key: "sku", label: "SKU", w: "84px", render: (i) => D.dims.sku[ex.sku[i]] },
    { key: "r", label: "Region", w: "124px", render: (i) => D.dims.region[D.reg[ex.s[i]]] }, { key: "c", label: "Customer", w: "minmax(130px,1fr)", render: (i) => D.dims.customer[D.cust[ex.s[i]]] ?? "" },
    { key: "d", label: "Detail", w: "minmax(260px,2.4fr)", render: (i) => ex.detail[i] }, { key: "u", label: "Units at stake", w: "110px", align: "r", sort: (a, b) => ex.units[a] - ex.units[b], render: (i) => fmtInt(ex.units[i]) },
    { key: "v", label: "Review", w: "84px", render: (i) => (rev.includes(key(i)) ? <span className="pill"><i style={{ background: "var(--pos)" }} />Done</span> : <span className="muted">Open</span>) },
  ];
  return (
    <>
      <PageHead title="Planner exceptions" sub="Series that need a planner's judgement, highest priority and largest volume first. Open a row to see the series and mark it reviewed." />
      <div className="stats">{per.slice(0, 5).map((r: any) => <Stat key={r.k} label={r.t} value={r.n} fmt={fmtInt} sub={<><b>{fmtInt(r.u)}</b> units at stake</>} />)}</div>
      <Card title={`${fmtInt(idx.length)} exceptions in scope`} sub={`${rev.length} marked reviewed on this device. Filter by type, then open a row.`} pad={false}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", padding: "4px 20px 16px" }}>
          {ex.types.map((t: string, k: number) => <button key={t} className="chip" data-on={types.includes(k)} aria-pressed={types.includes(k)} onClick={() => setTypes(types.includes(k) ? types.filter((x) => x !== k) : [...types, k])}>{t}</button>)}
        </div>
        <VTable rows={idx} cols={cols} height={460} onRow={(i) => setOpen(i)} />
      </Card>
      {open !== null && <ExceptionDrawer D={D} i={open} onClose={() => setOpen(null)} done={rev.includes(key(open))} onDone={() => toggleRev(open)} />}
    </>
  );
}

function ExceptionDrawer({ D, i, onClose, done, onDone }: { D: Data; i: number; onClose: () => void; done: boolean; onDone: () => void }) {
  const ex = D.raw.exceptions, s: number = ex.s[i], nH = D.nH, nF = D.nF, M = D.M;
  const dem = new Float64Array(M).fill(NaN), fc = new Float64Array(M).fill(NaN), lo = new Float64Array(nF), hi = new Float64Array(nF);
  for (let m = 0; m < nH; m++) dem[m] = D.A.h_dem[s * nH + m];
  for (let m = 0; m < nF; m++) { fc[nH + m] = D.A.f_p50[s * nF + m]; lo[m] = D.A.f_p10[s * nF + m]; hi[m] = D.A.f_p90[s * nF + m]; }
  fc[nH - 1] = dem[nH - 1];
  useEffect(() => { const f = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); }; window.addEventListener("keydown", f); return () => window.removeEventListener("keydown", f); }, [onClose]);
  const bands: TBand[] = [{ id: "b", label: "P10 to P90 (SKU level)", lo, hi, from: nH, to: M - 1 }];
  return (
    <>
      <div className="scrim" style={{ zIndex: 55, background: "rgba(0,0,0,.35)" }} onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label="Exception detail">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 16 }}>
          <div><div className="small muted">{ex.types[ex.type[i]]}</div><h2 style={{ fontSize: 20, lineHeight: "28px", marginTop: 4 }}>{D.dims.sku[ex.sku[i]]} · {D.dims.region[D.reg[s]]}</h2><p className="sub" style={{ marginTop: 4 }}>{D.raw.skus.desc[ex.sku[i]]}</p></div>
          <button className="btn icon ghost" onClick={onClose} aria-label="Close"><X /></button>
        </div>
        <p style={{ marginTop: 16 }}>{ex.detail[i]}</p>
        <dl className="kv" style={{ marginTop: 16 }}><dt>Customer</dt><dd>{D.dims.customer[D.cust[s]]}</dd><dt>Channel</dt><dd>{D.dims.channel[D.chan[s]]}</dd><dt>Units at stake</dt><dd>{fmtInt(ex.units[i])}</dd><dt>Last 12 months</dt><dd>{fmtInt(D.last12[s])}</dd><dt>Next 12 months</dt><dd>{fmtInt(D.next12[s])}</dd></dl>
        <div style={{ marginTop: 20 }}>
          <TimeChart label="Series history and forecast" months={D.months} range={[nH - 36, M - 1]} cut={nH} height={240} lines={[{ id: "d", label: "Demand", y: dem, color: "var(--text)", w: 1.9, to: nH - 1 }, { id: "f", label: "Forecast P50", y: fc, color: "var(--accent)", w: 2.25, from: nH - 1, tipFrom: nH }]} bands={bands} />
        </div>
        <div style={{ display: "flex", gap: 8, marginTop: 20 }}>
          <button className="btn primary" onClick={onDone}>{done ? "Mark as open" : "Mark reviewed"}</button>
          <button className="btn" onClick={() => { const u = useUI.getState(); u.setFilters({ sku: [ex.sku[i]], region: [D.reg[s]] }); u.setView("forecast"); onClose(); }}>Open in forecast</button>
        </div>
      </aside>
    </>
  );
}

// ================================================================================================================
// Data download
// ================================================================================================================
export function Download({ D, sel }: VP) {
  const offline = !!document.getElementById("celeris-pack");
  const nH = D.nH, nF = D.nF, a = D.raw.anomalies;
  const hist = () => {
    const out: unknown[][] = [];
    for (let s = 0; s < D.S; s++) { if (!sel.mask[s]) continue; for (let m = 0; m < nH; m++) { const d = D.A.h_dem[s * nH + m]; if (d !== d) continue; out.push([D.months[m], D.dims.sku[D.skuOf[s]], D.dims.region[D.reg[s]], D.dims.family[D.fam[s]], D.dims.customer[D.cust[s]] ?? "", D.dims.channel[D.chan[s]] ?? "", D.A.h_ship[s * nH + m], d, D.A.h_lost[s * nH + m], D.A.h_revship[s * nH + m], D.A.h_revdem[s * nH + m]]); } }
    download("celeris_history.csv", toCsv(["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "Units_Sold", "Demand_Unconstrained", "Lost_Units", "Revenue_USD", "Revenue_Unconstrained_USD"], out));
  };
  const fcast = () => {
    const out: unknown[][] = [];
    for (let s = 0; s < D.S; s++) { if (!sel.mask[s]) continue; for (let m = 0; m < nF; m++) out.push([D.months[nH + m], D.dims.sku[D.skuOf[s]], D.dims.region[D.reg[s]], D.dims.family[D.fam[s]], D.dims.customer[D.cust[s]] ?? "", D.dims.channel[D.chan[s]] ?? "",
      D.A.f_p10[s * nF + m], D.A.f_p50[s * nF + m], D.A.f_p90[s * nF + m], D.A.f_rev10[s * nF + m].toFixed(2), D.A.f_rev50[s * nF + m].toFixed(2), D.A.f_rev90[s * nF + m].toFixed(2)]); }
    download("celeris_forecast.csv", toCsv(["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "P10", "P50", "P90", "Revenue_P10_USD", "Revenue_P50_USD", "Revenue_P90_USD"], out));
  };
  const anom = () => {
    const out: unknown[][] = []; for (let i = 0; i < a.n; i++) { const s = a.s[i]; if (s >= 0 && !sel.mask[s]) continue; out.push([D.months[a.m[i]] ?? "", D.dims.sku[a.sku[i]] ?? "", D.dims.region[a.region[i]] ?? "", a.cats[a.cat[i]], a.types[a.type[i]], a.obs[i], a.exp[i], a.reason[i], a.actions[a.action[i]], a.event[i]]); }
    download("celeris_anomalies.csv", toCsv(["Date", "SKU_ID", "Region", "Category", "Type", "Units_Observed", "Units_Expected", "Reason", "Action", "Event_ID"], out));
  };
  const metrics = () => { const m = D.raw.metrics, out: unknown[][] = []; for (let i = 0; i < m.n; i++) out.push([m.levels[m.level[i]], m.key[i], METHOD[m.methods[m.method[i]]] ?? m.methods[m.method[i]], m.wape[i], m.bias[i], m.actual[i], m.N[i]]); download("celeris_backtest_metrics.csv", toCsv(["Level", "Key", "Method", "WAPE", "Bias", "Actual", "N"], out)); };
  const dq = () => { const s = D.raw.facts.dq.summary; download("celeris_dq_summary.csv", toCsv(["File", "Category", "Issue_Type", "Action", "Severity", "Rows_Affected"], (s.file as string[]).map((_, i) => [s.file[i], s.category[i], s.issue[i], s.action[i], s.severity[i], s.rows[i]]))); };
  const items: { title: string; sub: string; run: () => void; n: string }[] = [
    { title: "History", sub: "Monthly units, demand, lost units and revenue for each series in scope", run: hist, n: "CSV" },
    { title: "Forecast P10, P50 and P90", sub: "One row per series and month, with revenue at forecast prices", run: fcast, n: "CSV" },
    { title: "Anomaly register", sub: "Entries in scope with type, reason and action", run: anom, n: "CSV" },
    { title: "Backtest metrics", sub: "WAPE and bias for every method at every level", run: metrics, n: "CSV" },
    { title: "Data-quality summary", sub: "Issue types, actions and rows affected", run: dq, n: "CSV" },
  ];
  return (
    <>
      <PageHead title="Data download" sub={`Exports contain exactly what is in scope: ${fmtInt(sel.n)} series. Files are built in the browser from the data pack.`} />
      <div className="grid">
        {items.map((it) => (
          <Card key={it.title} className="s4" title={it.title} sub={it.sub} tools={<button className="btn primary" onClick={it.run}>Download {it.n}</button>}><span /></Card>
        ))}
        {!offline && <Card className="s4" title="Submission file" sub="All 58,219 test rows, as submitted" tools={<a className="btn primary" href="./data/submission.csv" download="submission.csv">Download CSV</a>}><span /></Card>}
      </div>
    </>
  );
  void RangePresets; void useRange; void eventPins; void BarList; void LineXY; void histTotals;
}
export type { Sel };
