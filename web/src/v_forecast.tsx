import { useMemo, useState } from "react";
import { AccDim, Data, accuracyBy, backtestLines, emptyFilters, fcTotals, histTotals, makeSel, methodScores } from "./data";
import { BarList, Col, Heat, LineXY, TBand, TLine, TimeBars, TimeChart, VTable } from "./charts";
import { RangePresets, VP, eventPins, useRange } from "./common";
import { famColor, fmtCompact, fmtInt, fmtPct, fmtMonth, tintTone } from "./lib";
import { useUI } from "./store";
import { Card, Empty, Legend, PageHead, Seg, Stat } from "./ui";

const sum = (a: ArrayLike<number>, i0: number, i1: number) => { let s = 0; for (let i = i0; i < i1; i++) if (a[i] === a[i]) s += a[i]; return s; };
export const METHOD: Record<string, string> = {
  final: "Final forecast: stack of four models", ours: "LightGBM ensemble + correction", fable_structural: "Fable structural model", astra_dynamic_factors: "Astra dynamic factors",
  astra_cadence: "Astra cadence model", naive_seasonal: "Seasonal naive (baseline 1)", ma12: "12-month average (baseline 2)", seasonal_ma: "Seasonal moving average",
  tsb: "TSB (intermittent)", croston_sba: "Croston SBA (intermittent)", ets_damped: "Damped ETS", ens_tw: "LightGBM learner 1", ens_twf2: "LightGBM learner 2", ens_twf2b: "LightGBM learner 3",
  lvl_tw: "LightGBM learner 4", lvl_twf2: "LightGBM learner 5", lvl_twf2b: "LightGBM learner 6",
};

// ================================================================================================================
// Stockouts and lost sales
// ================================================================================================================
const SHORT: Record<string, string> = { final: "Final stack", ours: "LightGBM + correction", fable_structural: "Fable structural", astra_dynamic_factors: "Astra dynamic factors", astra_cadence: "Astra cadence", naive_seasonal: "Seasonal naive" };
export function Stockouts({ D, sel }: VP) {
  const [range, setRange] = useRange(D);
  const hr: [number, number] = [range[0], Math.min(range[1], D.nH - 1)];
  const so = D.raw.stockouts, nH = D.nH;
  const h = histTotals(D, sel), pins = useMemo(() => eventPins(D), [D]);
  const agg = useMemo(() => {
    const rec = new Float64Array(nH), inf = new Float64Array(nH);
    let nRec = 0, nInf = 0, lRec = 0, lInf = 0;
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      for (let m = 0; m < nH; m++) {
        const f = D.A.h_flag[s * nH + m], l = D.A.h_lost[s * nH + m];
        if (f === 1) { nRec++; lRec += l; rec[m] += l; } else if (f === 2) { nInf++; lInf += l; inf[m] += l; }
      }
    }
    return { rec, inf, nRec, nInf, lRec, lInf };
  }, [D, sel, nH]);
  const fill = useMemo(() => {
    let sh = 0, rq = 0; const byReason = new Float64Array(so.reasons.length); const topS = new Map<number, number>();
    for (let i = 0; i < so.n; i++) { const s = so.s[i]; if (s < 0 || !sel.mask[s]) continue; sh += so.shipped[i]; rq += so.requested[i] + so.carried[i]; byReason[so.reason[i]] += so.lost[i]; }
    return { rate: sh / Math.max(1, rq), byReason };
  }, [so, sel]);
  const chip = useMemo(() => {
    const ev = (D.raw.events as any[]).find((e) => e.type === "Supply Constraint");
    if (!ev) return null;
    const fam = D.dims.family.indexOf(ev.scope), m0 = Math.max(0, ev.start - 2), m1 = Math.min(nH - 1, Math.max(ev.end, ev.start) + 6);
    const sh = new Float64Array(D.M).fill(NaN), rq = new Float64Array(D.M), n = new Float64Array(D.M);
    for (let i = 0; i < so.n; i++) { const s = so.s[i]; if (s < 0 || !sel.mask[s] || D.fam[s] !== fam || so.m[i] < m0 || so.m[i] > m1) continue; const m = so.m[i]; rq[m] += so.requested[i] + so.carried[i]; n[m]++; sh[m] = (Number.isFinite(sh[m]) ? sh[m] : 0) + so.shipped[i]; }
    const y = new Float64Array(D.M).fill(NaN);
    for (let m = m0; m <= m1; m++) if (n[m] >= 20) y[m] = sh[m] / rq[m];
    return { ev, fam, y, m0, m1 };
  }, [D, sel, so, nH]);
  const top = useMemo(() => {
    const o: { s: number; months: number; lost: number; dem: number }[] = [];
    for (let s = 0; s < D.S; s++) { if (!sel.mask[s]) continue; let mo = 0, l = 0, d = 0; for (let m = 0; m < nH; m++) { const f = D.A.h_flag[s * nH + m]; if (f === 1 || f === 2) { mo++; l += D.A.h_lost[s * nH + m]; } const v = D.A.h_dem[s * nH + m]; if (v === v) d += v; } if (mo) o.push({ s, months: mo, lost: l, dem: d }); }
    return o.sort((a, b) => b.lost - a.lost).slice(0, 80);
  }, [D, sel, nH]);
  const gap = new Float64Array(nH); for (let i = 0; i < nH; i++) gap[i] = h.dem[i] - h.ship[i];
  const cols: Col<(typeof top)[number]>[] = [
    { key: "sku", label: "SKU", w: "84px", render: (r) => D.dims.sku[D.skuOf[r.s]] }, { key: "region", label: "Region", w: "130px", render: (r) => D.dims.region[D.reg[r.s]] },
    { key: "fam", label: "Family", w: "minmax(140px,1fr)", render: (r) => D.dims.family[D.fam[r.s]] }, { key: "months", label: "Months", w: "72px", align: "r", sort: (a, b) => a.months - b.months, render: (r) => r.months },
    { key: "lost", label: "Lost units", w: "100px", align: "r", sort: (a, b) => a.lost - b.lost, render: (r) => fmtInt(r.lost) },
    { key: "share", label: "Share of demand", w: "120px", align: "r", sort: (a, b) => a.lost / a.dem - b.lost / b.dem, render: (r) => fmtPct(r.lost / r.dem, 1) },
  ];
  const setF = useUI((s) => s.setFilters);
  return (
    <>
      <PageHead title="Stockouts and lost sales" sub="Months where Celeris could not ship everything customers asked for. Recorded months come from the stockout file, inferred months are chip-shortage months missing from it." />
      <div className="stats">
        <Stat label="Supply-constrained months" value={agg.nRec + agg.nInf} fmt={fmtInt} sub={<><b>{fmtInt(agg.nInf)}</b> inferred</>} />
        <Stat label="Lost units, recorded" value={agg.lRec} fmt={fmtInt} sub="from the stockout file" />
        <Stat label="Lost units, inferred" value={agg.lInf} fmt={fmtInt} sub="chip-shortage months missing from the file" />
        <Stat label="Fill rate in recorded months" value={fill.rate} fmt={(v) => fmtPct(v, 0)} sub="shipped / (requested + carried in)" />
      </div>
      <Card title="Shortfall by month" sub="Lost units by month, with demand minus shipped as the line." tools={<RangePresets D={D} hist />}>
        <TimeBars label="Lost units by month" months={D.months} range={hr} height={280} yFmt={(v) => fmtCompact(v, 1)}
          stacks={[{ id: "rec", label: "Lost, recorded", color: "var(--accent)", v: agg.rec }, { id: "inf", label: "Lost, inferred", color: "var(--text-3)", v: agg.inf }]}
          line={{ id: "gap", label: "Demand minus shipped", y: gap, color: "var(--text)", w: 1.25 }} />
        <div style={{ marginTop: 12 }}><Legend items={[{ label: "Lost, recorded", color: "var(--accent)", kind: "sq" }, { label: "Lost, inferred", color: "var(--text-3)", kind: "sq" }, { label: "Demand minus shipped", color: "var(--text)" }]} /></div>
        <p className="note">Brush the chart with the presets above. {pins.length ? "The chip shortage runs from the event calendar entry shown below." : ""}</p>
      </Card>
      <div className="grid">
        <Card className="s5" title="Lost units by reason" sub="Recorded stockout months only.">
          <BarList aColor="var(--text-2)" rows={so.reasons.map((r: string, i: number) => ({ key: i, label: r, a: fill.byReason[i], vv: fmtInt(fill.byReason[i]) })).filter((r: any) => r.a > 0).sort((a: any, b: any) => b.a - a.a)} />
        </Card>
        <Card className="s7" title={chip ? `${chip.ev.scope}: fill rate through the shortage` : "Fill rate"} sub={chip ? chip.ev.desc : undefined}>
          {chip && chip.y.some((v) => Number.isFinite(v)) ? (
            <TimeChart label="Fill rate through the shortage" months={D.months} range={[chip.m0, chip.m1]} height={240} yMin={0} yMax={1} yFmt={(v) => fmtPct(v, 0)}
              lines={[{ id: "fill", label: "Fill rate", y: chip.y, color: "var(--text)", w: 2, fmt: (v) => fmtPct(v, 0) }]} />
          ) : <Empty>No stockouts for this family in the current selection</Empty>}
        </Card>
      </div>
      <Card title="Most affected series" sub="Ranked by lost units in supply-constrained months. Select a row to filter to that series." pad={false}>
        <VTable rows={top} cols={cols} height={360} onRow={(r) => setF({ sku: [D.skuOf[r.s]], region: [D.reg[r.s]] })} />
      </Card>
    </>
  );
  void fcTotals;
}

// ================================================================================================================
// Macro drivers
// ================================================================================================================
const IND_LABEL = (n: string) => n.replace(/_/g, " ").replace("Pct", "%").replace("YoY", "YoY");
export function Macro({ D, sel }: VP) {
  const dr = D.raw.drivers, macro = D.raw.macro;
  const filters = useUI((s) => s.filters);
  const [fam, setFam] = useState(() => (filters.family.length ? filters.family[0] : Math.max(0, D.dims.family.indexOf("Hydraulic Systems"))));
  const [period, setPeriod] = useState("all");
  const code = fam + 1;
  const ll = dr.leadlag;
  const lags = useMemo(() => [...new Set<number>(ll.lag as number[])].sort((a, b) => a - b), [ll]);
  const grid = useMemo(() => {
    const pcode = dr.periods.indexOf(period);
    return dr.indicators.map((_: string, ii: number) => lags.map((lg) => { for (let i = 0; i < ll.lag.length; i++) if (ll.family[i] === code && ll.ind[i] === ii && ll.lag[i] === lg && ll.period[i] === pcode) return ll.corr[i] as number; return null; }));
  }, [dr, ll, lags, code, period]);
  const best = useMemo(() => { const o: Record<number, number> = {}; const b = dr.best; for (let i = 0; i < b.lag.length; i++) if (b.family[i] === code) o[b.ind[i]] = b.lag[i]; return o; }, [dr, code]);
  const bestRows = useMemo(() => { const b = dr.best, o: number[] = []; for (let i = 0; i < b.lag.length; i++) if (b.family[i] === code) o.push(i); return o.sort((a, c) => Math.abs(b.corr[c]) - Math.abs(b.corr[a])); }, [dr, code]);
  const lead = useMemo(() => { const s = dr.sens, o: number[] = []; for (let i = 0; i < s.lag.length; i++) if (s.leading[i]) o.push(i); return o.sort((a, b) => s.partialR2[b] - s.partialR2[a]); }, [dr]);
  const [ind, setInd] = useState(() => Object.keys(best).length ? +Object.entries(best).sort((a, b) => 0)[0][0] : 0);
  const topInd = useMemo(() => (bestRows.length ? dr.best.ind[bestRows[0]] : 0), [bestRows, dr]);
  const [leadM, setLeadM] = useState(2);
  const indSel = ind in best ? ind : topInd;
  const fsel = useMemo(() => makeSel(D, { ...emptyFilters(), family: [fam] }, null), [D, fam]);
  const famDem = histTotals(D, fsel).dem;
  const z = (a: ArrayLike<number>, n: number) => { let s = 0, c = 0; for (let i = 0; i < n; i++) if (Number.isFinite(a[i])) { s += a[i]; c++; } const mu = s / c; let v = 0; for (let i = 0; i < n; i++) if (Number.isFinite(a[i])) v += (a[i] - mu) ** 2; const sd = Math.sqrt(v / c) || 1; return Array.from({ length: n }, (_, i) => (a[i] - mu) / sd); };
  const zd = z(famDem, D.nH), iv: number[] = macro.values[indSel], zi = z(iv, D.nH);
  const shifted = new Float64Array(D.M).fill(NaN); for (let i = 0; i < D.nH; i++) if (i - leadM >= 0) shifted[i] = zi[i - leadM];
  const demZ = new Float64Array(D.M).fill(NaN); for (let i = 0; i < D.nH; i++) demZ[i] = zd[i];
  const corrAt = (() => { const pc = dr.periods.indexOf("all"); for (let i = 0; i < ll.lag.length; i++) if (ll.family[i] === code && ll.ind[i] === indSel && ll.lag[i] === leadM && ll.period[i] === pc) return ll.corr[i] as number; return NaN; })();
  const roll = useMemo(() => dr.indicators.map((n: string, ii: number) => {
    const y = new Float64Array(D.M).fill(NaN), r = dr.rolling;
    for (let i = 0; i < r.lag.length; i++) if (r.family[i] === code && r.ind[i] === ii && r.end[i] >= 0) y[r.end[i]] = r.lag[i];
    let first = -1, lastI = -1;
    for (let i = 0; i < D.nH; i++) if (Number.isFinite(y[i])) { if (first < 0) first = i; lastI = i; }
    let cur = NaN;
    for (let i = Math.max(first, 0); first >= 0 && i <= lastI; i++) { if (Number.isFinite(y[i])) cur = y[i]; else y[i] = cur; }
    return { n, y };
  }), [dr, code, D.M, D.nH]);
  const showRoll = roll.filter((r: any) => /PMI|Orders|Production|Fuel/.test(r.n));
  const ev = dr.evShift, share = useMemo(() => ["EV", "ICE", "Universal"].map((p) => { const y = new Float64Array(D.M).fill(NaN); const pi = D.dims.powertrain.indexOf(p); for (let i = 0; i < ev.m.length; i++) if (ev.pw[i] === pi && ev.m[i] >= 0) y[ev.m[i]] = ev.share[i]; return { p, y }; }), [ev, D]);
  const adopt = useMemo(() => { const y = new Float64Array(D.M).fill(NaN); for (let i = 0; i < ev.m.length; i++) if (ev.m[i] >= 0 && ev.adoption[i] != null) y[ev.m[i]] = ev.adoption[i]; return y; }, [ev, D]);
  const tone = (v: number) => tintTone(v >= 0 ? "--fam-0" : "--fam-4", Math.min(0.8, Math.abs(v)));
  const bcols: Col<number>[] = [
    { key: "ind", label: "Indicator", w: "minmax(140px,1.6fr)", render: (i) => IND_LABEL(dr.indicators[dr.best.ind[i]]) }, { key: "lead", label: "Lead", w: "52px", align: "r", render: (i) => dr.best.lag[i] },
    { key: "corr", label: "Corr", w: "60px", align: "r", render: (i) => (dr.best.corr[i] >= 0 ? "+" : "") + dr.best.corr[i].toFixed(2) },
    { key: "st", label: "Stable", w: "110px", render: (i) => <span className="pill" title={`Best lead ${dr.best.early[i] == null ? "n/a" : Math.round(dr.best.early[i])} months in 2019-22, ${dr.best.late[i]} in 2023-26`}><i style={{ background: dr.best.lagStable[i] ? "var(--pos)" : "var(--text-3)" }} />{dr.best.lagStable[i] ? "yes" : `${dr.best.early[i] == null ? "?" : Math.round(dr.best.early[i])} to ${dr.best.late[i]}`}</span> },
  ];
  const lcols: Col<number>[] = [
    { key: "fam", label: "Family", w: "minmax(150px,1.4fr)", render: (i) => dr.sens.family[i] > 0 ? D.dims.family[dr.sens.family[i] - 1] : "All families" }, { key: "ind", label: "Leading indicator", w: "minmax(170px,1.6fr)", render: (i) => IND_LABEL(dr.indicators[dr.sens.ind[i]]) },
    { key: "lead", label: "Lead", w: "56px", align: "r", render: (i) => dr.sens.lag[i] }, { key: "el", label: "Per point", w: "80px", align: "r", render: (i) => fmtPct(dr.sens.elasticity[i], 1, true) },
    { key: "r2", label: "Partial R2", w: "84px", align: "r", render: (i) => dr.sens.partialR2[i].toFixed(2) },
  ];
  const imp = dr.importance;
  const effCols: Col<any>[] = [
    { key: "id", label: "Event", w: "70px", render: (e) => e.id }, { key: "type", label: "Type", w: "130px", render: (e) => e.type }, { key: "scope", label: "Scope", w: "minmax(150px,1fr)", render: (e) => `${e.scopeType}: ${e.scope}` },
    { key: "start", label: "Start", w: "76px", render: (e) => D.months[e.start] ?? "" }, { key: "ratio", label: "vs level", w: "72px", align: "r", sort: (a, b) => (a.ratio ?? 0) - (b.ratio ?? 0), render: (e) => (e.ratio == null ? "" : `x${e.ratio.toFixed(2)}`) },
    { key: "effect", label: "Effect", w: "76px", render: (e) => e.effect }, { key: "desc", label: "Description", w: "minmax(260px,3fr)", render: (e) => e.desc },
  ];
  return (
    <>
      <PageHead title="Macro drivers" sub="Which indicator leads which family, by how many months, and whether that lead is stable. Partial correlation of log family demand with the lagged indicator, seasonality and trend removed, COVID excluded." />
      <Card title={`Lead and lag: ${D.dims.family[fam]}`} sub="Columns are the months the indicator leads demand. Darker is stronger, the outlined cell is the best lead."
        tools={<><select className="sel" aria-label="Family" value={fam} onChange={(e) => setFam(+e.target.value)}>{D.dims.family.map((f, i) => <option key={f} value={i}>{f}</option>)}</select>
          <Seg label="Period" value={period} onChange={setPeriod} options={["all", ...dr.periods.filter((p: string) => p !== "all")].map((p: string) => ({ value: p, label: p === "all" ? "All" : p }))} /></>}>
        <Heat rows={dr.indicators.map(IND_LABEL)} cols={lags.map((l) => `${l}`)} values={grid} tone={tone} fmt={(v) => (v >= 0 ? "+" : "") + v.toFixed(2).replace("0.", ".")} rowW={190} cellH={32}
          outline={(r, c) => best[r] === lags[c]} onCell={(r, c) => { setInd(r); setLeadM(lags[c]); }} title={(r, c, v) => `${dr.indicators[r]} leading by ${lags[c]} months: ${v.toFixed(2)}`} />
        <p className="note">Click a cell to load that indicator and lead into the scrubber below.</p>
      </Card>
      <div className="grid">
        <Card className="s7" title="Scrubber: slide the indicator against demand" sub={`${IND_LABEL(dr.indicators[indSel])} moved ${leadM} months later, against ${D.dims.family[fam]} demand. Both are standardised.`}
          tools={<><select className="sel" aria-label="Indicator" value={indSel} onChange={(e) => setInd(+e.target.value)}>{dr.indicators.map((n: string, i: number) => <option key={n} value={i}>{IND_LABEL(n)}</option>)}</select>
            <label className="small muted" style={{ display: "flex", alignItems: "center", gap: 8 }}>Lead {leadM} mo<input type="range" min={0} max={lags[lags.length - 1]} step={1} value={leadM} onChange={(e) => setLeadM(+e.target.value)} style={{ width: 120 }} aria-label="Lead in months" /></label></>}>
          <TimeChart label="Indicator against demand" months={D.months} range={[0, D.nH - 1]} height={260} yMin={-3} yMax={3} yFmt={(v) => v.toFixed(0)} baseline={0}
            lines={[{ id: "d", label: "Demand", y: demZ, color: "var(--text)", w: 1.9, fmt: (v) => v.toFixed(2) }, { id: "i", label: `${IND_LABEL(dr.indicators[indSel])}, +${leadM} mo`, y: shifted, color: "var(--accent)", w: 1.9, fmt: (v) => v.toFixed(2) }]} />
          <div className="callout" style={{ marginTop: 12 }}>Partial correlation at a lead of {leadM} months: <b className="num">{Number.isFinite(corrAt) ? (corrAt >= 0 ? "+" : "") + corrAt.toFixed(2) : "n/a"}</b>{indSel in best && <> . The best lead in the table is {best[indSel]} months.</>}</div>
        </Card>
        <Card className="s5" title={`Is the lead stable? ${D.dims.family[fam]}`} sub="Best lead overall; where it moved between 2019-22 and 2023-26, the two leads." pad={false}><VTable rows={bestRows} cols={bcols} height={300} rowH={36} /></Card>
      </div>
      <div className="grid">
        <Card className="s6" title="Leading indicator per family" sub="Where one indicator clearly leads, lead 0 to 6 months." pad={false}><VTable rows={lead} cols={lcols} height={300} /></Card>
        <Card className="s6" title="Best lead in rolling 36-month windows" sub="Flat lines mean a stable lead; steps mean it drifts.">
          <TimeChart label="Rolling best lead" months={D.months} range={[24, D.nH - 1]} height={240} yMin={0} yMax={6} yFmt={(v) => String(Math.round(v))}
            lines={showRoll.map((r: any, i: number) => ({ id: r.n, label: IND_LABEL(r.n), y: r.y, color: famColor(i), w: 1.75, step: true, fmt: (v: number) => `${v} mo` }))} />
          <div style={{ marginTop: 12 }}><Legend items={showRoll.map((r: any, i: number) => ({ label: IND_LABEL(r.n), color: famColor(i) }))} /></div>
        </Card>
      </div>
      <div className="grid">
        <Card className="s7" title="The shift to electric vehicles" sub="Share of demand by powertrain, with the EV adoption index.">
          <TimeChart label="Powertrain share" months={D.months} range={[0, D.nH - 1]} height={260} yMin={0} yFmt={(v) => fmtPct(v, 0)}
            lines={[...share.map((s, i) => ({ id: s.p, label: `${s.p} share`, y: s.y, color: [famColor(2), famColor(4), "var(--text-3)"][i], w: 2, fmt: (v: number) => fmtPct(v, 1), end: s.p })), { id: "adopt", label: "EV adoption index (right scale, /100)", y: adopt.map((v) => v / 100), color: "var(--text)", w: 1.25, dash: "2 3", fmt: (v: number) => (v * 100).toFixed(0), hideTip: false }]} />
          <div style={{ marginTop: 12 }}><Legend items={[{ label: "EV", color: famColor(2) }, { label: "ICE", color: famColor(4) }, { label: "Universal", color: "var(--text-3)" }, { label: "EV adoption index, scaled", color: "var(--text)", kind: "dash" }]} /></div>
        </Card>
        <Card className="s5" title="What the forecasting model relies on" sub="Top features of our LightGBM ensemble, one member of the stack, share of split gain.">
          <BarList aColor="var(--text-2)" rows={(imp.feature as string[]).slice(0, 14).map((f, i) => ({ key: f, label: f, a: imp.value[i], vv: fmtPct(imp.value[i], 1) }))} />
        </Card>
      </div>
      <Card title="Measured event effects" sub="Demand around each calendar event against the local level." pad={false}><VTable rows={D.raw.events as any[]} cols={effCols} height={320} /></Card>
    </>
  );
  void sel;
}

// ================================================================================================================
// Forecast and accuracy
// ================================================================================================================
export function Forecast({ D, sel }: VP) {
  const storeRange = useUI((s) => s.range), setRange = useUI((s) => s.setRange);
  const range: [number, number] = storeRange ?? [D.nH - 48, D.M - 1];
  const [mode, setMode] = useState<"forecast" | "backtest">("forecast");
  const [by, setBy] = useState<AccDim>("family");
  const h = histTotals(D, sel), f = fcTotals(D, sel), nH = D.nH, M = D.M, met = D.raw.metrics;
  const sc = methodScores(D, sel), fin = sc[0], naive = sc[5], acc = accuracyBy(D, sel, by), bt = backtestLines(D, sel);
  const pins = useMemo(() => eventPins(D), [D]);
  const ic = D.raw.facts.forecast.interval_check_last_fold;
  const filters = useUI((s) => s.filters);
  const lv = (l: string, m: string) => { for (let i = 0; i < met.n; i++) if (met.levels[met.level[i]] === l && met.methods[met.method[i]] === m) return met.wape[i] as number; return NaN; };
  const demA = new Float64Array(M).fill(NaN), fcA = new Float64Array(M).fill(NaN);
  for (let i = 0; i < nH; i++) demA[i] = h.dem[i];
  for (let i = 0; i < D.nF; i++) fcA[nH + i] = f.p50[i];
  fcA[nH - 1] = h.dem[nH - 1];
  const lines: TLine[] = mode === "forecast"
    ? [{ id: "dem", label: "Demand, stockouts corrected", y: demA, color: "var(--text)", w: 1.9, to: nH - 1 }, { id: "fc", label: "Forecast P50", y: fcA, color: "var(--accent)", w: 2.4, from: nH - 1, tipFrom: nH, end: "Forecast" }]
    : [{ id: "dem", label: "Actual demand", y: demA, color: "var(--text)", w: 1.9, to: nH - 1 }, ...bt.final.map((y, o) => ({ id: "o" + o, label: `Forecast from ${D.raw.meta.origins[o]}`, y, color: o === bt.final.length - 1 ? "var(--accent)" : "var(--text-3)", w: o === bt.final.length - 1 ? 2 : 1.25, dash: o === bt.final.length - 1 ? undefined : "4 3", op: o === bt.final.length - 1 ? 1 : 0.5 + o * 0.1 }))];
  const bands: TBand[] = mode === "forecast" ? [{ id: "b", label: "80% range", lo: f.p10, hi: f.p90, from: nH, to: M - 1 }] : [];
  const order = ["final", "astra_cadence", "astra_dynamic_factors", "ours", "fable_structural", "naive_seasonal"];
  const board = [...sc].sort((a, b) => a.wape - b.wape);
  const overall = useMemo(() => { const o: { id: string; wape: number; bias: number }[] = []; for (let i = 0; i < met.n; i++) if (met.levels[met.level[i]] === "Overall") o.push({ id: met.methods[met.method[i]], wape: met.wape[i], bias: met.bias[i] }); return o.sort((a, b) => a.wape - b.wape); }, [met]);
  const aggT = useMemo(() => { const lv = ["Family-month aggregate", "Region-month aggregate", "Total-month aggregate"], ms = ["final", "ours", "naive_seasonal"], out: Record<string, Record<string, number>> = {}; for (let i = 0; i < met.n; i++) { const l = met.levels[met.level[i]], m = met.methods[met.method[i]]; if (lv.includes(l) && ms.includes(m)) (out[l] ??= {})[m] = met.wape[i]; } return { lv, ms, out }; }, [met]);
  const colsM: Col<(typeof overall)[number]>[] = [{ key: "m", label: "Method", w: "minmax(200px,2fr)", render: (r) => METHOD[r.id] ?? r.id }, { key: "w", label: "WAPE", w: "80px", align: "r", sort: (a, b) => a.wape - b.wape, render: (r) => fmtPct(r.wape, 1) }, { key: "b", label: "Bias", w: "80px", align: "r", sort: (a, b) => a.bias - b.bias, render: (r) => fmtPct(r.bias, 1, true) }];
  const maxW = Math.max(...board.map((b) => b.wape));
  return (
    <>
      <PageHead title="Forecast and accuracy" sub="The forecast continues the history with its P10 to P90 range. Accuracy comes from a rolling-origin backtest: five origins, each scored on the full 19-month horizon against unconstrained demand, strictly out of sample." />
      <div className="stats">
        <Stat label="WAPE, final forecast" value={fin.wape} fmt={(v) => fmtPct(v, 1)} sub={<><b>{fmtPct(naive.wape, 1)}</b> for seasonal naive</>} />
        <Stat label="Less error than seasonal naive" value={1 - fin.wape / naive.wape} fmt={(v) => fmtPct(v, 0)} sub="the best baseline" />
        <Stat label="Bias" value={fin.bias} fmt={(v) => fmtPct(v, 1, true)} sub="the forecast is the median, which minimises WAPE" />
        <Stat label="P10 to P90 coverage" value={ic.coverage_p10_p90} fmt={(v) => fmtPct(v, 1)} sub={<>last fold, target <b>80%</b></>} />
        <Stat label="WAPE, family and month" value={lv("Family-month aggregate", "final")} fmt={(v) => fmtPct(v, 1)} sub={<><b>{fmtPct(lv("Family-month aggregate", "naive_seasonal"), 1)}</b> for seasonal naive, forecasts summed first</>} />
      </div>
      <Card title={mode === "forecast" ? "Forecast continuing the history" : "Backtest forecasts against actual demand"} sub={mode === "forecast" ? `Shaded range is P10 to P90, ${f.band}.` : "Each dashed line is the forecast made at one origin; the accent line is the latest."}
        tools={<><Seg label="Chart" value={mode} onChange={setMode} options={[{ value: "forecast", label: "Forecast" }, { value: "backtest", label: "Backtest" }]} />
          <Seg label="Time window" value={String(Math.round(range[0]))} onChange={(v) => setRange(v === "0" ? null : [+v, M - 1])} options={[{ value: String(nH - 48), label: "4y" }, { value: String(nH - 24), label: "2y" }, { value: String(nH - 12), label: "12m" }, { value: "0", label: "All" }]} /></>}>
        <TimeChart label="Forecast and history" months={D.months} range={range} cut={mode === "forecast" ? nH : undefined} height={380} lines={lines} bands={bands} pins={mode === "forecast" ? pins : []}
          onBrush={(a, b) => setRange([a, b])} onReset={() => setRange(null)} />
        <div style={{ marginTop: 12 }}>{mode === "forecast"
          ? <Legend items={[{ label: "Demand, stockouts corrected", color: "var(--text)" }, { label: "Forecast P50", color: "var(--accent)" }, { label: "P10 to P90", kind: "hatch" }]} />
          : <Legend items={[{ label: "Actual demand", color: "var(--text)" }, ...D.raw.meta.origins.map((o: string, i: number) => ({ label: o, color: i === D.raw.meta.origins.length - 1 ? "var(--accent)" : "var(--text-3)", kind: "dash" as const }))]} />}</div>
      </Card>
      <div className="grid">
        <Card className="s5" title="Four models, one forecast" sub="Backtest WAPE and bias for the selection. The final forecast averages the four models with equal weights.">
          <BarList rows={board.map((b) => ({ key: b.id, label: SHORT[b.id] ?? b.id, hint: METHOD[b.id], a: b.wape, color: b.id === "final" ? "var(--accent)" : "var(--text-3)", vv: <span><b style={{ fontWeight: 500 }}>{fmtPct(b.wape, 1)}</b> <span className="muted">{fmtPct(b.bias, 1, true)}</span></span> }))} max={maxW} />
          <p className="note">WAPE then bias. Equal weights beat weights fitted on earlier origins in every fold.</p>
        </Card>
        <Card className="s7" title={`Accuracy by ${by === "cls" ? "intermittency class" : by === "horizon" ? "horizon" : by === "origin" ? "fold" : by}`} sub="Final forecast against the seasonal naive baseline for the selection. Bias in grey."
          tools={<Seg label="Break down by" value={by} onChange={setBy} options={[{ value: "family", label: "Family" }, { value: "region", label: "Region" }, { value: "channel", label: "Channel" }, { value: "horizon", label: "Horizon" }, { value: "origin", label: "Fold" }, { value: "cls", label: "Class" }]} />}>
          <BarList max={Math.max(...acc.map((r) => r.naive), 0.01)} onClick={by === "family" || by === "region" || by === "channel" ? (r) => useUI.getState().toggleFilter(by, r.key as number) : undefined}
            rows={acc.map((r) => ({ key: r.key, label: by === "horizon" ? `Month +${r.label}` : r.label, color: by === "family" ? famColor(r.key) : undefined, a: r.naive, b: r.wape, on: (by === "family" || by === "region" || by === "channel") && filters[by].includes(r.key),
            vv: <span><b style={{ fontWeight: 500 }}>{fmtPct(r.wape, 1)}</b> <span className="muted">{fmtPct(r.bias, 1, true)}</span></span> }))} />
          <div style={{ marginTop: 12 }}><Legend items={[{ label: "Seasonal naive", color: "var(--text-3)" }, { label: "Final forecast", color: "var(--accent)" }]} /></div>
        </Card>
      </div>
      <div className="grid">
        <Card className="s5" title="Planner-level accuracy" sub="Forecasts summed before scoring, all series.">
          <dl className="kv" style={{ gridTemplateColumns: "1fr repeat(3, auto)", gap: "12px 20px" }}>
            <dt className="muted small">Level</dt>{aggT.ms.map((m) => <dd key={m} className="muted small" style={{ fontFamily: "var(--sans)" }}>{(METHOD[m] ?? m).replace("Final forecast: stack of four models", "Final").replace("LightGBM ensemble + correction", "LightGBM").replace(" (baseline 1)", "")}</dd>)}
            {aggT.lv.map((l) => <div key={l} style={{ display: "contents" }}><dt>{l.replace(" aggregate", "")}</dt>{aggT.ms.map((m) => <dd key={m}>{fmtPct(aggT.out[l]?.[m], 1)}</dd>)}</div>)}
          </dl>
          <hr className="hr" />
          <dl className="kv"><dt>Last fold P10 to P90 coverage</dt><dd>{fmtPct(ic.coverage_p10_p90, 1)}</dd><dt>Actuals below P10</dt><dd>{fmtPct(ic.share_below_p10, 1)}</dd><dt>Actuals above P90</dt><dd>{fmtPct(ic.share_above_p90, 1)}</dd></dl>
        </Card>
        <Card className="s7" title="Every method on the backtest" sub="All series, five origins. Lower WAPE is better." pad={false}><VTable rows={overall} cols={colsM} height={340} /></Card>
      </div>
    </>
  );
  void order; void fmtMonth; void sum;
}
