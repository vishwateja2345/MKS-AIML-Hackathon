import { useMemo, useState } from "react";
import { Data, Sel, fcTotals, histTotals, methodScores, mixBy } from "./data";
import { BarList, MapPoint, Navigator, PortfolioMap, TBand, TLine, TimeChart } from "./charts";
import { RangePresets, VP, eventPins, useRange } from "./common";
import { famColor, fmtCompact, fmtInt, fmtMonth, fmtPct, fmtUsd, useTweenArrays } from "./lib";
import { useUI } from "./store";
import { Card, Legend, PageHead, Seg, Stat } from "./ui";

function full(src: ArrayLike<number>, off: number, M: number, joinFrom?: number): Float64Array {
  const a = new Float64Array(M).fill(NaN);
  for (let i = 0; i < src.length; i++) a[off + i] = src[i];
  if (joinFrom !== undefined) a[off - 1] = joinFrom;
  return a;
}

export function Overview({ D, sel }: VP) {
  const [mode, setMode] = useState<"units" | "revenue">("units");
  const [range, setRange, whole] = useRange(D);
  const setFilters = useUI((s) => s.setFilters), setPick = useUI((s) => s.setPick), filters = useUI((s) => s.filters);
  const h = histTotals(D, sel), f = fcTotals(D, sel), nH = D.nH, M = D.M;
  const rev = mode === "revenue";
  const dem = rev ? h.revDem : h.dem, ship = rev ? h.revShip : h.ship, p50 = rev ? f.r50 : f.p50, lo = rev ? f.r10 : f.p10, hi = rev ? f.r90 : f.p90;
  const targets = useMemo(() => [full(dem, 0, M), full(ship, 0, M), full(p50, nH, M, dem[nH - 1]), Float64Array.from(lo), Float64Array.from(hi)], [dem, ship, p50, lo, hi, M, nH]);
  const [demA, shipA, fcA, loA, hiA] = useTweenArrays(targets);
  const pins = useMemo(() => eventPins(D), [D]);
  const nav = useMemo(() => { const a = new Float64Array(M); for (let i = 0; i < M; i++) a[i] = i < nH ? dem[i] : p50[i - nH]; return a; }, [dem, p50, M, nH]);
  const yFmt = rev ? (v: number) => fmtUsd(v, 1) : (v: number) => fmtCompact(v, 1);
  const sum = (a: ArrayLike<number>, i0: number, i1: number) => { let s = 0; for (let i = i0; i < i1; i++) s += a[i]; return s; };
  const fcTot = sum(f.p50, 0, D.nF), last19 = sum(h.dem, nH - 19, nH), next12 = sum(f.p50, 0, 12), last12 = sum(h.dem, nH - 12, nH);
  const revFc = sum(f.r50, 0, D.nF), revLast = sum(h.revDem, nH - 19, nH), lost = sum(h.lost, 0, nH);
  const sc = methodScores(D, sel), fin = sc[0], naive = sc[5];
  const lines: TLine[] = [
    { id: "ship", label: "Shipped", y: shipA, color: "var(--text-3)", w: 1.25, to: nH - 1 },
    { id: "dem", label: "Demand, stockouts corrected", y: demA, color: "var(--text)", w: 1.9, to: nH - 1 },
    { id: "fc", label: "Forecast P50", y: fcA, color: "var(--accent)", w: 2.4, from: nH - 1, tipFrom: nH, end: "Forecast" },
  ];
  const bands: TBand[] = [{ id: "band", label: "80% range", lo: loA, hi: hiA, from: nH, to: M - 1, fmt: yFmt }];
  const pts = useMemo<MapPoint[]>(() => { const o: MapPoint[] = []; for (let s = 0; s < D.S; s++) if (D.last12[s] > 0 && Number.isFinite(D.chg[s])) o.push({ s, x: Math.log10(D.last12[s]), y: D.chg[s], fam: D.fam[s] }); return o; }, [D]);
  const [by, setBy] = useState<"family" | "region" | "channel">("family");
  const mix = mixBy(D, sel, by).filter((r) => r.hist + r.fc > 0).sort((a, b) => b.fc - a.fc);
  const one = sel.n === 1 ? sel.mask.indexOf(1) : null;
  return (
    <>
      <PageHead tag="Both parts" title="Executive overview" sub={`History to ${fmtMonth(D.months[nH - 1])} and the 19-month forecast on one timeline. Every number on this page follows the filters above.`}>
        <Seg label="Measure" value={mode} onChange={setMode} options={[{ value: "units", label: "Units" }, { value: "revenue", label: "Revenue" }]} />
      </PageHead>
      <div className="stats">
        <Stat label="19-month forecast, P50" value={fcTot} fmt={(v) => fmtCompact(v, 2)} delta={fcTot / last19 - 1} vs="vs last 19 months" />
        <Stat label="Forecast revenue, P50" value={revFc} fmt={(v) => fmtUsd(v, 2)} delta={revFc / revLast - 1} vs="vs last 19 months" />
        <Stat label="Next 12 months" value={next12} fmt={(v) => fmtCompact(v, 2)} delta={next12 / last12 - 1} vs="vs last 12 months" />
        <Stat label="Backtest WAPE" value={fin.wape} fmt={(v) => fmtPct(v, 1)} sub={<><b>{fmtPct(naive.wape, 1)}</b> for seasonal naive</>} />
        <Stat label="Lost sales, 2019 to 2026" value={lost} fmt={(v) => fmtCompact(v, 1)} sub="units customers asked for and did not get" />
      </div>
      <Card className="" title="Demand from history into the forecast" sub={`Shaded range is P10 to P90, ${f.band}.`} tools={<RangePresets D={D} />}>
        <TimeChart label="Demand and forecast timeline" months={D.months} range={range} cut={nH} height={360} lines={lines} bands={bands} pins={pins} yFmt={yFmt}
          onBrush={(a, b) => setRange([a, b])} onReset={() => setRange(null)}
          extraTip={(m) => (m < nH && h.lost[m] > 0 ? <div className="tn">Lost to stockouts: {fmtInt(h.lost[m])} units</div> : null)} />
        <Navigator months={D.months} range={range} onRange={(r) => setRange(r)} values={nav} cut={nH} />
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12, gap: 16, flexWrap: "wrap" }}>
          <Legend items={[{ label: "Demand, stockouts corrected", color: "var(--text)" }, { label: "Shipped", color: "var(--text-3)" }, { label: "Forecast P50", color: "var(--accent)" }, { label: "P10 to P90", kind: "hatch" }]} />
          <span className="small muted">Drag on the chart to zoom, double-click to reset, arrow keys move the crosshair</span>
        </div>
      </Card>
      <div className="grid">
        <Card className="s7" title="Every series at a glance" sub="One point per SKU-region. Height is the forecast for the next 12 months against the last 12. Click a point to filter, hold Shift and drag to select a group.">
          <PortfolioMap pts={pts} mask={sel.mask} height={420} selected={one}
            onClickPoint={(p) => (one === p.s ? setFilters({ sku: [], region: [] }) : setFilters({ sku: [D.skuOf[p.s]], region: [D.reg[p.s]] }))}
            onBox={(ids) => { if (!ids.length) return setPick(null); const mask = new Uint8Array(D.S); ids.forEach((i) => (mask[i] = 1)); setPick({ mask, id: Date.now(), n: ids.length }); }}
            tip={(p) => (
              <>
                <div className="th">{D.dims.sku[D.skuOf[p.s]]} · {D.dims.region[D.reg[p.s]]}</div>
                <div className="dim" style={{ marginBottom: 6 }}>{D.raw.skus.desc[D.skuOf[p.s]]}</div>
                <div className="tr2"><span>Last 12 months</span><b>{fmtInt(D.last12[p.s])}</b></div>
                <div className="tr2"><span>Next 12 months</span><b>{fmtInt(D.next12[p.s])}</b></div>
                <div className="tr2"><span>Change</span><b>{fmtPct(D.chg[p.s], 0, true)}</b></div>
              </>
            )} />
          <div style={{ marginTop: 8 }}><Legend items={D.dims.family.map((n, i) => ({ label: n, color: famColor(i), kind: "sq" as const }))} /></div>
        </Card>
        <Card className="s5" title="Where the volume sits" sub="Last 19 months of demand against the next 19 months of forecast. Click a row to filter."
          tools={<Seg label="Group by" value={by} onChange={setBy} options={[{ value: "family", label: "Family" }, { value: "region", label: "Region" }, { value: "channel", label: "Channel" }]} />}>
          <BarList rows={mix.map((r) => ({ key: r.key, label: r.label, color: by === "family" ? famColor(r.key) : undefined, a: r.hist, b: r.fc, on: filters[by].includes(r.key),
            vv: <span className={r.fc >= r.hist ? "pos" : "neg"}>{fmtPct(r.hist ? r.fc / r.hist - 1 : NaN, 1, true)}</span> }))}
            onClick={(r) => useUI.getState().toggleFilter(by, r.key as number)}
            onHover={(k) => useUI.getState().setHoverFam(by === "family" && k !== null ? (k as number) : null)} />
          <div style={{ marginTop: 12 }}><Legend items={[{ label: "Last 19 months", color: "var(--text-3)" }, { label: "Next 19 months, P50", color: "var(--accent)" }]} /></div>
        </Card>
      </div>
    </>
  );
  void whole;
}
export type { Data, Sel };
