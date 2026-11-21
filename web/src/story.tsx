import { Pause, Play, SkipBack, SkipForward, X } from "lucide-react";
import { useEffect, useRef } from "react";
import { Data, FILTER_KEYS, FilterKey, emptyFilters } from "./data";
import { fmtCompact, fmtInt, fmtMonth, fmtPct, fmtUsd } from "./lib";
import { ViewId, useUI } from "./store";

interface Step {
  view: ViewId; filters?: Partial<Record<FilterKey, string[]>>; range?: [string, string] | null; hover?: string; scroll?: string; spot?: string;
  text: (D: Data) => string;
}
const sum = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) if (a[i] === a[i]) s += a[i]; return s; };

function facts(D: Data) {
  const f = D.raw.facts.forecast, m = D.raw.metrics;
  const overall = (name: string) => { for (let i = 0; i < m.n; i++) if (m.levels[m.level[i]] === "Overall" && m.methods[m.method[i]] === name) return { w: m.wape[i] as number, b: m.bias[i] as number }; return { w: NaN, b: NaN }; };
  const lvl = (level: string, name: string) => { for (let i = 0; i < m.n; i++) if (m.levels[m.level[i]] === level && m.methods[m.method[i]] === name) return m.wape[i] as number; return NaN; };
  const dq = D.raw.facts.dq, q = dq.quality;
  let grow = 0, n = 0; for (let s = 0; s < D.S; s++) if (Number.isFinite(D.chg[s]) && D.last12[s] > 0) { n++; if (D.chg[s] > 0) grow++; }
  return {
    fc: f.forecast_total_units_p50 as number, vs: f.forecast_vs_last_19m as number, rev: f.forecast_total_revenue_p50_usd as number, fin: overall("final"), naive: overall("naive_seasonal"),
    fam: lvl("Family-month aggregate", "final"), cov: f.interval_check_last_fold.coverage_p10_p90 as number, issues: sum(dq.summary.rows), types: dq.summary.issue.length, revBefore: q.revenue_reconciliation_rate_before as number,
    exc: D.raw.exceptions.n as number, growShare: grow / Math.max(1, n), lost: sum(D.A.h_lost),
    buffer: sum(D.A.f_p90) / Math.max(1, sum(D.A.f_p50)) - 1,
  };
}

export const STEPS: Step[] = [
  { view: "overview", range: null, scroll: "main", text: (D) => `Celeris plans procurement and production from a monthly forecast for ${fmtInt(D.S)} SKU and region series. This control tower puts the cleaned history, the anomalies and a nineteen month forecast on one timeline.` },
  { view: "overview", range: null, hover: "2021-09", spot: ".chart", text: (D) => `History runs from ${fmtMonth(D.months[0])} to ${fmtMonth(D.months[D.nH - 1])}. Demand with stockouts corrected sits above what was shipped during the chip shortage. The hatched zone is the forecast, with its P10 to P90 range.` },
  { view: "overview", spot: ".stats", scroll: ".stats", text: (D) => { const f = facts(D); return `The forecast is ${fmtCompact(f.fc, 2)} units over nineteen months, ${fmtPct(f.vs, 1, true)} on the last nineteen, worth about ${fmtUsd(f.rev, 2)} at list price.`; } },
  { view: "overview", scroll: ".grid", spot: ".grid .card", text: (D) => `Every series is one point, volume against outlook. ${fmtPct(facts(D).growShare, 0)} of them are forecast to grow over the next twelve months. Click a point to filter, or hold shift and drag to select a group.` },
  { view: "health", scroll: "main", spot: ".stats", text: (D) => { const f = facts(D); return `Data health. ${f.types} issue types and ${fmtInt(f.issues)} rows were fixed or flagged. Revenue now reconciles on every row, up from ${fmtPct(f.revBefore, 1)}, and missing months stay missing, never zero.`; } },
  { view: "anomalies", filters: { sku: ["ELA-008"], region: ["North America"] }, scroll: "main", spot: ".chart", text: () => `The anomaly monitor separates errors from real events. Errors are fixed. Real events are kept and modelled. On this electrical assemblies SKU the chip shortage shows up as supply constraint flags, each with a reason and an action.` },
  { view: "demand", filters: { family: ["Hydraulic Systems"] }, scroll: "main", spot: ".grid .card", text: () => `The demand explorer drills from family to SKU to region to customer with the shared filters, and shows seasonality, zero months and ordering cycles for whatever is in scope.` },
  { view: "stockouts", filters: {}, scroll: "main", spot: ".chart", text: (D) => `Stockouts and lost sales. About ${fmtCompact(facts(D).lost, 0)} units were asked for and never shipped. Recorded months come from the stockout file, the rest are inferred.` },
  { view: "macro", filters: {}, scroll: "main", spot: ".card", text: () => `Each family follows its own leading indicator. Hydraulic systems follow the ISM purchasing managers index about three months ahead. The scrubber slides an indicator against demand so you can see the lead.` },
  { view: "forecast", filters: {}, range: null, scroll: "main", spot: ".stats", text: (D) => { const f = facts(D); return `The backtest scores five origins, each on a full nineteen month horizon, out of sample. Error is ${fmtPct(f.fin.w, 1)} at SKU level against ${fmtPct(f.naive.w, 1)} for seasonal naive, and ${fmtPct(f.fam, 1)} at family level. The P10 to P90 range covers ${fmtPct(f.cov, 1)} of actuals.`; } },
  { view: "forecast", scroll: ".grid", spot: ".grid .card", text: () => `The final forecast averages four models with equal weights: our LightGBM ensemble and three models from two independent solutions. They make different errors, so the average beats each of them in every fold.` },
  { view: "whatif", scroll: "main", spot: ".grid .card", text: () => `The what-if view shifts an indicator from a chosen month. Drop the purchasing managers index by three points and the forecast moves through each family's measured sensitivity and lead.` },
  { view: "procurement", scroll: "main", spot: ".chart", text: (D) => `Procurement plans to P90, which covers nine months in ten. The safety buffer is about ${fmtPct(facts(D).buffer, 0)} above P50 at SKU level, and much smaller for the portfolio as a whole.` },
  { view: "exceptions", scroll: "main", spot: ".card", text: (D) => `${fmtInt(facts(D).exc)} series need a planner's judgement: lost accounts, large changes and known events, ranked by units at stake. Open any row to see the series and mark it reviewed.` },
  { view: "overview", filters: {}, range: null, scroll: "main", text: () => `One command rebuilds everything, and this dashboard reads only the pipeline outputs. Press control K to search any view, filter or SKU. Thank you.` },
];

export function storyText(D: Data, i: number): string { return STEPS[i].text(D); }

export function Story({ D }: { D: Data }) {
  const st = useUI((s) => s.story), setStory = useUI((s) => s.setStory);
  const timer = useRef<number | null>(null);
  const apply = (i: number) => {
    const s = STEPS[i], u = useUI.getState();
    u.setView(s.view);
    if (s.filters !== undefined) {
      const f = emptyFilters();
      for (const k of FILTER_KEYS) f[k] = (s.filters[k] ?? []).map((n) => D.dims[k].indexOf(n)).filter((x) => x >= 0);
      useUI.setState({ filters: f, pick: null });
    }
    if (s.range !== undefined) u.setRange(s.range ? [D.months.indexOf(s.range[0]), D.months.indexOf(s.range[1])] : null);
    u.setHover(s.hover ? D.months.indexOf(s.hover) : null);
    document.querySelectorAll("[data-spot]").forEach((e) => e.removeAttribute("data-spot"));
    window.setTimeout(() => {
      const root = document.querySelector("main.page"), sc = s.scroll && s.scroll !== "main" ? root?.querySelector(s.scroll) : null;
      if (sc) (sc as HTMLElement).scrollIntoView({ behavior: "smooth", block: "start" }); else window.scrollTo({ top: 0, behavior: "smooth" });
      const sp = s.spot ? root?.querySelector(s.spot) : null;
      if (sp) (sp as HTMLElement).setAttribute("data-spot", "true");
    }, 650);
  };
  useEffect(() => { if (st.on) apply(st.i); else document.querySelectorAll("[data-spot]").forEach((e) => e.removeAttribute("data-spot")); }, [st.on, st.i]);   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (timer.current) window.clearTimeout(timer.current);
    if (!st.on || !st.playing) return;
    const words = storyText(D, st.i).split(/\s+/).length, ms = Math.max(7000, (words / 2.6) * 1000 + 2000);
    timer.current = window.setTimeout(() => { if (st.i < STEPS.length - 1) setStory({ i: st.i + 1 }); else setStory({ playing: false }); }, ms);
    return () => { if (timer.current) window.clearTimeout(timer.current); };
  }, [st.on, st.playing, st.i, D, setStory]);
  useEffect(() => {
    (window as any).celeris = { ...((window as any).celeris ?? {}), story: { count: STEPS.length, text: (i: number) => storyText(D, i), go: (i: number) => setStory({ on: true, i, playing: false }), stop: () => setStory({ on: false, playing: false }) } };
  }, [D, setStory]);
  if (!st.on) return null;
  return (
    <div className="story" role="region" aria-label="Guided tour" aria-live="polite">
      <div className="step">Step {st.i + 1} of {STEPS.length}</div>
      <div className="cap">{storyText(D, st.i)}</div>
      <div className="bar">{STEPS.map((_, k) => <i key={k} data-done={k < st.i} data-cur={k === st.i} onClick={() => setStory({ i: k })} role="button" aria-label={`Step ${k + 1}`} />)}</div>
      <div className="ctl">
        <button className="btn icon" aria-label="Previous step" disabled={st.i === 0} onClick={() => setStory({ i: st.i - 1 })}><SkipBack /></button>
        <button className="btn primary" onClick={() => setStory({ playing: !st.playing })}>{st.playing ? <><Pause />Pause</> : <><Play />Play</>}</button>
        <button className="btn icon" aria-label="Next step" disabled={st.i === STEPS.length - 1} onClick={() => setStory({ i: st.i + 1 })}><SkipForward /></button>
        <div className="grow" />
        <span className="t">Esc to close</span>
        <button className="btn icon ghost" aria-label="Close the tour" onClick={() => setStory({ on: false, playing: false })}><X /></button>
      </div>
    </div>
  );
}
