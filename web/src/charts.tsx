import { scaleLinear } from "d3-scale";
import { area as d3area, curveStepAfter as stepAfter, line as d3line } from "d3-shape";
import { ReactNode, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { fmtCompact, fmtMonth, fmtMonthShort, clamp, useSize, cssVar } from "./lib";
import { useUI } from "./store";

// ================================================================================================================
// Time chart: lines, hatched ranges, pins, marks, synced crosshair, drag to zoom. The forecast zone is hatched.
// ================================================================================================================
export interface TLine { id: string; label: string; y: ArrayLike<number>; color: string; w?: number; dash?: string; op?: number; step?: boolean; fmt?: (v: number) => string; end?: string; from?: number; to?: number; tipFrom?: number; hideTip?: boolean }
export interface TBand { id: string; label: string; lo: ArrayLike<number>; hi: ArrayLike<number>; from: number; to: number; fmt?: (v: number) => string }
export interface TMark { m: number; y: number; color: string; r?: number; label?: string }
export interface TPin { id: string; from: number; to: number; label: string; detail?: string }
export interface TimeChartProps {
  months: string[]; range: [number, number]; cut?: number; height?: number; lines: TLine[]; bands?: TBand[]; marks?: TMark[]; pins?: TPin[];
  yFmt?: (v: number) => string; yMin?: number; yMax?: number; onBrush?: (a: number, b: number) => void; onReset?: () => void;
  extraTip?: (m: number) => ReactNode; label: string; ylabel?: string; onMark?: (m: TMark) => void; baseline?: number;
}

function Hatch({ id }: { id: string }) {
  return (
    <defs>
      <pattern id={id} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1="0" y1="0" x2="0" y2="7" stroke="var(--accent)" strokeWidth="1" opacity="0.32" />
      </pattern>
    </defs>
  );
}

export function xTicks(months: string[], a: number, b: number) {
  const span = b - a, out: { i: number; label: string; major: boolean }[] = [];
  for (let i = Math.ceil(a); i <= Math.floor(b); i++) {
    const mo = +months[i].slice(5, 7);
    if (span > 48) { if (mo === 1) out.push({ i, label: months[i].slice(0, 4), major: true }); }
    else if (span > 20) { if (mo === 1 || mo === 7) out.push({ i, label: mo === 1 ? months[i].slice(0, 4) : "Jul", major: mo === 1 }); }
    else if (span > 10) { if ((mo - 1) % 3 === 0) out.push({ i, label: fmtMonthShort(months[i]), major: mo === 1 }); }
    else out.push({ i, label: fmtMonthShort(months[i]), major: mo === 1 });
  }
  return out;
}

export function TimeChart(p: TimeChartProps) {
  const { months, range, cut, height = 320, lines, bands = [], marks = [], pins = [], yFmt = (v) => fmtCompact(v, 1), yMin = 0, onBrush, onReset, extraTip, label } = p;
  const [ref, { w }] = useSize<HTMLDivElement>();
  const uid = useId().replace(/:/g, "");
  const hoverM = useUI((s) => s.hoverM), setHover = useUI((s) => s.setHover), storyOn = useUI((s) => s.story.on);
  const [active, setActive] = useState(false);
  const [drag, setDrag] = useState<{ a: number; b: number } | null>(null);
  const hasEnd = lines.some((l) => l.end);
  const m = { l: 56, r: hasEnd ? 92 : 20, t: pins.length ? 62 : 14, b: 28 };
  const laneY = (lane: number) => m.t - 52 + lane * 13;
  const iw = Math.max(40, w - m.l - m.r), ih = height - m.t - m.b;
  const [a, b] = range;
  const x = useCallback((i: number) => m.l + ((i - a) / Math.max(1e-6, b - a)) * iw, [a, b, iw, m.l]);
  const i0 = Math.max(0, Math.floor(a)), i1 = Math.min(months.length - 1, Math.ceil(b));
  const ymax = useMemo(() => {
    if (p.yMax !== undefined) return p.yMax;
    let mx = 0;
    for (const l of lines) for (let i = Math.max(i0, l.from ?? 0); i <= Math.min(i1, l.to ?? 1e9); i++) { const v = l.y[i]; if (v > mx) mx = v; }
    for (const bd of bands) for (let i = Math.max(i0, bd.from); i <= Math.min(i1, bd.to); i++) { const v = bd.hi[i - bd.from]; if (v > mx) mx = v; }
    return mx * 1.05 || 1;
  }, [lines, bands, i0, i1, p.yMax]);
  const ys = useMemo(() => scaleLinear().domain([yMin, ymax]).range([ih, 0]).nice(4), [yMin, ymax, ih]);
  const yTicks = ys.ticks(4);
  const idx = useMemo(() => { const o: number[] = []; for (let i = Math.max(0, i0 - 1); i <= Math.min(months.length - 1, i1 + 1); i++) o.push(i); return o; }, [i0, i1, months.length]);
  const pathOf = (l: TLine) => {
    const lo = l.from ?? 0, hi = l.to ?? months.length - 1;
    const g = d3line<number>().defined((i) => i >= lo && i <= hi && Number.isFinite(l.y[i])).x((i) => x(i)).y((i) => m.t + ys(l.y[i]));
    if (l.step) g.curve(stepAfter);
    return g(idx) ?? "";
  };
  const bandPath = (bd: TBand) => {
    const ii = idx.filter((i) => i >= bd.from && i <= bd.to);
    return d3area<number>().x((i) => x(i)).y0((i) => m.t + ys(bd.lo[i - bd.from])).y1((i) => m.t + ys(bd.hi[i - bd.from]))(ii) ?? "";
  };
  const cutX = cut !== undefined ? x(cut - 0.5) : NaN;
  const ticks = xTicks(months, a, b);
  const toM = (clientX: number, el: SVGElement) => {
    const r = el.getBoundingClientRect();
    return clamp(Math.round(a + ((clientX - r.left) / r.width) * (b - a)), Math.ceil(a), Math.floor(b));
  };
  // pin lanes: greedy so labels do not overlap
  const laid = useMemo(() => {
    const ends = [-1e9, -1e9, -1e9, -1e9], out: (TPin & { lane: number; px: number })[] = [];
    [...pins].sort((u, v) => u.from - v.from).forEach((pn) => {
      if (pn.to < a || pn.from > b) return;
      const px = x(Math.max(pn.from, a)), wid = pn.label.length * 6.4 + 16;
      let lane = ends.findIndex((e) => e + 6 < px);
      if (lane < 0) lane = ends.indexOf(Math.min(...ends));
      ends[lane] = px + wid;
      out.push({ ...pn, lane, px });
    });
    return out;
  }, [pins, a, b, x]);
  const tipOn = hoverM !== null && hoverM >= a && hoverM <= b;
  const hx = tipOn ? x(hoverM as number) : 0;
  const flip = hx > w * 0.58;
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const cur = hoverM ?? Math.round((a + b) / 2);
    setHover(clamp(cur + (e.key === "ArrowRight" ? 1 : -1), Math.ceil(a), Math.floor(b)));
    setActive(true);
  };
  const lineLabels = useMemo(() => {
    const ls = lines.filter((l) => l.end).map((l) => {
      let j = Math.min(i1, l.to ?? 1e9); while (j > i0 && !Number.isFinite(l.y[j])) j--;
      return Number.isFinite(l.y[j]) ? { l, y: m.t + ys(l.y[j]) } : null;
    }).filter((x): x is { l: TLine; y: number } => x !== null).sort((u, v) => u.y - v.y);
    for (let k = 1; k < ls.length; k++) if (ls[k].y - ls[k - 1].y < 14) ls[k].y = ls[k - 1].y + 14;
    return ls;
  }, [lines, i0, i1, ys, m.t]);
  return (
    <div className="chart" ref={ref} style={{ height }}>
      {w > 0 && (
        <svg width={w} height={height} role="img" aria-label={label} tabIndex={0} onKeyDown={onKey}>
          <Hatch id={`h${uid}`} />
          <clipPath id={`c${uid}`}><rect x={m.l} y={m.t - 1} width={iw} height={ih + 2} /></clipPath>
          {yTicks.map((t) => (
            <g key={t}>
              <line className="gl" x1={m.l} x2={m.l + iw} y1={m.t + ys(t)} y2={m.t + ys(t)} />
              <text className="ax" x={m.l - 10} y={m.t + ys(t) + 4} textAnchor="end">{yFmt(t)}</text>
            </g>
          ))}
          {ticks.map((t) => (
            <g key={t.i}>
              <line className="gl" x1={x(t.i)} x2={x(t.i)} y1={m.t + ih} y2={m.t + ih + 4} />
              <text className={`ax ${t.major ? "hi" : ""}`} x={x(t.i)} y={m.t + ih + 18} textAnchor="middle">{t.label}</text>
            </g>
          ))}
          {Number.isFinite(cutX) && cutX < m.l + iw && (
            <g>
              <rect x={Math.max(cutX, m.l)} y={m.t} width={m.l + iw - Math.max(cutX, m.l)} height={ih} fill={`url(#h${uid})`} opacity="0.55" />
              {cutX >= m.l && <line className="cut" x1={cutX} x2={cutX} y1={m.t - 4} y2={m.t + ih} />}
              <text className="cut-l" x={cutX >= m.l + 150 ? cutX - 8 : Math.max(cutX, m.l) + 8} y={m.t + ih - 10} textAnchor={cutX >= m.l + 150 ? "end" : "start"}>Forecast from {fmtMonth(months[cut as number])}</text>
            </g>
          )}
          {p.baseline !== undefined && <line className="gl" x1={m.l} x2={m.l + iw} y1={m.t + ys(p.baseline)} y2={m.t + ys(p.baseline)} style={{ stroke: "var(--line-2)" }} />}
          <g clipPath={`url(#c${uid})`}>
            {bands.map((bd) => (
              <g key={bd.id}>
                <path d={bandPath(bd)} fill="var(--accent)" opacity="0.13" />
                <path d={bandPath(bd)} fill={`url(#h${uid})`} />
              </g>
            ))}
            {lines.map((l) => <path key={l.id} className="ln" d={pathOf(l)} stroke={l.color} strokeWidth={l.w ?? 1.75} strokeDasharray={l.dash} opacity={l.op ?? 1} />)}
            {marks.map((mk, k) => mk.m >= a && mk.m <= b && (
              <circle key={k} cx={x(mk.m)} cy={m.t + ys(mk.y)} r={mk.r ?? 4} fill={mk.color} stroke="var(--card)" strokeWidth="1.5" onClick={() => p.onMark?.(mk)} style={{ cursor: p.onMark ? "pointer" : undefined }}>
                {mk.label && <title>{mk.label}</title>}
              </circle>
            ))}
          </g>
          {laid.map((pn) => (
            <g key={pn.id}>
              <line className="pin" x1={pn.px} x2={pn.px} y1={laneY(pn.lane) + 4} y2={m.t + ih} />
              {pn.to > pn.from && <line x1={pn.px} x2={Math.min(m.l + iw, x(pn.to))} y1={laneY(pn.lane) + 4} y2={laneY(pn.lane) + 4} stroke="var(--text-3)" strokeWidth="1.5" />}
              <text className="pin-t" x={pn.px + 4} y={laneY(pn.lane)}>{pn.label}<title>{pn.detail ?? pn.label}</title></text>
            </g>
          ))}
          {lineLabels.map(({ l, y }) => <text key={l.id} className="lbl" x={m.l + iw + 8} y={y + 4} fill={l.color === "var(--accent)" ? "var(--accent-text)" : l.color}>{l.end}</text>)}
          {tipOn && (
            <g pointerEvents="none">
              <line className="xh" x1={hx} x2={hx} y1={m.t} y2={m.t + ih} />
              {lines.map((l) => Number.isFinite(l.y[hoverM as number]) && ((l.tipFrom ?? l.from) === undefined || (hoverM as number) >= (l.tipFrom ?? l.from)!) && (l.to === undefined || (hoverM as number) <= l.to) && (
                <circle key={l.id} cx={hx} cy={m.t + ys(l.y[hoverM as number])} r="3.5" fill={l.color} stroke="var(--card)" strokeWidth="1.5" />
              ))}
            </g>
          )}
          {drag && <rect x={x(Math.min(drag.a, drag.b))} y={m.t} width={Math.abs(x(drag.b) - x(drag.a))} height={ih} fill="var(--accent-soft)" stroke="var(--accent)" strokeWidth="1" pointerEvents="none" />}
          <rect className="hit" x={m.l} y={m.t} width={iw} height={ih}
            onPointerMove={(e) => { setActive(true); setHover(toM(e.clientX, e.currentTarget)); if (drag) setDrag({ a: drag.a, b: toM(e.clientX, e.currentTarget) }); }}
            onPointerLeave={() => { if (!drag) { setActive(false); setHover(null); } }}
            onPointerDown={(e) => { if (!onBrush) return; e.currentTarget.setPointerCapture(e.pointerId); const mm = toM(e.clientX, e.currentTarget); setDrag({ a: mm, b: mm }); }}
            onPointerUp={(e) => { if (drag) { const lo = Math.min(drag.a, drag.b), hi = Math.max(drag.a, drag.b); if (hi - lo >= 2 && onBrush) onBrush(lo, hi); setDrag(null); e.currentTarget.releasePointerCapture(e.pointerId); } }}
            onDoubleClick={() => onReset?.()} />
        </svg>
      )}
      {tipOn && (active || storyOn) && w > 0 && (
        <div className="tip" style={{ top: m.t + 6, left: flip ? undefined : Math.min(hx + 14, w - 200), right: flip ? w - hx + 14 : undefined }}>
          <div className="th">{fmtMonth(months[hoverM as number])}</div>
          {lines.filter((l) => !l.hideTip && Number.isFinite(l.y[hoverM as number]) && ((l.tipFrom ?? l.from) === undefined || (hoverM as number) >= (l.tipFrom ?? l.from)!) && (l.to === undefined || (hoverM as number) <= l.to)).map((l) => (
            <div className="tr2" key={l.id}><span><i style={{ background: l.color }} />{l.label}</span><b>{(l.fmt ?? yFmt)(l.y[hoverM as number])}</b></div>
          ))}
          {bands.filter((bd) => (hoverM as number) >= bd.from && (hoverM as number) <= bd.to).map((bd) => (
            <div className="tr2" key={bd.id}><span>{bd.label}</span><b>{(bd.fmt ?? yFmt)(bd.lo[(hoverM as number) - bd.from])} to {(bd.fmt ?? yFmt)(bd.hi[(hoverM as number) - bd.from])}</b></div>
          ))}
          {laid.filter((pn) => (hoverM as number) >= pn.from && (hoverM as number) <= Math.max(pn.from, pn.to)).map((pn) => <div className="tn" key={pn.id}>{pn.detail ?? pn.label}</div>)}
          {extraTip?.(hoverM as number)}
        </div>
      )}
    </div>
  );
}

// ================================================================================================================
// Navigator: a strip with the whole history and forecast, with a draggable window that sets the chart range
// ================================================================================================================
export function Navigator({ months, range, onRange, values, cut, height = 44 }: { months: string[]; range: [number, number]; onRange: (r: [number, number]) => void; values: ArrayLike<number>; cut: number; height?: number }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const n = months.length - 1, mx = useMemo(() => { let v = 1; for (let i = 0; i < values.length; i++) if (values[i] > v) v = values[i]; return v; }, [values]);
  const px = (i: number) => (i / n) * w, ix = (p: number) => clamp((p / w) * n, 0, n);
  const mode = useRef<null | { kind: "l" | "r" | "move" | "new"; start: number; r: [number, number] }>(null);
  const path = (from: number, to: number) => {
    const g = d3area<number>().x((i) => px(i)).y0(height - 2).y1((i) => 2 + (height - 6) * (1 - values[i] / mx)).defined((i) => Number.isFinite(values[i]));
    const ii: number[] = []; for (let i = from; i <= to; i++) ii.push(i);
    return g(ii) ?? "";
  };
  const down = (e: React.PointerEvent, kind: "l" | "r" | "move" | "new") => {
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    const r = (ref.current as HTMLDivElement).getBoundingClientRect();
    mode.current = { kind, start: ix(e.clientX - r.left), r: [...range] as [number, number] };
    if (kind === "new") { const c = ix(e.clientX - r.left), half = (range[1] - range[0]) / 2; onRange([clamp(c - half, 0, n - 2 * half), clamp(c + half, 2 * half, n)] as [number, number]); mode.current = { kind: "move", start: c, r: [clamp(c - half, 0, n - 2 * half), clamp(c + half, 2 * half, n)] }; }
  };
  const move = (e: React.PointerEvent) => {
    const md = mode.current; if (!md) return;
    const r = (ref.current as HTMLDivElement).getBoundingClientRect(), c = ix(e.clientX - r.left), d = c - md.start;
    let [a, b] = md.r;
    if (md.kind === "l") a = clamp(a + d, 0, b - 3);
    else if (md.kind === "r") b = clamp(b + d, a + 3, n);
    else { const wd = b - a; a = clamp(a + d, 0, n - wd); b = a + wd; }
    onRange([Math.round(a * 4) / 4, Math.round(b * 4) / 4]);
  };
  return (
    <div className="chart nav-strip" ref={ref} style={{ height }} onPointerMove={move} onPointerUp={() => (mode.current = null)}>
      {w > 0 && (
        <svg width={w} height={height} role="group" aria-label="Time window">
          <path d={path(0, cut - 1)} fill="var(--text-3)" opacity="0.35" />
          <path d={path(cut, n)} fill="var(--accent)" opacity="0.5" />
          <rect x={0} y={0} width={w} height={height} fill="transparent" onPointerDown={(e) => down(e, "new")} style={{ cursor: "pointer" }} />
          <rect x={px(range[0])} y={0} width={Math.max(8, px(range[1]) - px(range[0]))} height={height} fill="var(--text)" opacity="0.07" onPointerDown={(e) => down(e, "move")} style={{ cursor: "grab" }} />
          <rect x={px(range[0])} y={0} width={Math.max(8, px(range[1]) - px(range[0]))} height={height} fill="none" stroke="var(--text-2)" strokeWidth="1" pointerEvents="none" />
          <rect x={px(range[0]) - 4} y={height / 2 - 10} width={8} height={20} rx={3} fill="var(--raised-2)" stroke="var(--text-2)" onPointerDown={(e) => down(e, "l")} style={{ cursor: "ew-resize" }} />
          <rect x={px(range[1]) - 4} y={height / 2 - 10} width={8} height={20} rx={3} fill="var(--raised-2)" stroke="var(--text-2)" onPointerDown={(e) => down(e, "r")} style={{ cursor: "ew-resize" }} />
        </svg>
      )}
    </div>
  );
}

// ================================================================================================================
// Stacked bars over months (shortfalls, flagged months)
// ================================================================================================================
export interface BStack { id: string; label: string; color: string; v: ArrayLike<number> }
export function TimeBars({ months, range, cut, height = 260, stacks, yFmt = (v) => fmtCompact(v, 1), label, line }: { months: string[]; range: [number, number]; cut?: number; height?: number; stacks: BStack[]; yFmt?: (v: number) => string; label: string; line?: TLine }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const hoverM = useUI((s) => s.hoverM), setHover = useUI((s) => s.setHover);
  const [active, setActive] = useState(false);
  const m = { l: 56, r: 20, t: 14, b: 28 };
  const iw = Math.max(40, w - m.l - m.r), ih = height - m.t - m.b;
  const [a, b] = range, n = Math.floor(b) - Math.ceil(a) + 1;
  const bw = Math.max(1, iw / n - (iw / n > 6 ? 2 : 0.5));
  const x = (i: number) => m.l + ((i - a + 0.5) / (b - a + 1)) * iw;
  let mx = 0;
  const tot = (i: number) => stacks.reduce((s, k) => s + (Number.isFinite(k.v[i]) ? k.v[i] : 0), 0);
  for (let i = Math.ceil(a); i <= Math.floor(b); i++) mx = Math.max(mx, tot(i), line && Number.isFinite(line.y[i]) ? line.y[i] : 0);
  const ys = scaleLinear().domain([0, mx * 1.05 || 1]).range([ih, 0]).nice(4);
  const ticks = xTicks(months, a, b);
  const on = hoverM !== null && hoverM >= a && hoverM <= b;
  const lp = line ? d3line<number>().defined((i) => Number.isFinite(line.y[i])).x((i) => x(i)).y((i) => m.t + ys(line.y[i]))(Array.from({ length: n }, (_, k) => Math.ceil(a) + k)) : null;
  return (
    <div className="chart" ref={ref} style={{ height }}>
      {w > 0 && (
        <svg width={w} height={height} role="img" aria-label={label}>
          {ys.ticks(4).map((t) => (
            <g key={t}><line className="gl" x1={m.l} x2={m.l + iw} y1={m.t + ys(t)} y2={m.t + ys(t)} /><text className="ax" x={m.l - 10} y={m.t + ys(t) + 4} textAnchor="end">{yFmt(t)}</text></g>
          ))}
          {ticks.map((t) => <text key={t.i} className={`ax ${t.major ? "hi" : ""}`} x={x(t.i)} y={m.t + ih + 18} textAnchor="middle">{t.label}</text>)}
          {cut !== undefined && cut <= b && <line className="cut" x1={m.l + ((cut - a) / (b - a + 1)) * iw} x2={m.l + ((cut - a) / (b - a + 1)) * iw} y1={m.t} y2={m.t + ih} />}
          {Array.from({ length: n }, (_, k) => {
            const i = Math.ceil(a) + k;
            let acc = 0;
            return (
              <g key={i} opacity={on && hoverM !== i ? 0.55 : 1}>
                {stacks.map((s) => {
                  const v = Number.isFinite(s.v[i]) ? s.v[i] : 0, y1 = m.t + ys(acc + v), h = Math.max(0, ys(acc) - ys(acc + v));
                  acc += v;
                  return v > 0 ? <rect key={s.id} x={x(i) - bw / 2} y={y1} width={bw} height={h} fill={s.color} /> : null;
                })}
              </g>
            );
          })}
          {lp && line && <path className="ln" d={lp} stroke={line.color} strokeWidth={line.w ?? 1.5} />}
          <rect className="hit" x={m.l} y={m.t} width={iw} height={ih} onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setActive(true); setHover(clamp(Math.floor(a + ((e.clientX - r.left) / r.width) * (b - a + 1)), Math.ceil(a), Math.floor(b))); }}
            onPointerLeave={() => { setActive(false); setHover(null); }} />
        </svg>
      )}
      {on && active && (
        <div className="tip" style={{ top: m.t + 6, left: x(hoverM as number) > w * 0.58 ? undefined : x(hoverM as number) + 14, right: x(hoverM as number) > w * 0.58 ? w - x(hoverM as number) + 14 : undefined }}>
          <div className="th">{fmtMonth(months[hoverM as number])}</div>
          {stacks.filter((s) => s.v[hoverM as number] > 0).map((s) => <div className="tr2" key={s.id}><span><i style={{ background: s.color }} />{s.label}</span><b>{yFmt(s.v[hoverM as number])}</b></div>)}
          {line && Number.isFinite(line.y[hoverM as number]) && <div className="tr2"><span><i style={{ background: line.color }} />{line.label}</span><b>{yFmt(line.y[hoverM as number])}</b></div>}
        </div>
      )}
    </div>
  );
}

// ================================================================================================================
// Ranked list with thin bars (the quiet chart: comparison and share)
// ================================================================================================================
export interface BarRow { key: string | number; label: string; color?: string; a: number; b?: number; vv: ReactNode; on?: boolean; hint?: string }
export function BarList({ rows, max, onClick, onHover, aColor = "var(--text-3)", bColor = "var(--accent)", lead = false }: { rows: BarRow[]; max?: number; onClick?: (r: BarRow) => void; onHover?: (k: string | number | null) => void; aColor?: string; bColor?: string; lead?: boolean }) {
  const mx = max ?? Math.max(1e-9, ...rows.map((r) => Math.max(r.a, r.b ?? 0)));
  return (
    <div className="list" onPointerLeave={() => onHover?.(null)}>
      {rows.map((r, ri) => {
        const inner = (
          <>
            <span className="nm">{r.color && <i style={{ background: r.color }} />}<span title={r.hint ?? r.label}>{r.label}</span></span>
            <span className="tr">
              {r.b !== undefined ? (<><b className="b1" style={{ width: `${(100 * r.a) / mx}%`, background: aColor }} /><b className="b2" style={{ width: `${(100 * r.b) / mx}%`, background: bColor }} /></>)
                : <b style={{ width: `${(100 * r.a) / mx}%`, background: r.color ?? (lead && ri === 0 ? bColor : aColor) }} />}
            </span>
            <span className="vv">{r.vv}</span>
          </>
        );
        return onClick ? <button key={r.key} className="rrow" aria-pressed={!!r.on} onClick={() => onClick(r)} onPointerEnter={() => onHover?.(r.key)} onFocus={() => onHover?.(r.key)}>{inner}</button>
          : <div key={r.key} className="rrow" onPointerEnter={() => onHover?.(r.key)}>{inner}</div>;
      })}
    </div>
  );
}

// ================================================================================================================
// Heat grid
// ================================================================================================================
export function Heat({ rows, cols, values, tone, fmt, onCell, rowW = 96, cellH = 30, title, outline }: {
  rows: string[]; cols: string[]; values: (number | null | undefined)[][]; tone: (v: number) => { bg: string; ink: string }; fmt: (v: number) => string; onCell?: (r: number, c: number) => void; rowW?: number; cellH?: number; title?: (r: number, c: number, v: number) => string; outline?: (r: number, c: number) => boolean;
}) {
  useUI((s) => s.theme);
  return (
    <div role="table" style={{ display: "grid", gridTemplateColumns: `${rowW}px repeat(${cols.length}, minmax(0, 1fr))`, gap: 2, fontSize: 12 }}>
      <div />
      {cols.map((c) => <div key={c} className="mono muted" style={{ textAlign: "center", paddingBottom: 4, fontSize: 11 }}>{c}</div>)}
      {rows.map((r, ri) => (
        <div key={r} style={{ display: "contents" }}>
          <div className="dim" style={{ display: "flex", alignItems: "center", height: cellH, paddingRight: 8, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r}</div>
          {cols.map((c, ci) => {
            const v = values[ri]?.[ci];
            const ok = v !== null && v !== undefined && Number.isFinite(v);
            const tn = ok ? tone(v as number) : null;
            return (
              <button key={c} className="mono" disabled={!onCell} onClick={() => onCell?.(ri, ci)} title={ok && title ? title(ri, ci, v as number) : undefined}
                style={{ height: cellH, borderRadius: 4, background: tn ? tn.bg : "var(--raised)", fontSize: 11, color: tn ? tn.ink : "var(--text)", cursor: onCell ? "pointer" : "default", transition: "background-color 300ms var(--ease)",
                  boxShadow: outline?.(ri, ci) ? "inset 0 0 0 1.5px var(--text)" : undefined }}>
                {ok ? fmt(v as number) : ""}
              </button>
            );
          })}
        </div>
      ))}
    </div>
  );
}

// ================================================================================================================
// Virtual table: fixed rows, sortable columns
// ================================================================================================================
export interface Col<T> { key: string; label: string; w: string; align?: "r"; render?: (r: T) => ReactNode; sort?: (a: T, b: T) => number }
export function VTable<T>({ rows, cols, height = 420, rowH = 36, onRow, empty = "Nothing in scope" }: { rows: T[]; cols: Col<T>[]; height?: number; rowH?: number; onRow?: (r: T) => void; empty?: string }) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 } | null>(null);
  const [top, setTop] = useState(0);
  const el = useRef<HTMLDivElement>(null);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const c = cols.find((k) => k.key === sort.key);
    return c?.sort ? [...rows].sort((u, v) => sort.dir * c.sort!(u, v)) : rows;
  }, [rows, sort, cols]);
  useEffect(() => { if (el.current) el.current.scrollTop = 0; setTop(0); }, [rows]);
  const grid = cols.map((c) => c.w).join(" ");
  const minW = cols.reduce((a, c) => { const m = /(\d+)px/.exec(c.w); return a + (m ? +m[1] : 120) + 12; }, 24);
  const start = Math.max(0, Math.floor(top / rowH) - 6), end = Math.min(sorted.length, Math.ceil((top + height) / rowH) + 6);
  return (
    <div className="tbl" style={{ overflowX: "auto" }}>
      <div style={{ minWidth: minW }}>
      <div className="th" style={{ gridTemplateColumns: grid }}>
        {cols.map((c) => (
          <div key={c.key} className={c.align === "r" ? "r" : ""} style={{ fontFamily: "var(--sans)" }}>
            {c.sort ? <button onClick={() => setSort(sort?.key === c.key ? { key: c.key, dir: (sort.dir * -1) as 1 | -1 } : { key: c.key, dir: -1 })} style={{ justifyContent: c.align === "r" ? "flex-end" : undefined }}>
              {c.label}{sort?.key === c.key ? (sort.dir === -1 ? " ↓" : " ↑") : ""}</button> : c.label}
          </div>
        ))}
      </div>
      <div className="tbl-scroll" ref={el} style={{ height: Math.min(height, Math.max(rowH * 2, sorted.length * rowH)) }} onScroll={(e) => setTop((e.target as HTMLDivElement).scrollTop)}>
        {sorted.length === 0 ? <div className="empty">{empty}</div> : (
          <div style={{ height: sorted.length * rowH, position: "relative" }}>
            {sorted.slice(start, end).map((r, k) => (
              <div key={start + k} className="tr" data-click={!!onRow} style={{ gridTemplateColumns: grid, position: "absolute", top: (start + k) * rowH, left: 0, right: 0 }} onClick={() => onRow?.(r)}>
                {cols.map((c) => <div key={c.key} className={`c ${c.align === "r" ? "r" : ""}`}>{c.render ? c.render(r) : String((r as Record<string, unknown>)[c.key] ?? "")}</div>)}
              </div>
            ))}
          </div>
        )}
      </div>
      </div>
    </div>
  );
}

// ================================================================================================================
// Portfolio map: every SKU-region series as a point (volume against outlook). Canvas, zoom, pan, box select.
// ================================================================================================================
export interface MapPoint { s: number; x: number; y: number; fam: number }
export function PortfolioMap({ pts, mask, height = 440, onClickPoint, onBox, tip, selected }: {
  pts: MapPoint[]; mask: Uint8Array; height?: number; onClickPoint: (p: MapPoint) => void; onBox: (ids: number[]) => void; tip: (p: MapPoint) => ReactNode; selected?: number | null;
}) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const cv = useRef<HTMLCanvasElement>(null);
  const theme = useUI((s) => s.theme), hoverFam = useUI((s) => s.hoverFam);
  const ext = useMemo(() => {
    const xs = pts.map((p) => p.x).sort((u, v) => u - v), ysx = pts.map((p) => p.y).sort((u, v) => u - v);
    const q = (arr: number[], f: number) => arr[Math.floor(f * (arr.length - 1))];
    return { x0: q(xs, 0.002) - 0.08, x1: q(xs, 0.998) + 0.08, y0: Math.max(-1, q(ysx, 0.01) - 0.08), y1: Math.min(3, q(ysx, 0.985) + 0.12) };
  }, [pts]);
  const [view, setView] = useState(ext);
  useEffect(() => setView(ext), [ext]);
  const [hover, setHover] = useState<{ p: MapPoint; px: number; py: number } | null>(null);
  const [box, setBox] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const m = { l: 56, r: 16, t: 12, b: 36 };
  const iw = Math.max(40, w - m.l - m.r), ih = height - m.t - m.b;
  const sx = (v: number) => m.l + ((v - view.x0) / (view.x1 - view.x0)) * iw, sy = (v: number) => m.t + (1 - (v - view.y0) / (view.y1 - view.y0)) * ih;
  const ix = (px: number) => view.x0 + ((px - m.l) / iw) * (view.x1 - view.x0), iy = (py: number) => view.y0 + (1 - (py - m.t) / ih) * (view.y1 - view.y0);
  useEffect(() => {
    const c = cv.current; if (!c || !w) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = height * dpr;
    const g = c.getContext("2d") as CanvasRenderingContext2D;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, height);
    const line = cssVar("--line"), t3 = cssVar("--text-3"), t2 = cssVar("--text-2"), fam = Array.from({ length: 7 }, (_, i) => cssVar(`--fam-${i}`));
    g.font = "11px 'IBM Plex Mono', monospace"; g.fillStyle = t3; g.strokeStyle = line; g.lineWidth = 1;
    const yt = scaleLinear().domain([view.y0, view.y1]).ticks(6);
    yt.forEach((t) => { const y = Math.round(sy(t)) + 0.5; g.beginPath(); g.moveTo(m.l, y); g.lineTo(m.l + iw, y); g.strokeStyle = t === 0 ? t2 : line; g.stroke(); g.textAlign = "right"; g.fillText(`${t > 0 ? "+" : ""}${Math.round(t * 100)}%`, m.l - 8, y + 4); });
    const xt = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000].filter((v) => Math.log10(v) >= view.x0 && Math.log10(v) <= view.x1);
    xt.forEach((t) => { const x = Math.round(sx(Math.log10(t))) + 0.5; g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, m.t + ih); g.strokeStyle = line; g.stroke(); g.textAlign = "center"; g.fillStyle = t3; g.fillText(`${t}`, x, m.t + ih + 16); });
    g.textAlign = "center"; g.fillStyle = t3; g.fillText("Demand over the last 12 months, units, log scale", m.l + iw / 2, height - 4);
    g.save(); g.translate(12, m.t + ih / 2); g.rotate(-Math.PI / 2); g.fillText("Forecast next 12 months against last 12", 0, 0); g.restore();
    g.save(); g.beginPath(); g.rect(m.l, m.t, iw, ih); g.clip();
    const any = mask.some((v) => v === 1) && mask.some((v) => v === 0);
    for (let pass = 0; pass < 2; pass++) {
      for (const p of pts) {
        const on = mask[p.s] === 1 && (hoverFam === null || p.fam === hoverFam);
        const dim = any || hoverFam !== null;
        if ((pass === 0) === on && dim) continue;
        const x = sx(p.x), y = sy(clamp(p.y, view.y0, view.y1));
        if (x < m.l - 6 || x > m.l + iw + 6) continue;
        g.globalAlpha = on || !dim ? 0.78 : 0.1;
        g.fillStyle = fam[p.fam % 7];
        g.beginPath(); g.arc(x, y, on || !dim ? 2.6 : 2, 0, 6.2832); g.fill();
      }
    }
    g.globalAlpha = 1;
    if (selected !== null && selected !== undefined) {
      const p = pts.find((q) => q.s === selected);
      if (p) { g.strokeStyle = cssVar("--text"); g.lineWidth = 1.5; g.beginPath(); g.arc(sx(p.x), sy(clamp(p.y, view.y0, view.y1)), 7, 0, 6.2832); g.stroke(); }
    }
    g.restore();
    if (box) { g.strokeStyle = cssVar("--accent"); g.fillStyle = cssVar("--accent-soft"); g.lineWidth = 1; g.fillRect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0); g.strokeRect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pts, mask, view, w, height, box, selected, theme, hoverFam]);
  const nearest = (px: number, py: number) => {
    let best: MapPoint | null = null, bd = 100;
    for (const p of pts) { const dx = sx(p.x) - px, dy = sy(clamp(p.y, view.y0, view.y1)) - py, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = p; } }
    return best;
  };
  const drag = useRef<null | { kind: "pan" | "box"; x: number; y: number; v: typeof view }>(null);
  const zoom = (f: number, cx: number, cy: number) => {
    setView((v) => ({ x0: cx - (cx - v.x0) * f, x1: cx + (v.x1 - cx) * f, y0: cy - (cy - v.y0) * f, y1: cy + (v.y1 - cy) * f }));
  };
  useEffect(() => {
    const el = ref.current; if (!el) return;
    const f = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoom(e.deltaY > 0 ? 1.15 : 1 / 1.15, ix(e.clientX - r.left), iy(e.clientY - r.top));
    };
    el.addEventListener("wheel", f, { passive: false });
    return () => el.removeEventListener("wheel", f);
  });
  return (
    <div className="chart" ref={ref} style={{ height }}>
      <canvas ref={cv} style={{ width: w, height, display: "block", cursor: hover ? "pointer" : "crosshair", touchAction: "none" }}
        onPointerDown={(e) => { const r = e.currentTarget.getBoundingClientRect(); e.currentTarget.setPointerCapture(e.pointerId); drag.current = { kind: e.shiftKey ? "box" : "pan", x: e.clientX - r.left, y: e.clientY - r.top, v: view }; if (e.shiftKey) setBox({ x0: e.clientX - r.left, y0: e.clientY - r.top, x1: e.clientX - r.left, y1: e.clientY - r.top }); }}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, d = drag.current;
          if (d?.kind === "pan") { const dx = ((px - d.x) / iw) * (d.v.x1 - d.v.x0), dy = ((py - d.y) / ih) * (d.v.y1 - d.v.y0); setView({ x0: d.v.x0 - dx, x1: d.v.x1 - dx, y0: d.v.y0 + dy, y1: d.v.y1 + dy }); return; }
          if (d?.kind === "box") { setBox({ x0: d.x, y0: d.y, x1: px, y1: py }); return; }
          const p = px > m.l && px < m.l + iw ? nearest(px, py) : null;
          setHover(p ? { p, px, py } : null);
        }}
        onPointerUp={(e) => {
          const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, d = drag.current; drag.current = null;
          if (d?.kind === "box" && box) {
            const xa = ix(Math.min(box.x0, box.x1)), xb = ix(Math.max(box.x0, box.x1)), ya = iy(Math.max(box.y0, box.y1)), yb = iy(Math.min(box.y0, box.y1));
            onBox(pts.filter((q) => q.x >= xa && q.x <= xb && clamp(q.y, view.y0, view.y1) >= ya && clamp(q.y, view.y0, view.y1) <= yb).map((q) => q.s)); setBox(null); return;
          }
          if (d && Math.hypot(px - d.x, py - d.y) < 4) { const p = nearest(px, py); if (p) onClickPoint(p); }
        }}
        onPointerLeave={() => setHover(null)} onDoubleClick={() => setView(ext)} />
      <div style={{ position: "absolute", right: 8, top: 8, display: "flex", gap: 4 }}>
        <button className="btn icon ghost" aria-label="Zoom in" onClick={() => zoom(0.7, (view.x0 + view.x1) / 2, (view.y0 + view.y1) / 2)}>+</button>
        <button className="btn icon ghost" aria-label="Zoom out" onClick={() => zoom(1.4, (view.x0 + view.x1) / 2, (view.y0 + view.y1) / 2)}>-</button>
        <button className="btn ghost" onClick={() => setView(ext)}>Reset view</button>
      </div>
      {hover && <div className="tip" style={{ left: Math.min(hover.px + 14, w - 240), top: Math.max(8, hover.py - 24) }}>{tip(hover.p)}</div>}
    </div>
  );
}

// ================================================================================================================
// Small x-y line chart for curves that are not calendar months (launch ramp, run-down)
// ================================================================================================================
export function LineXY({ xs, series, height = 220, yFmt = (v: number) => fmtCompact(v, 1), xFmt = (v: number) => String(v), label, yMin = 0, ref0 }: {
  xs: number[]; series: { id: string; label: string; y: number[]; color: string; dash?: string }[]; height?: number; yFmt?: (v: number) => string; xFmt?: (v: number) => string; label: string; yMin?: number; ref0?: number;
}) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hi, setHi] = useState<number | null>(null);
  const m = { l: 48, r: 16, t: 12, b: 28 }, iw = Math.max(40, w - m.l - m.r), ih = height - m.t - m.b;
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const x = (v: number) => m.l + ((v - x0) / Math.max(1e-9, x1 - x0)) * iw;
  let mx = ref0 ?? 0;
  for (const s of series) for (const v of s.y) if (v > mx) mx = v;
  const ys = scaleLinear().domain([yMin, mx * 1.05 || 1]).range([ih, 0]).nice(4);
  return (
    <div className="chart" ref={ref} style={{ height }}>
      {w > 0 && (
        <svg width={w} height={height} role="img" aria-label={label}>
          {ys.ticks(4).map((t) => <g key={t}><line className="gl" x1={m.l} x2={m.l + iw} y1={m.t + ys(t)} y2={m.t + ys(t)} /><text className="ax" x={m.l - 10} y={m.t + ys(t) + 4} textAnchor="end">{yFmt(t)}</text></g>)}
          {ref0 !== undefined && <line className="cut" x1={m.l} x2={m.l + iw} y1={m.t + ys(ref0)} y2={m.t + ys(ref0)} />}
          {xs.filter((_, i) => i % Math.ceil(xs.length / 8) === 0).map((v) => <text key={v} className="ax" x={x(v)} y={m.t + ih + 18} textAnchor="middle">{xFmt(v)}</text>)}
          {series.map((s) => <path key={s.id} className="ln" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} d={d3line<number>().x((_, i) => x(xs[i])).y((v) => m.t + ys(v))(s.y) ?? ""} />)}
          {hi !== null && <line className="xh" x1={x(xs[hi])} x2={x(xs[hi])} y1={m.t} y2={m.t + ih} />}
          {hi !== null && series.map((s) => <circle key={s.id} cx={x(xs[hi])} cy={m.t + ys(s.y[hi])} r={3.5} fill={s.color} stroke="var(--card)" strokeWidth="1.5" />)}
          <rect className="hit" x={m.l} y={m.t} width={iw} height={ih} onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setHi(clamp(Math.round(((e.clientX - r.left) / r.width) * (xs.length - 1)), 0, xs.length - 1)); }} onPointerLeave={() => setHi(null)} />
        </svg>
      )}
      {hi !== null && (
        <div className="tip" style={{ top: m.t + 6, left: x(xs[hi]) > w * 0.58 ? undefined : x(xs[hi]) + 14, right: x(xs[hi]) > w * 0.58 ? w - x(xs[hi]) + 14 : undefined }}>
          <div className="th">{xFmt(xs[hi])}</div>
          {series.map((s) => <div className="tr2" key={s.id}><span><i style={{ background: s.color }} />{s.label}</span><b>{yFmt(s.y[hi])}</b></div>)}
        </div>
      )}
    </div>
  );
}
