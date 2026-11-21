import { useMemo } from "react";
import { Data, Sel, makeSel } from "./data";
import { Seg } from "./ui";
import { TPin } from "./charts";
import { fmtMonthShort } from "./lib";
import { useUI } from "./store";

export interface VP { D: Data; sel: Sel }

export function useSel(D: Data): Sel {
  const f = useUI((s) => s.filters), p = useUI((s) => s.pick);
  return useMemo(() => makeSel(D, f, p), [D, f, p]);
}

export function useRange(D: Data): [[number, number], (r: [number, number] | null) => void, [number, number]] {
  const r = useUI((s) => s.range), set = useUI((s) => s.setRange);
  const full: [number, number] = [0, D.M - 1];
  return [r ?? full, set, full];
}

type Preset = "all" | "5y" | "3y" | "12m" | "fc";
export function RangePresets({ D, hist = false }: { D: Data; hist?: boolean }) {
  const [range, setRange, full] = useRange(D);
  const end = hist ? D.nH - 1 : D.M - 1;
  const win: Record<Preset, [number, number]> = { all: [0, end], "5y": [Math.max(0, D.nH - 60), end], "3y": [D.nH - 36, end], "12m": [D.nH - 12, end], fc: [D.nH - 3, D.M - 1] };
  const cur = (Object.keys(win) as Preset[]).find((k) => Math.round(range[0]) === win[k][0] && Math.round(range[1]) === win[k][1]) ?? ("all" as Preset);
  const opts: { value: Preset; label: string }[] = hist ? [{ value: "all", label: "All" }, { value: "5y", label: "5y" }, { value: "3y", label: "3y" }, { value: "12m", label: "12m" }]
    : [{ value: "all", label: "All" }, { value: "5y", label: "5y" }, { value: "3y", label: "3y" }, { value: "12m", label: "12m" }, { value: "fc", label: "Forecast" }];
  return <Seg label="Time window" value={cur} options={opts} onChange={(v) => setRange(v === "all" ? null : win[v])} />;
  void full;
}

const LABELS: [RegExp, string][] = [
  [/semiconductor/i, "Chip shortage"], [/COVID/i, "COVID-19 lockdowns"], [/opens Middle East/i, "MEA region opens"], [/strike/i, "Nexon strike"],
  [/Red Sea/i, "Red Sea disruption"], [/second Indian assembly/i, "Helios second line"], [/retooling shutdown/i, "Orion retooling"],
];

/** Pins for the big timelines, derived from the events calendar: disruptions, structural events and the larger price changes. */
export function eventPins(D: Data): TPin[] {
  const groups = new Map<string, TPin>();
  for (const e of D.raw.events as any[]) {
    let label = "";
    for (const [rx, l] of LABELS) if (rx.test(e.desc)) { label = l; break; }
    if (!label && e.type === "Price Change") {
      const m = /([\d.]+)%/.exec(e.desc), pct = m ? parseFloat(m[1]) : 0;
      if (/surcharge/i.test(e.desc)) continue;
      if (pct >= 5 || e.inForecast) label = `+${pct}% list price`;
    }
    if (!label || e.start < 0) continue;
    const to = e.end >= 0 ? e.end : e.start;
    const g = groups.get(label);
    if (g) { g.from = Math.min(g.from, e.start); g.to = Math.max(g.to, to); }
    else groups.set(label, { id: label + e.id, from: e.start, to, label, detail: `${label}: ${e.desc}` });
  }
  return [...groups.values()];
}

export const monthRange = (D: Data, a: number, b: number) => `${fmtMonthShort(D.months[Math.round(a)])} to ${fmtMonthShort(D.months[Math.round(b)])}`;
