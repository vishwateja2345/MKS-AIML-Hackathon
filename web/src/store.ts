import { create } from "zustand";
import { Data, Filters, FilterKey, FILTER_KEYS, Pick, emptyFilters } from "./data";

export type ViewId = "overview" | "health" | "demand" | "anomalies" | "stockouts" | "macro" | "forecast" | "whatif" | "procurement" | "lifecycle" | "exceptions" | "download";
export interface ViewDef { id: ViewId; label: string; part: "overview" | "training" | "prediction"; blurb: string }
export const VIEWS: ViewDef[] = [
  { id: "overview", label: "Executive overview", part: "overview", blurb: "History and forecast on one timeline" },
  { id: "health", label: "Data health", part: "training", blurb: "What was wrong in the raw files and what was done" },
  { id: "demand", label: "Demand explorer", part: "training", blurb: "Family to SKU to region to customer" },
  { id: "anomalies", label: "Anomaly monitor", part: "training", blurb: "Errors fixed, real events kept" },
  { id: "stockouts", label: "Stockouts and lost sales", part: "training", blurb: "Demand customers asked for and did not get" },
  { id: "macro", label: "Macro drivers", part: "training", blurb: "Which indicator leads which family" },
  { id: "forecast", label: "Forecast and accuracy", part: "prediction", blurb: "Backtest WAPE and bias" },
  { id: "whatif", label: "What-if: macro shock", part: "prediction", blurb: "Shift an indicator, see the forecast move" },
  { id: "procurement", label: "Procurement plan (P90)", part: "prediction", blurb: "Cover nine months in ten" },
  { id: "lifecycle", label: "Lifecycle: launches and EOL", part: "prediction", blurb: "Successors and run-downs" },
  { id: "exceptions", label: "Planner exceptions", part: "prediction", blurb: "Series that need a decision" },
  { id: "download", label: "Data download", part: "prediction", blurb: "Export what is in scope" },
];

export type Theme = "dark" | "light";
interface UI {
  view: ViewId; filters: Filters; pick: Pick | null; theme: Theme;
  hoverM: number | null; range: [number, number] | null; hoverFam: number | null;
  palette: boolean; help: boolean;
  story: { on: boolean; i: number; playing: boolean };
  setHoverFam: (f: number | null) => void;
  setView: (v: ViewId) => void;
  setFilter: (k: FilterKey, v: number[]) => void;
  toggleFilter: (k: FilterKey, v: number) => void;
  setFilters: (f: Partial<Filters>) => void;
  clearFilters: () => void;
  setPick: (p: Pick | null) => void;
  setTheme: (t: Theme) => void;
  setHover: (m: number | null) => void;
  setRange: (r: [number, number] | null) => void;
  setPalette: (b: boolean) => void;
  setHelp: (b: boolean) => void;
  setStory: (s: Partial<UI["story"]>) => void;
}

let pickId = 1;
export const nextPickId = () => pickId++;

export const useUI = create<UI>((set, get) => ({
  view: "overview", filters: emptyFilters(), pick: null,
  theme: (document.documentElement.getAttribute("data-theme") as Theme) || "dark",
  hoverM: null, range: null, hoverFam: null, palette: false, help: false, story: { on: false, i: 0, playing: false },
  setHoverFam: (hoverFam) => { if (get().hoverFam !== hoverFam) set({ hoverFam }); },
  setView: (view) => set({ view, hoverM: null }),
  setFilter: (k, v) => set({ filters: { ...get().filters, [k]: v } }),
  toggleFilter: (k, v) => {
    const cur = get().filters[k];
    set({ filters: { ...get().filters, [k]: cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v] } });
  },
  setFilters: (f) => set({ filters: { ...get().filters, ...f } }),
  clearFilters: () => set({ filters: emptyFilters(), pick: null }),
  setPick: (pick) => set({ pick }),
  setTheme: (theme) => {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("celeris-theme", theme); } catch { /* private mode */ }
    set({ theme });
  },
  setHover: (hoverM) => { if (get().hoverM !== hoverM) set({ hoverM }); },
  setRange: (range) => set({ range }),
  setPalette: (palette) => set({ palette }),
  setHelp: (help) => set({ help }),
  setStory: (s) => set({ story: { ...get().story, ...s } }),
}));

// ---- URL hash: #/view?family=A~B&region=C&theme=light&from=2023-01&to=2027-06 --------------------------------------
export function readHash(D: Data): Partial<Pick2> {
  const h = window.location.hash.replace(/^#\/?/, "");
  if (!h) return {};
  const [path, qs = ""] = h.split("?");
  const out: Partial<Pick2> = {};
  if (VIEWS.some((v) => v.id === path)) out.view = path as ViewId;
  const q = new URLSearchParams(qs);
  const f = emptyFilters();
  for (const k of FILTER_KEYS) {
    const raw = q.get(k);
    if (!raw) continue;
    f[k] = raw.split("~").map((n) => D.dims[k].indexOf(n)).filter((i) => i >= 0);
  }
  out.filters = f;
  const t = q.get("theme");
  if (t === "dark" || t === "light") out.theme = t;
  const a = q.get("from"), b = q.get("to");
  if (a && b && D.months.includes(a) && D.months.includes(b)) out.range = [D.months.indexOf(a), D.months.indexOf(b)];
  return out;
}
type Pick2 = { view: ViewId; filters: Filters; theme: Theme; range: [number, number] };

export function writeHash(D: Data, s: { view: ViewId; filters: Filters; range: [number, number] | null }, push: boolean) {
  const q = new URLSearchParams();
  for (const k of FILTER_KEYS) if (s.filters[k].length) q.set(k, s.filters[k].map((i) => D.dims[k][i]).join("~"));
  if (s.range) { q.set("from", D.months[s.range[0]]); q.set("to", D.months[s.range[1]]); }
  const hash = `#/${s.view}${q.toString() ? "?" + q.toString() : ""}`;
  if (hash === window.location.hash) return;
  (push ? history.pushState : history.replaceState).call(history, null, "", hash);
}
