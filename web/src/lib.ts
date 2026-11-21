import { useEffect, useLayoutEffect, useRef, useState } from "react";

// ---- number formats: one format per kind, tabular figures in CSS ---------------------------------------------------
export const fmtInt = (v: number) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "n/a");
export function fmtCompact(v: number, d = 2): string {
  if (!Number.isFinite(v)) return "n/a";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(d) + "bn";
  if (a >= 1e6) return (v / 1e6).toFixed(d) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(0) + "k";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return fmtInt(v);
}
export const fmtUsd = (v: number, d = 2) => (Number.isFinite(v) ? (v < 0 ? "-$" : "$") + fmtCompact(Math.abs(v), d) : "n/a");
export const fmtPct = (v: number, d = 1, sign = false) =>
  Number.isFinite(v) ? (sign && v > 0 ? "+" : v < 0 ? "-" : "") + Math.abs(v * 100).toFixed(d) + "%" : "n/a";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const fmtMonth = (m: string) => (m ? `${MONTHS[+m.slice(5, 7) - 1]} ${m.slice(0, 4)}` : "");
export const fmtMonthShort = (m: string) => (m ? `${MONTHS[+m.slice(5, 7) - 1]} ${m.slice(2, 4)}` : "");
export const monthName = (k: number) => MONTHS[k];
export const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

// ---- colours: CSS variables, so both themes share the chart code ---------------------------------------------------
export const famColor = (i: number) => `var(--fam-${i % 7})`;
export const CAT_COLOR: Record<string, string> = {
  "Data error": "var(--neg)", "Data gap": "var(--text-3)", "Supply constraint": "var(--accent)", "Real demand": "var(--fam-0)",
  "Structural change": "var(--fam-6)", Unexplained: "var(--fam-3)", Lifecycle: "var(--fam-1)", "Master data": "var(--fam-2)",
};
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// Heat-cell colours: mix a theme colour into the card surface in sRGB and pick the ink with the better contrast.
const swatch = document.createElement("canvas");
swatch.width = swatch.height = 1;
const sg = swatch.getContext("2d", { willReadFrequently: true }) as CanvasRenderingContext2D;
export function rgbOf(css: string): [number, number, number] {
  sg.clearRect(0, 0, 1, 1); sg.fillStyle = "#000"; sg.fillStyle = css; sg.fillRect(0, 0, 1, 1);
  const d = sg.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}
const lum = (c: number[]) => { const f = (v: number) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
export function tintTone(varName: string, amount: number): { bg: string; ink: string } {
  const c = rgbOf(cssVar(varName)), b = rgbOf(cssVar("--card")), a = Math.min(1, Math.max(0, amount));
  const m = [0, 1, 2].map((i) => Math.round(b[i] + (c[i] - b[i]) * a)), L = lum(m);
  const white = 1.05 / (L + 0.05), black = (L + 0.05) / (lum([10, 10, 10]) + 0.05);
  return { bg: `rgb(${m[0]},${m[1]},${m[2]})`, ink: white >= black ? "#ffffff" : "#0a0a0a" };
}

// ---- hooks ----------------------------------------------------------------------------------------------------------
export function useSize<T extends HTMLElement>(): [React.RefObject<T>, { w: number; h: number }] {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);
  return [ref, size];
}

export const reducedMotion = () => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const ease = (t: number) => 1 - Math.pow(1 - t, 3);

/** Tweens a number toward its target; used for stat figures. */
export function useTween(target: number, ms = 420): number {
  const [v, setV] = useState(target);
  const cur = useRef(target);
  useEffect(() => {
    if (!Number.isFinite(target) || reducedMotion()) { cur.current = target; setV(target); return; }
    const from = Number.isFinite(cur.current) ? cur.current : target, t0 = performance.now();
    let raf = 0;
    const tick = (t: number) => {
      const k = Math.min(1, (t - t0) / ms), x = from + (target - from) * ease(k);
      cur.current = x; setV(x);
      if (k < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return v;
}

/** Tweens a list of arrays to new targets (chart lines morph when the selection changes). */
export function useTweenArrays(targets: ArrayLike<number>[], ms = 380): Float64Array[] {
  const [out, setOut] = useState<Float64Array[]>(() => targets.map((t) => Float64Array.from(t as ArrayLike<number>)));
  const cur = useRef<Float64Array[]>(out);
  useEffect(() => {
    const fresh = targets.map((t, i) => (cur.current[i] && cur.current[i].length === t.length ? cur.current[i] : Float64Array.from(t as ArrayLike<number>)));
    if (reducedMotion()) { cur.current = targets.map((t) => Float64Array.from(t as ArrayLike<number>)); setOut(cur.current); return; }
    const from = fresh.map((a) => Float64Array.from(a)), t0 = performance.now();
    let raf = 0;
    const tick = (t: number) => {
      const k = ease(Math.min(1, (t - t0) / ms));
      const next = targets.map((tg, i) => {
        const a = new Float64Array(tg.length);
        for (let j = 0; j < tg.length; j++) { const x = tg[j], y = from[i][j]; a[j] = Number.isFinite(x) && Number.isFinite(y) ? y + (x - y) * k : x; }
        return a;
      });
      cur.current = next; setOut(next);
      if (k < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, targets);
  return out;
}

export function useKey(handler: (e: KeyboardEvent) => void) {
  const h = useRef(handler);
  h.current = handler;
  useEffect(() => {
    const f = (e: KeyboardEvent) => h.current(e);
    window.addEventListener("keydown", f);
    return () => window.removeEventListener("keydown", f);
  }, []);
}

export function useOutside(ref: React.RefObject<HTMLElement>, onOut: () => void, on = true) {
  useEffect(() => {
    if (!on) return;
    const f = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) onOut(); };
    document.addEventListener("mousedown", f);
    return () => document.removeEventListener("mousedown", f);
  }, [ref, onOut, on]);
}

export function download(name: string, text: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
export const csvCell = (v: unknown) => { const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
export const toCsv = (head: string[], rows: unknown[][]) => [head.map(csvCell).join(","), ...rows.map((r) => r.map(csvCell).join(","))].join("\n");
