// Data pack loader and the selection engine. Everything here is derived from outputs/web (see celeris/webdata.py).
export const ARRAY_NAMES = [
  "h_ship", "h_dem", "h_lost", "h_revship", "h_revdem", "h_flag", "f_p10", "f_p50", "f_p90", "f_rev10", "f_rev50", "f_rev90",
  "b_act", "b_final", "b_naive", "b_ours", "b_fable", "b_dfm", "b_cad",
] as const;
export type ArrayName = (typeof ARRAY_NAMES)[number];

export interface Filters { family: number[]; region: number[]; channel: number[]; customer: number[]; sku: number[] }
export type FilterKey = keyof Filters;
export const FILTER_KEYS: FilterKey[] = ["family", "region", "channel", "customer", "sku"];
export const emptyFilters = (): Filters => ({ family: [], region: [], channel: [], customer: [], sku: [] });

export interface Pick { mask: Uint8Array; id: number; n: number }
export interface Sel { mask: Uint8Array; n: number; sig: string; f: Filters; pick: Pick | null }

export interface Data {
  raw: any;
  months: string[]; nH: number; nF: number; M: number; S: number;
  dims: { family: string[]; region: string[]; channel: string[]; customer: string[]; powertrain: string[]; cls: string[]; cycle: string[]; sku: string[] };
  fam: Uint8Array; reg: Uint8Array; chan: Uint8Array; cust: Uint8Array; pw: Uint8Array; cls: Uint8Array; skuOf: Uint16Array;
  A: Record<ArrayName, Float32Array>;
  last12: Float32Array; prev12: Float32Array; next12: Float32Array; chg: Float32Array;
  sIndex: Map<number, number>;
  cache: Map<string, unknown>;
}

const NO = -1;

async function bytesOf(b64: string, gz: boolean): Promise<ArrayBuffer> {
  const r = await fetch("data:application/octet-stream;base64," + b64);
  if (!gz) return r.arrayBuffer();
  return new Response((r.body as ReadableStream<Uint8Array>).pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

export async function loadData(): Promise<Data> {
  const inline = document.getElementById("celeris-pack");
  let json: any;
  let buf: ArrayBuffer;
  if (inline && inline.textContent) {
    const pack = JSON.parse(inline.textContent);
    const [j, b] = await Promise.all([bytesOf(pack.json, !!pack.gz), bytesOf(pack.bin, !!pack.gz)]);
    json = JSON.parse(new TextDecoder().decode(j));
    buf = b;
  } else {
    const [jr, br] = await Promise.all([fetch("./data/data.json"), fetch("./data/arrays.bin")]);
    if (!jr.ok || !br.ok) throw new Error("The data pack is missing. Run python -m celeris.webdata, then reload.");
    json = await jr.json();
    buf = await br.arrayBuffer();
  }
  const blob = new Float32Array(buf);
  const A = {} as Record<ArrayName, Float32Array>;
  for (const name of ARRAY_NAMES) {
    const d = json.arrays[name];
    const size = d.shape.reduce((a: number, b: number) => a * b, 1);
    A[name] = blob.subarray(d.off, d.off + size);
  }
  const s = json.series;
  const S: number = s.n;
  const nH: number = json.meta.nHist;
  const nF: number = json.meta.nFc;
  const last12 = new Float32Array(S), prev12 = new Float32Array(S), next12 = new Float32Array(S), chg = new Float32Array(S);
  for (let i = 0; i < S; i++) {
    let a = 0, b = 0, c = 0;
    for (let m = nH - 12; m < nH; m++) { const v = A.h_dem[i * nH + m]; if (v === v) a += v; }
    for (let m = nH - 24; m < nH - 12; m++) { const v = A.h_dem[i * nH + m]; if (v === v) b += v; }
    for (let m = 0; m < 12; m++) c += A.f_p50[i * nF + m];
    last12[i] = a; prev12[i] = b; next12[i] = c;
    chg[i] = a > 0 ? c / a - 1 : NaN;
  }
  const sIndex = new Map<number, number>();
  for (let i = 0; i < S; i++) sIndex.set(s.sku[i] * 8 + s.region[i], i);
  return {
    raw: json, months: json.meta.months, nH, nF, M: nH + nF, S, dims: json.dims,
    fam: Uint8Array.from(s.family), reg: Uint8Array.from(s.region), chan: Uint8Array.from(s.channel, (v: number) => (v < 0 ? 255 : v)),
    cust: Uint8Array.from(s.customer, (v: number) => (v < 0 ? 255 : v)), pw: Uint8Array.from(s.powertrain, (v: number) => (v < 0 ? 255 : v)),
    cls: Uint8Array.from(s.cls, (v: number) => (v < 0 ? 255 : v)), skuOf: Uint16Array.from(s.sku),
    A, last12, prev12, next12, chg, sIndex, cache: new Map(),
  };
}

// ---- selection -----------------------------------------------------------------------------------------------
export function makeSel(D: Data, f: Filters, pick: Pick | null): Sel {
  const sig = FILTER_KEYS.map((k) => f[k].join(",")).join("|") + (pick ? `|p${pick.id}` : "");
  const hit = D.cache.get("sel:" + sig) as Sel | undefined;
  if (hit) return hit;
  const look = (arr: number[], size: number) => { if (!arr.length) return null; const t = new Uint8Array(size + 1); arr.forEach((v) => (t[v] = 1)); return t; };
  const fa = look(f.family, D.dims.family.length), re = look(f.region, D.dims.region.length), ch = look(f.channel, D.dims.channel.length),
    cu = look(f.customer, D.dims.customer.length), sk = look(f.sku, D.dims.sku.length);
  const mask = new Uint8Array(D.S);
  let n = 0;
  for (let i = 0; i < D.S; i++) {
    if (fa && !fa[D.fam[i]]) continue;
    if (re && !re[D.reg[i]]) continue;
    if (ch && !ch[D.chan[i]]) continue;
    if (cu && !cu[D.cust[i]]) continue;
    if (sk && !sk[D.skuOf[i]]) continue;
    if (pick && !pick.mask[i]) continue;
    mask[i] = 1; n++;
  }
  const sel = { mask, n, sig, f, pick };
  D.cache.set("sel:" + sig, sel);
  return sel;
}

/** Series counts per option of one filter, given every other filter (the cascade). */
export function optionCounts(D: Data, f: Filters, pick: Pick | null, key: FilterKey): Map<number, number> {
  const g = { ...f, [key]: [] } as Filters;
  const sel = makeSel(D, g, pick);
  const out = new Map<number, number>();
  const col = key === "family" ? D.fam : key === "region" ? D.reg : key === "channel" ? D.chan : key === "customer" ? D.cust : D.skuOf;
  for (let i = 0; i < D.S; i++) if (sel.mask[i]) out.set(col[i], (out.get(col[i]) ?? 0) + 1);
  return out;
}

function memo<T>(D: Data, key: string, make: () => T): T {
  const hit = D.cache.get(key) as T | undefined;
  if (hit !== undefined) return hit;
  const v = make();
  if (D.cache.size > 400) D.cache.clear();
  D.cache.set(key, v);
  return v;
}

export function colSums(D: Data, sel: Sel, name: ArrayName, cols: number): Float64Array {
  return memo(D, `${sel.sig}|${name}`, () => {
    const A = D.A[name], out = new Float64Array(cols);
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      const o = s * cols;
      for (let c = 0; c < cols; c++) { const v = A[o + c]; if (v === v) out[c] += v; }
    }
    return out;
  });
}

export interface Hist { ship: Float64Array; dem: Float64Array; lost: Float64Array; revShip: Float64Array; revDem: Float64Array }
export function histTotals(D: Data, sel: Sel): Hist {
  return { ship: colSums(D, sel, "h_ship", D.nH), dem: colSums(D, sel, "h_dem", D.nH), lost: colSums(D, sel, "h_lost", D.nH),
    revShip: colSums(D, sel, "h_revship", D.nH), revDem: colSums(D, sel, "h_revdem", D.nH) };
}

export interface Fc { p10: Float64Array; p50: Float64Array; p90: Float64Array; r10: Float64Array; r50: Float64Array; r90: Float64Array; calibrated: boolean; band: string }
export function fcTotals(D: Data, sel: Sel): Fc {
  return memo(D, `${sel.sig}|fc`, () => {
    const p50 = colSums(D, sel, "f_p50", D.nF), r50 = colSums(D, sel, "f_rev50", D.nF);
    let p10: Float64Array = colSums(D, sel, "f_p10", D.nF), p90: Float64Array = colSums(D, sel, "f_p90", D.nF);
    let r10: Float64Array = colSums(D, sel, "f_rev10", D.nF), r90: Float64Array = colSums(D, sel, "f_rev90", D.nF);
    let calibrated = false, band = "sum of SKU-region ranges, wider than a calibrated band";
    const f = sel.f, chosen = FILTER_KEYS.filter((k) => f[k].length);
    let level = "", key = "";
    if (!chosen.length && !sel.pick) { level = "Total"; key = "Total"; }
    else if (!sel.pick && chosen.length === 1 && f[chosen[0]].length === 1 && chosen[0] !== "sku") {
      const k = chosen[0];
      level = { family: "Product_Family", region: "Region", channel: "Sales_Channel", customer: "Customer_Name" }[k as "family"];
      key = D.dims[k][f[k][0]];
    } else if (!sel.pick && chosen.length === 2 && f.family.length === 1 && f.region.length === 1) {
      level = "Family_Region"; key = `${D.dims.family[f.family[0]]} | ${D.dims.region[f.region[0]]}`;
    }
    const b = level ? D.raw.bands[level]?.[key] : null;
    if (b) {
      const lo = new Float64Array(D.nF), hi = new Float64Array(D.nF), l2 = new Float64Array(D.nF), h2 = new Float64Array(D.nF);
      for (let i = 0; i < D.nF; i++) {
        lo[i] = Math.round(p50[i] * (b[0][i] ?? 1)); hi[i] = Math.round(p50[i] * (b[1][i] ?? 1));
        l2[i] = r50[i] * (b[0][i] ?? 1); h2[i] = r50[i] * (b[1][i] ?? 1);
      }
      p10 = lo; p90 = hi; r10 = l2; r90 = h2; calibrated = true;
      band = `calibrated on the backtest at ${level.replace("_", " ").toLowerCase()} level`;
    }
    return { p10, p50, p90, r10, r50, r90, calibrated, band };
  });
}

// ---- backtest accuracy -----------------------------------------------------------------------------------------
export type AccDim = "family" | "region" | "channel" | "horizon" | "origin" | "cls";
export interface AccRow { key: number; label: string; wape: number; naive: number; bias: number; actual: number; n: number }
export function accuracyBy(D: Data, sel: Sel, by: AccDim): AccRow[] {
  return memo(D, `${sel.sig}|acc|${by}`, () => {
    const nO = D.raw.meta.origins.length, nHz = D.raw.meta.horizon;
    const size = by === "family" ? D.dims.family.length : by === "region" ? D.dims.region.length : by === "channel" ? D.dims.channel.length
      : by === "horizon" ? nHz : by === "origin" ? nO : D.dims.cls.length;
    const err = new Float64Array(size), nv = new Float64Array(size), act = new Float64Array(size), fc = new Float64Array(size), cnt = new Float64Array(size);
    const { b_act: a, b_final: f, b_naive: n } = D.A;
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      const sk = by === "family" ? D.fam[s] : by === "region" ? D.reg[s] : by === "channel" ? D.chan[s] : by === "cls" ? D.cls[s] : 0;
      if (sk >= size) continue;
      for (let o = 0; o < nO; o++) for (let h = 0; h < nHz; h++) {
        const i = (s * nO + o) * nHz + h, av = a[i], fv = f[i];
        if (av !== av || fv !== fv) continue;
        const k = by === "horizon" ? h : by === "origin" ? o : sk;
        err[k] += Math.abs(av - fv); nv[k] += Math.abs(av - n[i]); act[k] += av; fc[k] += fv; cnt[k]++;
      }
    }
    const labels = by === "family" ? D.dims.family : by === "region" ? D.dims.region : by === "channel" ? D.dims.channel : by === "cls" ? D.dims.cls
      : by === "origin" ? D.raw.meta.origins : Array.from({ length: nHz }, (_, i) => `${i + 1}`);
    const rows: AccRow[] = [];
    for (let k = 0; k < size; k++) if (cnt[k]) rows.push({ key: k, label: labels[k], wape: err[k] / act[k], naive: nv[k] / act[k], bias: (fc[k] - act[k]) / act[k], actual: act[k], n: cnt[k] });
    return rows;
  });
}

export interface MethodScore { id: string; arr: ArrayName; wape: number; bias: number }
export function methodScores(D: Data, sel: Sel): MethodScore[] {
  return memo(D, `${sel.sig}|methods`, () => {
    const ids: [string, ArrayName][] = [["final", "b_final"], ["ours", "b_ours"], ["fable_structural", "b_fable"], ["astra_dynamic_factors", "b_dfm"],
      ["astra_cadence", "b_cad"], ["naive_seasonal", "b_naive"]];
    const per = D.raw.meta.origins.length * D.raw.meta.horizon, a = D.A.b_act;
    return ids.map(([id, arr]) => {
      const f = D.A[arr];
      let e = 0, t = 0, fs = 0;
      for (let s = 0; s < D.S; s++) {
        if (!sel.mask[s]) continue;
        for (let j = s * per; j < (s + 1) * per; j++) { const av = a[j], fv = f[j]; if (av !== av || fv !== fv) continue; e += Math.abs(av - fv); t += av; fs += fv; }
      }
      return { id, arr, wape: e / t, bias: (fs - t) / t };
    });
  });
}

/** Backtest forecast vs actual per origin and calendar month, summed over the selection. */
export function backtestLines(D: Data, sel: Sel): { actual: Float64Array; final: Float64Array[] } {
  return memo(D, `${sel.sig}|btl`, () => {
    const nO = D.raw.meta.origins.length, nHz = D.raw.meta.horizon, bm: number[][] = D.raw.meta.btMonth;
    const final = Array.from({ length: nO }, () => new Float64Array(D.M).fill(NaN));
    const actual = new Float64Array(D.M).fill(NaN);
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      for (let o = 0; o < nO; o++) for (let h = 0; h < nHz; h++) {
        const i = (s * nO + o) * nHz + h, av = D.A.b_act[i], fv = D.A.b_final[i];
        if (av !== av || fv !== fv) continue;
        const m = bm[o][h];
        final[o][m] = (final[o][m] === final[o][m] ? final[o][m] : 0) + fv;
      }
    }
    const h = histTotals(D, sel);
    for (let m = 0; m < D.nH; m++) actual[m] = h.dem[m];
    return { actual, final };
  });
}

// ---- breakdowns -------------------------------------------------------------------------------------------------
export interface MixRow { key: number; label: string; hist: number; fc: number }
export function mixBy(D: Data, sel: Sel, by: "family" | "region" | "channel" | "customer" | "powertrain"): MixRow[] {
  return memo(D, `${sel.sig}|mix|${by}`, () => {
    const col = by === "family" ? D.fam : by === "region" ? D.reg : by === "channel" ? D.chan : by === "customer" ? D.cust : D.pw;
    const labels = D.dims[by], hist = new Float64Array(labels.length), fc = new Float64Array(labels.length);
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      const k = col[s];
      if (k >= labels.length) continue;
      let h = 0, f = 0;
      for (let m = D.nH - D.nF; m < D.nH; m++) { const v = D.A.h_dem[s * D.nH + m]; if (v === v) h += v; }
      for (let m = 0; m < D.nF; m++) f += D.A.f_p50[s * D.nF + m];
      hist[k] += h; fc[k] += f;
    }
    return labels.map((label, key) => ({ key, label, hist: hist[key], fc: fc[key] }));
  });
}

export interface DrillRow { key: number; label: string; last12: number; prev12: number; zero12: number; series: number }
export function drillBy(D: Data, sel: Sel, level: "family" | "sku" | "region" | "customer"): DrillRow[] {
  return memo(D, `${sel.sig}|drill|${level}`, () => {
    const col = level === "family" ? D.fam : level === "sku" ? D.skuOf : level === "region" ? D.reg : D.cust;
    const labels = D.dims[level], last = new Float64Array(labels.length), prev = new Float64Array(labels.length),
      zero = new Float64Array(labels.length), obs = new Float64Array(labels.length), cnt = new Float64Array(labels.length);
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      const k = col[s];
      if (k >= labels.length) continue;
      last[k] += D.last12[s]; prev[k] += D.prev12[s]; cnt[k]++;
      for (let m = D.nH - 12; m < D.nH; m++) { const v = D.A.h_dem[s * D.nH + m]; if (v === v) { obs[k]++; if (v === 0) zero[k]++; } }
    }
    const rows: DrillRow[] = [];
    labels.forEach((label, key) => { if (cnt[key]) rows.push({ key, label, last12: last[key], prev12: prev[key], zero12: obs[key] ? zero[key] / obs[key] : 0, series: cnt[key] }); });
    return rows.sort((a, b) => b.last12 - a.last12);
  });
}

/** Month-of-year by year matrix of unconstrained demand, each year divided by its own monthly mean. */
export function seasonality(D: Data, sel: Sel): { years: string[]; grid: (number | null)[][] } {
  return memo(D, `${sel.sig}|season`, () => {
    const h = colSums(D, sel, "h_dem", D.nH), years: string[] = [], grid: (number | null)[][] = [];
    for (let m = 0; m < D.nH; m += 12) {
      const y = D.months[m].slice(0, 4), row: number[] = [];
      for (let k = 0; k < 12 && m + k < D.nH; k++) row.push(h[m + k]);
      const mean = row.reduce((a, b) => a + b, 0) / row.length;
      years.push(y); grid.push(Array.from({ length: 12 }, (_, k) => (k < row.length && mean > 0 ? row[k] / mean : null)));
    }
    return { years, grid };
  });
}

export function zeroShareByMonth(D: Data, sel: Sel): number[] {
  return memo(D, `${sel.sig}|zeros`, () => {
    const z = new Float64Array(12), o = new Float64Array(12);
    for (let s = 0; s < D.S; s++) {
      if (!sel.mask[s]) continue;
      for (let m = 0; m < D.nH; m++) { const v = D.A.h_dem[s * D.nH + m]; if (v !== v) continue; const k = m % 12; o[k]++; if (v === 0) z[k]++; }
    }
    return Array.from(z, (v, k) => (o[k] ? v / o[k] : 0));
  });
}

export function quarterOf(label: string): string { const [y, m] = label.split("-"); return `${y}Q${Math.floor((+m - 1) / 3) + 1}`; }

// ---- table helpers ---------------------------------------------------------------------------------------------
export function seriesLabel(D: Data, s: number): string { return `${D.dims.sku[D.skuOf[s]]} · ${D.dims.region[D.reg[s]]}`; }
export function skuDesc(D: Data, sku: number): string { return D.raw.skus.desc[sku] ?? ""; }
export function maskOfAnomalies(D: Data, sel: Sel, t: any): Uint8Array {
  const keep = new Uint8Array(t.n);
  for (let i = 0; i < t.n; i++) {
    const sk = t.sku[i], rg = t.region[i];
    if (sk < 0 || rg < 0) { keep[i] = 2; continue; }          // series-wide entry
    const s = D.sIndex.get(sk * 8 + rg);
    if (s !== undefined && sel.mask[s]) keep[i] = 1;
  }
  return keep;
}
