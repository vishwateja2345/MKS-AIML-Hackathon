import { Gauge, LayoutDashboard, Moon, Play, RotateCcw, Search, Sun } from "lucide-react";
import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Data, FILTER_KEYS } from "./data";
import { Kbd } from "./ui";
import { VIEWS, useUI } from "./store";
import { viewIcon } from "./shell";

interface Item { id: string; group: string; label: string; hint?: string; icon?: ReactNode; run: () => void }
const FILTER_NAMES: Record<string, string> = { family: "Family", region: "Region", channel: "Channel", customer: "Customer", sku: "SKU" };

export function Palette({ D }: { D: Data }) {
  const open = useUI((s) => s.palette), setOpen = useUI((s) => s.setPalette);
  const [q, setQ] = useState("");
  const [hl, setHl] = useState(0);
  const list = useRef<HTMLDivElement>(null);
  const items = useMemo<Item[]>(() => {
    const u = () => useUI.getState();
    const out: Item[] = VIEWS.map((v) => ({ id: "v" + v.id, group: "Views", label: v.label, hint: v.blurb, icon: viewIcon(v.id), run: () => u().setView(v.id) }));
    out.push(
      { id: "a-reset", group: "Actions", label: "Reset all filters", icon: <RotateCcw />, run: () => u().clearFilters() },
      { id: "a-theme", group: "Actions", label: "Switch theme", hint: "Light or dark", icon: <Sun />, run: () => u().setTheme(u().theme === "dark" ? "light" : "dark") },
      { id: "a-tour", group: "Actions", label: "Start the guided tour", hint: "Twelve steps through the data and the forecast", icon: <Play />, run: () => u().setStory({ on: true, i: 0, playing: false }) },
      { id: "a-help", group: "Actions", label: "Keyboard shortcuts", icon: <Gauge />, run: () => u().setHelp(true) },
    );
    for (const k of FILTER_KEYS) {
      if (k === "sku") continue;
      D.dims[k].forEach((name, i) => out.push({ id: `f-${k}-${i}`, group: "Filters", label: `${FILTER_NAMES[k]}: ${name}`, icon: <LayoutDashboard />, run: () => u().setFilter(k, [i]) }));
    }
    D.dims.sku.forEach((id, i) => out.push({ id: "s" + id, group: "SKUs", label: id, hint: D.raw.skus.desc[i], icon: <Search />, run: () => u().setFilter("sku", [i]) }));
    return out;
  }, [D]);
  const res = useMemo(() => {
    const t = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (!t.length) return items.filter((i) => i.group === "Views" || i.group === "Actions");
    const scored: [number, Item][] = [];
    for (const it of items) {
      const hay = (it.label + " " + (it.hint ?? "")).toLowerCase();
      let s = 0, ok = true;
      for (const w of t) { const p = hay.indexOf(w); if (p < 0) { ok = false; break; } s += p + (p === 0 || hay[p - 1] === " " ? 0 : 20); }
      if (ok) scored.push([s + (it.group === "Views" ? -10 : 0), it]);
    }
    return scored.sort((a, b) => a[0] - b[0]).slice(0, 40).map((x) => x[1]);
  }, [q, items]);
  useEffect(() => { setHl(0); }, [q, open]);
  useEffect(() => { if (!open) setQ(""); }, [open]);
  useEffect(() => { (list.current?.querySelector('[data-hl="true"]') as HTMLElement | null)?.scrollIntoView({ block: "nearest" }); }, [hl]);
  if (!open) return null;
  const run = (it?: Item) => { if (!it) return; it.run(); setOpen(false); };
  let last = "";
  return (
    <>
      <div className="scrim" onClick={() => setOpen(false)} />
      <div className="palette" role="dialog" aria-label="Search and jump">
        <input autoFocus placeholder="Search views, filters and SKUs" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search"
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") { e.preventDefault(); setHl((h) => Math.min(res.length - 1, h + 1)); }
            else if (e.key === "ArrowUp") { e.preventDefault(); setHl((h) => Math.max(0, h - 1)); }
            else if (e.key === "Enter") run(res[hl]);
            else if (e.key === "Escape") setOpen(false);
          }} />
        <div className="res" ref={list}>
          {res.map((it, i) => {
            const head = it.group !== last ? <div className="grp" key={"g" + it.group}>{it.group}</div> : null;
            last = it.group;
            return (
              <div key={it.id} style={{ display: "contents" }}>
                {head}
                <button className="it" data-hl={i === hl} onMouseEnter={() => setHl(i)} onClick={() => run(it)}>{it.icon}<span>{it.label}</span>{it.hint && <span className="hint">{it.hint.slice(0, 48)}</span>}</button>
              </div>
            );
          })}
          {!res.length && <div className="empty">Nothing matches</div>}
        </div>
        <div className="foot"><span><Kbd>↑</Kbd> <Kbd>↓</Kbd> move</span><span><Kbd>Enter</Kbd> open</span><span><Kbd>Esc</Kbd> close</span></div>
      </div>
    </>
  );
}

export function Help() {
  const open = useUI((s) => s.help), set = useUI((s) => s.setHelp);
  if (!open) return null;
  const rows: [ReactNode, string][] = [
    [<><Kbd>Ctrl</Kbd><Kbd>K</Kbd></>, "Search views, filters and SKUs"], [<Kbd>1</Kbd>, "Jump to a view (1 to 9)"], [<><Kbd>[</Kbd><Kbd>]</Kbd></>, "Previous and next view"],
    [<Kbd>T</Kbd>, "Switch theme"], [<Kbd>G</Kbd>, "Start the guided tour"], [<><Kbd>←</Kbd><Kbd>→</Kbd></>, "Move the crosshair on a focused chart"],
    [<Kbd>Esc</Kbd>, "Close this panel, the search or the tour"],
  ];
  return (
    <>
      <div className="scrim" onClick={() => set(false)} />
      <div className="help" role="dialog" aria-label="Keyboard shortcuts">
        <h2 style={{ fontSize: 16, lineHeight: "24px" }}>Keyboard shortcuts</h2>
        <p className="sub">Charts take drag to zoom, double-click to reset and Ctrl with the wheel on the series map.</p>
        <dl>{rows.map(([k, t], i) => <div key={i} style={{ display: "contents" }}><dt>{k}</dt><dd>{t}</dd></div>)}</dl>
      </div>
    </>
  );
  void Moon;
}
