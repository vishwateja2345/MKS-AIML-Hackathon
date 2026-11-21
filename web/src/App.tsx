import { ComponentType, useEffect, useState } from "react";
import { Data, loadData } from "./data";
import { VP, useSel } from "./common";
import { Help, Palette } from "./overlays";
import { FilterBar, Sidebar, TopBar } from "./shell";
import { VIEWS, ViewId, readHash, useUI, writeHash } from "./store";
import { useKey } from "./lib";
import { Overview } from "./v_overview";
import { Story } from "./story";
import { Anomalies, DataHealth, Demand } from "./v_training";
import { Forecast, Macro, Stockouts } from "./v_forecast";
import { Download, Exceptions, Lifecycle, Procurement, WhatIf } from "./v_plan";

const REG: Record<ViewId, ComponentType<VP>> = {
  overview: Overview, health: DataHealth, demand: Demand, anomalies: Anomalies, stockouts: Stockouts, macro: Macro,
  forecast: Forecast, whatif: WhatIf, procurement: Procurement, lifecycle: Lifecycle, exceptions: Exceptions, download: Download,
};

function Page({ D }: { D: Data }) {
  const view = useUI((s) => s.view);
  const sel = useSel(D);
  const V = REG[view];
  return <main className="page" key={view} id="main"><V D={D} sel={sel} /></main>;
}

export default function App() {
  const [D, setD] = useState<Data | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { loadData().then(setD).catch((e) => setErr(String(e?.message ?? e))); }, []);
  useEffect(() => {
    if (!D) return;
    const apply = () => {
      const h = readHash(D), u = useUI.getState();
      if (h.view) u.setView(h.view);
      if (h.filters) useUI.setState({ filters: h.filters });
      if (h.theme) u.setTheme(h.theme);
      u.setRange(h.range ?? null);
    };
    apply();
    (window as any).celeris = { ...((window as any).celeris ?? {}), ui: useUI, D };
    const unsub = useUI.subscribe((s, prev) => writeHash(D, s, s.view !== prev.view));
    window.addEventListener("popstate", apply);
    return () => { unsub(); window.removeEventListener("popstate", apply); };
  }, [D]);
  useKey((e) => {
    const u = useUI.getState(), t = e.target as HTMLElement, typing = /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); u.setPalette(!u.palette); return; }
    if (e.key === "Escape") { if (u.palette) u.setPalette(false); else if (u.help) u.setHelp(false); else if (u.story.on) u.setStory({ on: false, playing: false }); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "/") { e.preventDefault(); u.setPalette(true); }
    else if (e.key === "?") u.setHelp(true);
    else if (e.key === "t") u.setTheme(u.theme === "dark" ? "light" : "dark");
    else if (e.key === "g") u.setStory({ on: true, i: 0, playing: false });
    else if (/^[1-9]$/.test(e.key)) u.setView(VIEWS[+e.key - 1].id);
    else if (e.key === "[" || e.key === "]") { const i = VIEWS.findIndex((v) => v.id === u.view); u.setView(VIEWS[(i + (e.key === "]" ? 1 : VIEWS.length - 1)) % VIEWS.length].id); }
  });
  if (err) return <div className="err"><h2>The data pack could not be loaded</h2><p className="sub" style={{ marginTop: 8 }}>{err}</p><p className="note">Run <code>python -m celeris.web</code> from the project folder; it builds the pack from outputs/ and serves this page.</p></div>;
  if (!D) return <div className="boot"><div>Loading the data pack<div className="bar"><i /></div></div></div>;
  return (
    <div className="app">
      <a className="sr" href="#main">Skip to content</a>
      <Sidebar D={D} />
      <div className="main">
        <TopBar D={D} />
        <FilterBar D={D} />
        <Page D={D} />
      </div>
      <Palette D={D} />
      <Help />
      <Story D={D} />
    </div>
  );
}
