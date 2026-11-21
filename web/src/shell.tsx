import { BarChart3, Boxes, CalendarClock, Download, Gauge, GitBranch, LayoutDashboard, Link2, ListChecks, Moon, PackageX, Play, Radar, Search, ShieldCheck, SlidersHorizontal, Sun, TrendingUp, Users, X, MapPin, Layers, Factory } from "lucide-react";
import { ReactNode, useMemo } from "react";
import { Data, FILTER_KEYS, FilterKey, makeSel, optionCounts } from "./data";
import { fmtInt, fmtMonth, fmtMonthShort } from "./lib";
import { Kbd, MultiPop } from "./ui";
import { VIEWS, ViewId, useUI } from "./store";

const ICONS: Record<ViewId, ReactNode> = {
  overview: <LayoutDashboard />, health: <ShieldCheck />, demand: <BarChart3 />, anomalies: <Radar />, stockouts: <PackageX />, macro: <GitBranch />,
  forecast: <TrendingUp />, whatif: <SlidersHorizontal />, procurement: <Boxes />, lifecycle: <CalendarClock />, exceptions: <ListChecks />, download: <Download />,
};
export const viewIcon = (id: ViewId) => ICONS[id];

export function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" fill="none" aria-hidden="true">
      <path d="M2 16h18" stroke="var(--text)" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M12 3v13" stroke="var(--accent)" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M14.5 16l4-4M14.5 12.5l4-4" stroke="var(--accent)" strokeWidth="1.2" strokeLinecap="round" opacity="0.75" />
    </svg>
  );
}

export function Sidebar({ D }: { D: Data }) {
  const view = useUI((s) => s.view), setView = useUI((s) => s.setView), setPalette = useUI((s) => s.setPalette), setStory = useUI((s) => s.setStory);
  const hist = `${D.months[0]} to ${D.months[D.nH - 1]}`, fc = `${D.months[D.nH]} to ${D.months[D.M - 1]}`;
  const groups: { id: "overview" | "training" | "prediction"; label: string }[] = [
    { id: "overview", label: "Both parts" }, { id: "training", label: `Training data, ${hist}` }, { id: "prediction", label: `Prediction, ${fc}` },
  ];
  return (
    <aside className="side" aria-label="Views">
      <div className="brand"><Mark /><div><b>Celeris</b><small>Control Tower</small></div></div>
      {groups.map((g) => (
        <div key={g.id}>
          <div className="nav-label">{g.label}</div>
          <nav className="nav">
            {VIEWS.filter((v) => v.part === g.id).map((v) => (
              <button key={v.id} aria-current={view === v.id ? "page" : undefined} onClick={() => setView(v.id)} title={v.blurb}>
                {ICONS[v.id]}<span className="grow">{v.label}</span>
              </button>
            ))}
          </nav>
        </div>
      ))}
      <div className="side-foot">
        <button className="btn" onClick={() => setStory({ on: true, i: 0, playing: false })}><Play />Guided tour</button>
        <button className="btn" onClick={() => setPalette(true)}><Search />Search<span style={{ marginLeft: "auto", display: "flex", gap: 4 }}><Kbd>Ctrl</Kbd><Kbd>K</Kbd></span></button>
        <div className="meta">Actuals to {fmtMonth(D.months[D.nH - 1])}</div>
      </div>
    </aside>
  );
}

export function TopBar({ D }: { D: Data }) {
  const view = useUI((s) => s.view), theme = useUI((s) => s.theme), setTheme = useUI((s) => s.setTheme), setPalette = useUI((s) => s.setPalette), setHelp = useUI((s) => s.setHelp);
  const v = VIEWS.find((x) => x.id === view)!;
  const part = v.part === "overview" ? "Both parts" : v.part === "training" ? "Training data" : "Prediction";
  return (
    <header className="top">
      <div className="crumb"><span>{part} / </span>{v.label}</div>
      <div className="grow" />
      <button className="btn ghost" onClick={() => { navigator.clipboard?.writeText(window.location.href); }} title="Copy a link to this view and its filters"><Link2 />Copy link</button>
      <button className="btn ghost" onClick={() => setHelp(true)} aria-label="Keyboard shortcuts"><Kbd>?</Kbd></button>
      <button className="btn icon ghost" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>{theme === "dark" ? <Sun /> : <Moon />}</button>
      <button className="btn" onClick={() => setPalette(true)}><Search />Search or jump<Kbd>Ctrl K</Kbd></button>
    </header>
  );
}

const FILTER_META: { key: FilterKey; label: string; icon: ReactNode }[] = [
  { key: "family", label: "Product family", icon: <Layers /> }, { key: "region", label: "Region", icon: <MapPin /> },
  { key: "channel", label: "Sales channel", icon: <Factory /> }, { key: "customer", label: "Customer", icon: <Users /> }, { key: "sku", label: "SKU", icon: <Gauge /> },
];

export function FilterBar({ D }: { D: Data }) {
  const filters = useUI((s) => s.filters), pick = useUI((s) => s.pick), toggle = useUI((s) => s.toggleFilter), setFilter = useUI((s) => s.setFilter);
  const clear = useUI((s) => s.clearFilters), setPick = useUI((s) => s.setPick), range = useUI((s) => s.range), setRange = useUI((s) => s.setRange);
  const sel = useMemo(() => makeSel(D, filters, pick), [D, filters, pick]);
  const counts = useMemo(() => Object.fromEntries(FILTER_KEYS.map((k) => [k, optionCounts(D, filters, pick, k)])) as Record<FilterKey, Map<number, number>>, [D, filters, pick]);
  const any = FILTER_KEYS.some((k) => filters[k].length) || !!pick;
  return (
    <div className="filters" role="region" aria-label="Shared filters">
      {FILTER_META.map((f) => (
        <MultiPop key={f.key} label={f.label} icon={f.icon} counts={counts[f.key]} selected={filters[f.key]}
          options={D.dims[f.key].map((name, value) => ({ value, label: name, hint: f.key === "sku" ? D.raw.skus.desc[value] : undefined }))}
          onToggle={(v) => toggle(f.key, v)} onClear={() => setFilter(f.key, [])} />
      ))}
      {pick && <button className="chip" data-on="true" onClick={() => setPick(null)}><span className="dot" /><span>Map selection</span><span className="val">{fmtInt(pick.n)} series</span><X /></button>}
      {range && <button className="chip" data-on="true" onClick={() => setRange(null)}><span>Window</span><span className="val">{fmtMonthShort(D.months[Math.round(range[0])])} to {fmtMonthShort(D.months[Math.round(range[1])])}</span><X /></button>}
      <div className="count">
        <span>{fmtInt(sel.n)} of {fmtInt(D.S)} series in scope</span>
        {any && <button className="btn ghost" onClick={clear}><X />Reset filters</button>}
      </div>
    </div>
  );
}
