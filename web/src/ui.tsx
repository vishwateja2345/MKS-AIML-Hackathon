import { Check, ChevronDown, X } from "lucide-react";
import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { useOutside, useTween } from "./lib";

export const Kbd = ({ children }: { children: ReactNode }) => <span className="kbd">{children}</span>;

export function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Card({ title, sub, tools, children, className = "", pad = true }: { title?: ReactNode; sub?: ReactNode; tools?: ReactNode; children?: ReactNode; className?: string; pad?: boolean }) {
  return (
    <section className={`card ${className}`}>
      {(title || tools) && (
        <header className="card-h">
          <div>{title && <h2>{title}</h2>}{sub && <p className="sub">{sub}</p>}</div>
          {tools && <div className="tools">{tools}</div>}
        </header>
      )}
      <div className={pad ? "card-c" : ""} style={!title && !tools && pad ? { paddingTop: 20 } : undefined}>{children}</div>
    </section>
  );
}

export function PageHead({ tag, title, sub, children }: { tag?: string; title: string; sub?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        {tag && <div className="tag">{tag}</div>}
        <h1>{title}</h1>
        {sub && <p className="sub">{sub}</p>}
      </div>
      {children}
    </header>
  );
}

export function AnimNum({ value, fmt }: { value: number; fmt: (v: number) => string }) {
  return <>{fmt(useTween(value))}</>;
}

export function Stat({ label, value, fmt, delta, deltaFmt, vs, sub }: { label: string; value: number; fmt: (v: number) => string; delta?: number; deltaFmt?: (v: number) => string; vs?: string; sub?: ReactNode }) {
  return (
    <div className="card stat">
      <div className="l">{label}</div>
      <div className="v"><AnimNum value={value} fmt={fmt} /></div>
      {delta !== undefined && Number.isFinite(delta) && (
        <div className="d"><b className={delta >= 0 ? "pos" : "neg"}>{deltaFmt ? deltaFmt(delta) : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}%`}</b> {vs}</div>
      )}
      {sub && <div className="d">{sub}</div>}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color?: string; kind?: "line" | "sq" | "hatch" | "dash" }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label}>
          <i className={it.kind === "sq" ? "sq" : it.kind === "hatch" ? "hatch" : ""} style={it.kind === "hatch" ? undefined : { background: it.kind === "dash" ? "transparent" : it.color,
            borderTop: it.kind === "dash" ? `2px dashed ${it.color}` : undefined, height: it.kind === "dash" ? 0 : undefined }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}

export const Empty = ({ children }: { children: ReactNode }) => <div className="empty">{children}</div>;

/** Multi-select popover used by the shared filter bar. */
export function MultiPop({ label, icon, options, selected, onToggle, onClear, counts }: {
  label: string; icon: ReactNode; options: { value: number; label: string; hint?: string }[]; selected: number[]; onToggle: (v: number) => void; onClear: () => void; counts: Map<number, number>;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [hl, setHl] = useState(0);
  const ref = useRef<HTMLDivElement>(null);
  useOutside(ref, () => setOpen(false), open);
  const shown = useMemo(() => {
    const t = q.trim().toLowerCase();
    return options.filter((o) => (counts.get(o.value) ?? 0) > 0 || selected.includes(o.value))
      .filter((o) => !t || o.label.toLowerCase().includes(t) || (o.hint ?? "").toLowerCase().includes(t)).slice(0, 200);
  }, [options, q, counts, selected]);
  useEffect(() => setHl(0), [q, open]);
  const names = selected.map((v) => options.find((o) => o.value === v)?.label ?? "");
  return (
    <div ref={ref} style={{ position: "relative" }}>
      <button className="chip" data-on={selected.length > 0} aria-haspopup="listbox" aria-expanded={open} onClick={() => setOpen(!open)}>
        {icon}
        <span>{label}</span>
        {selected.length > 0 && <span className="val">{names.length > 1 ? `${names[0]} +${names.length - 1}` : names[0]}</span>}
        <ChevronDown />
      </button>
      {open && (
        <div className="pop" role="listbox" aria-label={label}>
          <input autoFocus placeholder={`Search ${label.toLowerCase()}`} value={q} onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") { e.preventDefault(); setHl((h) => Math.min(shown.length - 1, h + 1)); }
              if (e.key === "ArrowUp") { e.preventDefault(); setHl((h) => Math.max(0, h - 1)); }
              if (e.key === "Enter" && shown[hl]) onToggle(shown[hl].value);
              if (e.key === "Escape") setOpen(false);
            }} />
          <div className="opts">
            {shown.map((o, i) => (
              <button key={o.value} className="opt" role="option" aria-checked={selected.includes(o.value)} data-hl={i === hl} onClick={() => onToggle(o.value)} onMouseEnter={() => setHl(i)}>
                <span className="box">{selected.includes(o.value) && <Check />}</span>
                <span className="t">{o.label}</span>
                <span className="n">{counts.get(o.value) ?? 0}</span>
              </button>
            ))}
            {!shown.length && <div className="empty" style={{ minHeight: 64 }}>No match</div>}
          </div>
          {selected.length > 0 && (
            <div style={{ padding: 8, borderTop: "1px solid var(--line)" }}>
              <button className="btn ghost" onClick={() => { onClear(); }}><X /> Clear {label.toLowerCase()}</button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function useHover<T>() {
  const [v, setV] = useState<T | null>(null);
  return [v, setV] as const;
}
