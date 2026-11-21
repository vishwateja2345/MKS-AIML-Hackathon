# Control tower front end

React 18, TypeScript, Vite and d3. There is no chart library: every chart is drawn in `src/charts.tsx` so that the
forecast zone, ranges and pins look the same everywhere.

```
src/data.ts       data pack loader and the selection engine (filters, totals, accuracy, breakdowns)
src/store.ts      view, filters, theme, hover and tour state; the URL hash
src/charts.tsx    time chart, navigator, stacked bars, ranked list, heat grid, virtual table, series map
src/shell.tsx     sidebar, top bar, shared filter bar
src/overlays.tsx  search (Ctrl K) and the shortcut sheet
src/story.tsx     the guided tour
src/v_*.tsx       the twelve views
src/app.css       tokens (graphite ramp, one accent, Plex type) and components
```

The page reads `outputs/web/data.json` and `outputs/web/arrays.bin`, which `celeris/webdata.py` writes from the
pipeline outputs. `python -m celeris.web` rebuilds them when an input is newer and serves `web/dist/`.

```bash
npm install
npm run dev        # http://localhost:5173, proxies /data to python -m celeris.web on port 8765
npm run check      # type check
npm run build      # type check, then write web/dist/ (commit it: the app runs without Node)
```
