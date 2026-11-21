# Data findings from profiling (raw files)

All numbers below come from profiling the raw extract. They drive the cleaning rules in `celeris/cleaning.py`
and the demand logic in `celeris/demand.py`.

## train.csv (248,248 raw rows)

### Errors (fixed)
| Issue | Rows | Evidence | Fix |
|---|---|---|---|
| Duplicate Record_ID, identical copy | 2,946 pairs | Same values and Load_Timestamp | Drop the copy |
| Duplicate Record_ID, restated | 732 pairs | Units/Revenue differ, second load 5-24 days later | Keep latest Load_Timestamp (rule 2) |
| Date in 7 formats | ~9,967 | `YYYY/MM`, `Mon YYYY`, `YYYY-MM-DD`, `Mon-YYYY`, `MM/YYYY`, `MM-YYYY` | Standardise to `YYYY-MM` |
| Year typo 2062 | 30 | Year column and Load_Timestamp both say 2026 | 2062 -> 2026 |
| Year/Month disagree with Date | 246 month, 30 year | Date is authoritative | Recompute from Date (rule 1) |
| SKU_ID format | ~2,973 | `THM008`, ` HYD-041`, `HYD_006`, `PMP-55`, `BSS-6` | Normalise to `FAM-NNN` |
| Product_Family blank | 1,252 | Prefix and master agree everywhere else | Fill from master |
| SKU_Description blank | 996 | | Fill from master |
| Region: 30 label variants | ~6,000 | `APAC`, `EU`, `LATAM`, `N. America`, `ME&A`, case variants | Map to 6 regions |
| Region blank | 745 | Record_IDs are assigned contiguously per SKU -> Region -> Date | Recover from neighbouring Record_IDs |
| Sales_Channel: 13 variants | ~3,350 | `T1 Distributor`, `OEM Direct`, `After-market`, case | Map to 4 channels |
| Customer_Name: 208 variants | ~3,500 | Case, double spaces, ` Inc.` suffix, dropped letters | Fuzzy-match to 12 customers |
| Units with thousands separator | 44 | `9,600` | Parse; then reconcile with revenue |
| Units `-` | 218 | Price 0 and revenue 0 (zero-order signature) | 0 |
| Units blank, price 0, revenue 0 | ~619 | Zero-order signature (all 35,805 zero rows have price 0) | 0 |
| Units blank, revenue and price present | ~2,545 | | Units = revenue / price |
| Units blank, revenue blank, price > 0 | ~332 | Mostly Latin America 2023-03..05 (EV-033 ERP migration) | Unknown, not zero |
| Negative units | ~488 | Magnitude matches series level; revenue also negative | Absolute value |
| Units x10 / x100 | ~370 | Revenue / list price is an integer near the series level | Units = revenue / price |
| Units in packs of 10 (India 2021-07..12) | ~385 | Price = 10x list; units ~ 1/10 of normal; stockout file confirms | Units x10 (Shipped_Units when listed); list price |
| Price in cents (x100) | ~619 | Revenue reconciles with list price | List price |
| Price in EUR (Europe 2022-01..03) | ~502 | Price = 0.89 x list, exact | List price; revenue recomputed |
| Price 0 with units > 0 | ~299 | | List price |
| Revenue x10 | ~425 | Units at series level; revenue / price = 10x level | Revenue = units x price |
| Revenue non-systematic mismatch | ~184 | Revenue / price is not an integer | Revenue = units x price |
| Missing rows | ~980 | Record_ID gaps inside a series block; 19 series start 1 month late; 21 end early | Explicit missing rows (never zero) |
| Sales before launch (BSS-018) | 16 | Sales 2025-02..05 in 4 regions; master Launch_Date 2025-06 | Keep transactions; flag master |

### Price structure
* One list price per SKU and year, identical in every region, changing on 1 January.
* Jul-Dec 2022: all invoices exactly 1.06 x list (EV-027 surcharge). Real, kept.
* Forecast window list-price increases: +4.5% Jan 2027 (EV-059), +4.0% Jan 2028 (EV-065).

### Series structure
* 3,083 SKU-region series (601 SKUs x up to 6 regions). Middle East & Africa opens 2022-01 (EV-024).
* Each series has one customer and one channel; 23 series switch customer once (2022-07..2025-05).
* Every series starts at max(2019-01, Launch_Date, region opening) and ends 2026-10 or at EOL.
* Ordering cycles: zero share per series is 0% (monthly), ~50% (every 2nd month) or ~67% (quarterly). Cycles change over time.
  When a series orders every k months, each order carries about k months of demand.
* Holidays: ~36% of Europe series ship 0 in August every year and catch up in September (about 1.29x).
  ~33% of North America series ship 0 in July and catch up in August (about 1.33x). The same series repeat each year
  (P(zero next year | zero this year) = 0.99). Smaller zero rates appear in APAC Jan/Feb, India Nov, LatAm Dec.
* 16 series stop ordering for 10-19 months up to 2026-10 (lost accounts). All 16 are in test.

### Real events (keep, flag, model or exclude)
* COVID-19 (EV-009..013): total units halve in Apr-May 2020, recover by Sep 2020.
* Chip shortage (EV-019), Electrical Assemblies 2021-03..2022-09. Fill rate falls from ~0.89 to ~0.48 (2021-09) and back.
  The stockout file lists only ~69% of ELA series-months in the window. Unlisted months show the same depression
  (0.825 vs 0.818 of reference level), so they were constrained too.
* Pre-buy: 9% price increase announced 15 Nov 2022 (EV-030). Nov-Dec 2022 run ~14% above normal; Jan-Feb 2023 ~9% below.
  Smaller increases show no pre-buy.
* Nexon Motor Group Europe strike 2023-10..11 (EV-038): ~20% of normal volume, 70% in December.
* Helios Auto Parts India second line from 2025-09 (EV-052): permanent level increase.
* Red Sea disruption (EV-039) on Export 2024-01..03: Jan-Feb dip, March catch-up.
* One-off orders: about 50 rows at 8-28x the series median with consistent revenue.
* EV shift: EV SKUs grow strongly; ICE SKUs decline ~45% from 2019 to 2026; Universal flat.

### Forecast-window events
* EV-062: Orion Driveline North America planned retooling shutdown 2027-07..08.
* EV-063 North America retooling July 2027, EV-064 Europe shutdown August 2027.
* Lunar New Year (APAC) 2027-02 and 2028-01/02; Ramadan (MEA) 2027-02/03 and 2028-01/02.

## sku_master.csv (601 SKUs)
* 6 Discontinued (EOL 2021-06..2024-09), 3 EOL Announced (PTC-005 EOL 2027-05, PMP-003 EOL 2027-08, THM-001 EOL 2027-12),
  3 Planned Launch (PTC-029 2027-03 replaces PTC-005; PMP-020 2027-06 replaces PMP-003; THM-012 2027-10 replaces THM-001).
* 6 historical replacement pairs give the old-to-new transition curve: ELA-014->ELA-015, HYD-020->HYD-021,
  PMP-017->PMP-018, PTC-025->PTC-027, PTC-026->PTC-028, THM-009->THM-010. New SKU launches 3-4 months before old EOL.

## test.csv (58,219 rows, 3,068 series)
* 3,058 series x 19 months; 10 series for the 3 planned launches (8, 12 or 15 months).
* Test rows exist after EOL for EOL-announced SKUs. Rule 5 means those must be 0.
* Customer and channel per series equal the last customer in train.

## macro_indicators.csv (114 rows, 113 months)
* 2022-06 duplicated with different PMI and orders index. Keep the row consistent with neighbours (52.7, 104.3).
* 5 blanks (one in each of 5 indicators). Interpolate.
* Auto_Production_YoY_Pct for 2019 is a fraction (-0.015 = -1.5%). Multiply by 100.
* PMI 2023-05 = 4.79 is a decimal shift. Use 47.9.

## inventory_stockouts.csv (5,830 rows)
* Lost = Requested + Carried_In - Shipped - Backordered holds on every row. No duplicates.
* 41 listed months have no train row. Use them to fill the missing rows.
* Backordered units ship next month. Only 251 of 1,321 backorders have the next month listed, so in unlisted
  next months Units_Sold includes the carried-in backorder.
