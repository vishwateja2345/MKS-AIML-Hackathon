"""Paths, calendar and canonical label maps shared by every pipeline stage."""
from __future__ import annotations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

HIST_START, HIST_END = "2019-01", "2026-10"
FC_START, FC_END = "2026-11", "2028-05"


def ym_to_t(ym: str) -> int:
    """'2019-01' -> 0 (month index used everywhere in the pipeline)."""
    return (int(ym[:4]) - 2019) * 12 + int(ym[5:7]) - 1


def t_to_ym(t: int) -> str:
    return f"{2019 + int(t) // 12}-{int(t) % 12 + 1:02d}"


T_HIST = ym_to_t(HIST_END) + 1          # 94 history months
T_ALL = ym_to_t(FC_END) + 1             # 113 months incl. forecast window
H_FC = T_ALL - T_HIST                   # 19
MONTHS = [t_to_ym(t) for t in range(T_ALL)]

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
CUSTOMERS = ["Apex Tier One", "Atlas Mideast Components", "Crestline Manufacturing", "Falcon Gulf Motors",
             "Helios Auto Parts", "Kestrel Mobility", "Meridian Assembly", "Nexon Motor Group", "Orion Driveline",
             "Quantum Drive Systems", "Solaris Automotive", "Vantara Auto"]

REGION_MAP = {
    "north america": "North America", "n. america": "North America", "na": "North America",
    "europe": "Europe", "eu": "Europe",
    "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America", "latam": "Latin America", "latin-america": "Latin America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "mea": "Middle East & Africa", "me&a": "Middle East & Africa",
}
CHANNEL_MAP = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket",
    "export": "Export",
}
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
              "Raw_Material_Cost_Index", "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct",
              "Fuel_Price_Index", "EV_Adoption_Index"]

# Moving holidays (from events_calendar.csv, parsed at run time; these are only fallbacks for unit tests).
SURCHARGE = {"start": "2022-07", "end": "2022-12", "factor": 1.06}
ELA_SHORTAGE = ("2021-03", "2022-09")

# Backtest design: rolling origin, 19-month horizon (origin = last month of history used).
BACKTEST_ORIGINS = ["2023-09", "2024-03", "2024-09", "2025-03"]

RNG = np.random.default_rng(20261121)
