"""Central configuration: paths, calendar constants and canonical label sets."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("CELERIS_RAW_DIR", ROOT / "data" / "raw"))
OUT_DIR = Path(os.environ.get("CELERIS_OUT_DIR", ROOT / "outputs"))

CLEAN_DIR = OUT_DIR / "clean"
DQ_DIR = OUT_DIR / "dq"
ANOMALY_DIR = OUT_DIR / "anomalies"
DRIVERS_DIR = OUT_DIR / "drivers"
FEATURES_DIR = OUT_DIR / "features"
BACKTEST_DIR = OUT_DIR / "backtest"
FORECAST_DIR = OUT_DIR / "forecast"
SUBMISSION_PATH = OUT_DIR / "submission.csv"

HIST_START = "2019-01"
HIST_END = "2026-10"
FC_START = "2026-11"
FC_END = "2028-05"
HORIZON = 19

REGIONS = [
    "North America",
    "Europe",
    "Asia Pacific",
    "India",
    "Latin America",
    "Middle East & Africa",
]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
CUSTOMERS = [
    "Vantara Auto",
    "Helios Auto Parts",
    "Orion Driveline",
    "Quantum Drive Systems",
    "Meridian Assembly",
    "Apex Tier One",
    "Solaris Automotive",
    "Nexon Motor Group",
    "Crestline Manufacturing",
    "Atlas Mideast Components",
    "Falcon Gulf Motors",
    "Kestrel Mobility",
]
FAMILY_CODES = {
    "BSS": "Brake & Safety Systems",
    "CSS": "Chassis & Structural",
    "ELA": "Electrical Assemblies",
    "HYD": "Hydraulic Systems",
    "PMP": "Precision Machined Parts",
    "PTC": "Powertrain Components",
    "THM": "Thermal Management",
}
# Middle East & Africa sales region opened in January 2022 (events calendar EV-024).
REGION_OPEN = {"Middle East & Africa": "2022-01"}

# Temporary 6% raw-material surcharge on all invoices, Jul-Dec 2022 (EV-027).
SURCHARGE_START = "2022-07"
SURCHARGE_END = "2022-12"
SURCHARGE_FACTOR = 1.06

# Annual list-price increases effective 1 January in the forecast window (EV-059, EV-065).
FORECAST_PRICE_INCREASE = {2027: 0.045, 2028: 0.040}

# Semiconductor allocation affecting Electrical Assemblies (EV-019).
CHIP_SHORTAGE_START = "2021-03"
CHIP_SHORTAGE_END = "2022-09"


def ensure_dirs() -> None:
    for d in (CLEAN_DIR, DQ_DIR, ANOMALY_DIR, DRIVERS_DIR, FEATURES_DIR, BACKTEST_DIR, FORECAST_DIR):
        d.mkdir(parents=True, exist_ok=True)

# Each family belongs to exactly one business unit (consistent in >99.9% of transactions).
FAMILY_BU = {
    "Brake & Safety Systems": "Safety & Compliance",
    "Chassis & Structural": "Advanced Manufacturing",
    "Electrical Assemblies": "Electronics & Controls",
    "Hydraulic Systems": "Fluid Control Group",
    "Precision Machined Parts": "Advanced Manufacturing",
    "Powertrain Components": "Power & Drive Systems",
    "Thermal Management": "Fluid Control Group",
}
FAMILY_CODE_OF = {v: k for k, v in FAMILY_CODES.items()}

# Annual list-price increases effective 1 January (events calendar), in percent.
PRICE_INCREASE_PCT = {2019: 2.0, 2020: 2.0, 2021: 2.5, 2022: 5.0, 2023: 9.0, 2024: 4.5,
                      2025: 3.7, 2026: 3.7, 2027: 4.5, 2028: 4.0}

# Backtest: rolling origins, each scored on the full 19-month horizon inside history.
BACKTEST_ORIGINS = ["2023-03", "2023-09", "2024-03", "2024-09", "2025-03"]
FINAL_ORIGIN = HIST_END
