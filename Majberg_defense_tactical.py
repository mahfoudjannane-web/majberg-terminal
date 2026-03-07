# ╔══════════════════════════════════════════════════════════════════════════════════════════╗
# ║          M A J B E R G   D E F E N S E   T A C T I C A L   T E R M I N A L            ║
# ║     Aerospace & Defense Sector Intelligence Platform — Institutional Grade              ║
# ║     Principal Quant Architect / Lead A&D Analyst  //  Tier-1 Hedge Fund                ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════╝
#
#  UNIVERSE COVERAGE:
#    Defense Titans   : LMT (Lockheed Martin), RTX (Raytheon), GD (General Dynamics),
#                       NOC (Northrop Grumman), BA (Boeing Defense)
#    Drone/Tech Pure  : AVAV (AeroVironment), KTOS (Kratos), PLTR (Palantir)
#    Supply Chain/Mat : REMX (Rare Earth ETF), URA (Uranium ETF)
#
#  ARCHITECTURE:
#    Layer 0  — SSL Bypass + Imports
#    Layer 1  — Page Config + Military CSS
#    Layer 2  — Global Constants & Sector Taxonomy
#    Layer 3  — SyntheticDataEngine (DoD Contracts, Backlog, B2B)
#    Layer 4  — MarketDataIngestion (yfinance + GBM Fallback)
#    Layer 5  — DefenseNLPEngine (custom lexicon, Alpha Signal)
#    Layer 6  — QuantAnalyticsEngine (Geo Beta, Technicals, Supply Chain)
#    Layer 7  — Chart & Visualization Factory
#    Layer 8  — UI Component Library
#    Layer 9  — Main Application Orchestrator

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 0 — SSL BYPASS (required on macOS for NLTK/VADER downloads)
# ─────────────────────────────────────────────────────────────────────────────
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import warnings
warnings.filterwarnings("ignore")

# ── Standard Library ──────────────────────────────────────────────────────────
import datetime
import hashlib
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union

# ── Numeric & Data ────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, norm
from scipy.optimize import minimize

# ── Streamlit ─────────────────────────────────────────────────────────────────
import streamlit as st

# ── Plotly ────────────────────────────────────────────────────────────────────
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Market Data ───────────────────────────────────────────────────────────────
import yfinance as yf

# ── NLP ───────────────────────────────────────────────────────────────────────
import nltk
nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ── Portfolio Optimization (optional) ────────────────────────────────────────
try:
    from pypfopt import EfficientFrontier, risk_models, expected_returns
    from pypfopt import BlackLittermanModel, black_litterman
    PYPFOPT_AVAILABLE: bool = True
except ImportError:
    PYPFOPT_AVAILABLE: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — PAGE CONFIG + MILITARY CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="MAJBERG DEFENSE TACTICAL",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

MILITARY_CSS: str = """
<style>
  /* ── Tactical font import ── */
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;600;900&family=Source+Code+Pro:wght@300;400;600&display=swap');

  /* ── CSS Variables ── */
  :root {
    --bg-primary:   #000000;
    --bg-panel:     #030603;
    --bg-raised:    #080d08;
    --green-neon:   #39FF14;
    --green-dim:    #1a7a08;
    --green-ghost:  rgba(57,255,20,0.06);
    --red-alert:    #FF073A;
    --red-dim:      #7a0318;
    --red-ghost:    rgba(255,7,58,0.06);
    --amber:        #FFB800;
    --amber-ghost:  rgba(255,184,0,0.06);
    --blue-tac:     #00D4FF;
    --white-dim:    #AAAAAA;
    --border:       #0f1f0f;
    --border-hot:   #1a3a1a;
    --scan-green:   rgba(57,255,20,0.03);
  }

  /* ── Global Reset ── */
  html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    color: var(--green-neon) !important;
    font-family: 'Share Tech Mono', 'Source Code Pro', monospace !important;
    cursor: crosshair !important;
  }

  /* ── Scanline overlay ── */
  [data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background: repeating-linear-gradient(
      0deg,
      var(--scan-green) 0px, var(--scan-green) 1px,
      transparent 1px, transparent 3px
    );
    pointer-events: none; z-index: 9999;
  }

  /* ── Remove Streamlit chrome ── */
  #MainMenu, footer, header,
  [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stHeader"], [data-testid="stStatusWidget"] { display: none !important; }

  /* ── Kill padding ── */
  .block-container { padding: 0.3rem 0.5rem !important; max-width: 100% !important; }
  [data-testid="stVerticalBlock"] { gap: 0.2rem !important; }
  [data-testid="column"] { padding: 0 0.1rem !important; }
  section[data-testid="stSidebar"] { display: none !important; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 3px; height: 3px; }
  ::-webkit-scrollbar-track { background: #000; }
  ::-webkit-scrollbar-thumb { background: var(--green-dim); }

  /* ── TACTICAL PANELS ── */
  .tac-panel {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-top: 2px solid var(--green-neon);
    padding: 7px 10px 10px 10px;
    margin-bottom: 3px;
    position: relative;
  }
  .tac-panel::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--green-neon), transparent);
    opacity: 0.4;
  }
  .tac-panel-red   { border-top-color: var(--red-alert) !important; }
  .tac-panel-amber { border-top-color: var(--amber) !important; }
  .tac-panel-blue  { border-top-color: var(--blue-tac) !important; }

  /* ── PANEL HEADER ── */
  .tac-header {
    font-family: 'Orbitron', monospace;
    font-size: 8px;
    font-weight: 600;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--green-neon);
    margin-bottom: 7px;
    padding-bottom: 5px;
    border-bottom: 1px solid var(--border-hot);
    text-shadow: 0 0 8px var(--green-dim);
  }
  .tac-header-red   { color: var(--red-alert) !important; text-shadow: 0 0 8px var(--red-dim) !important; }
  .tac-header-amber { color: var(--amber) !important; text-shadow: 0 0 8px rgba(255,184,0,0.3) !important; }
  .tac-header-blue  { color: var(--blue-tac) !important; text-shadow: 0 0 8px rgba(0,212,255,0.3) !important; }

  /* ── TOP RIBBON ── */
  .ribbon-outer {
    background: #000;
    border-bottom: 2px solid var(--green-neon);
    padding: 3px 8px;
    display: flex;
    align-items: center;
    overflow: hidden;
    white-space: nowrap;
    box-shadow: 0 2px 20px rgba(57,255,20,0.15);
  }
  .ribbon-logo {
    font-family: 'Orbitron', monospace;
    font-size: 11px; font-weight: 900;
    color: var(--green-neon);
    letter-spacing: 5px;
    margin-right: 18px;
    text-shadow: 0 0 15px var(--green-neon), 0 0 30px var(--green-dim);
    white-space: nowrap;
  }
  .ribbon-separator { color: var(--border-hot); margin: 0 8px; font-size: 10px; }
  .ribbon-item { display: inline-block; padding: 0 12px 0 0; font-size: 10px; white-space: nowrap; border-right: 1px solid #0f1f0f; margin-right: 12px; }
  .rtick { color: #666; font-size: 9px; }
  .rprice { color: #ccc; margin: 0 3px; font-size: 10px; }
  .rup   { color: var(--green-neon); font-size: 10px; text-shadow: 0 0 6px var(--green-dim); }
  .rdown { color: var(--red-alert);  font-size: 10px; text-shadow: 0 0 6px var(--red-dim); }
  .rflat { color: #555; font-size: 10px; }
  .ribbon-time { color: var(--green-neon); font-size: 9px; margin-left: auto; opacity: 0.7; letter-spacing: 2px; white-space: nowrap; }

  /* ── METRIC TILES ── */
  .mtile {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    padding: 5px 8px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .mtile::after {
    content: '';
    position: absolute; bottom: 0; left: 0; right: 0; height: 1px;
    background: var(--green-neon); opacity: 0.2;
  }
  .mt-lbl  { font-size: 7px; letter-spacing: 2px; color: #444; text-transform: uppercase; font-family: 'Orbitron', monospace; }
  .mt-val  { font-size: 16px; font-weight: 600; color: var(--green-neon); line-height: 1.2; text-shadow: 0 0 8px var(--green-dim); }
  .mt-val-red   { color: var(--red-alert) !important; text-shadow: 0 0 8px var(--red-dim) !important; }
  .mt-val-amber { color: var(--amber) !important; text-shadow: 0 0 6px rgba(255,184,0,0.3) !important; }
  .mt-val-blue  { color: var(--blue-tac) !important; }
  .mt-sub  { font-size: 8px; color: #333; margin-top: 1px; }
  .mt-up   { font-size: 9px; color: var(--green-neon); }
  .mt-down { font-size: 9px; color: var(--red-alert); }
  .mt-flat { font-size: 9px; color: #444; }

  /* ── ALPHA SIGNAL BADGE ── */
  .alpha-badge {
    display: inline-block; padding: 3px 12px;
    font-family: 'Orbitron', monospace;
    font-size: 10px; font-weight: 600; letter-spacing: 3px;
    border: 1px solid; text-transform: uppercase;
  }
  .alpha-bullish  { color: var(--green-neon); border-color: var(--green-neon); background: var(--green-ghost); text-shadow: 0 0 8px var(--green-dim); }
  .alpha-bearish  { color: var(--red-alert);  border-color: var(--red-alert);  background: var(--red-ghost);   text-shadow: 0 0 8px var(--red-dim); }
  .alpha-neutral  { color: var(--amber);       border-color: var(--amber);       background: var(--amber-ghost); }
  .alpha-critical { color: var(--red-alert); border-color: var(--red-alert); background: rgba(255,7,58,0.15); animation: blink-border 1s infinite; }

  /* ── THREAT LEVEL INDICATOR ── */
  .threat-bar-wrap { margin: 4px 0; }
  .threat-label { font-size: 8px; color: #555; letter-spacing: 2px; display: flex; justify-content: space-between; margin-bottom: 2px; }
  .threat-bar { height: 4px; background: #0d0d0d; border: 1px solid #111; position: relative; }
  .threat-fill { height: 100%; transition: width 0.3s; }

  /* ── CONTRACT BADGE ── */
  .contract-item {
    background: var(--bg-raised);
    border-left: 3px solid var(--green-neon);
    padding: 4px 8px;
    margin: 3px 0;
    font-size: 9px;
    color: #888;
  }
  .contract-item .c-ticker { color: var(--green-neon); font-weight: 600; font-size: 10px; }
  .contract-item .c-value  { color: var(--amber); font-size: 10px; }
  .contract-item .c-agency { color: var(--blue-tac); font-size: 8px; letter-spacing: 1px; }
  .contract-item-red { border-left-color: var(--red-alert) !important; }

  /* ── CONFLICT SCANNER ITEM ── */
  .conflict-item {
    padding: 4px 6px;
    border-bottom: 1px solid #0a0a0a;
    font-size: 9px;
  }
  .cf-region { color: var(--amber); font-size: 8px; letter-spacing: 2px; }
  .cf-event  { color: #888; margin: 1px 0; }
  .cf-impact { font-size: 8px; }
  .cf-high   { color: var(--red-alert); }
  .cf-med    { color: var(--amber); }
  .cf-low    { color: var(--green-neon); }

  /* ── DATAFRAME OVERRIDES ── */
  [data-testid="stDataFrame"] iframe { border: none !important; }
  .stDataFrame { border: 1px solid #0f1f0f !important; }

  /* ── SELECT / INPUT WIDGETS ── */
  [data-testid="stSelectbox"] label,
  [data-testid="stMultiSelect"] label,
  [data-testid="stSlider"] label,
  [data-testid="stCheckbox"] label {
    font-size: 8px !important; color: #444 !important;
    letter-spacing: 2px; text-transform: uppercase;
    font-family: 'Orbitron', monospace !important;
  }
  .stSelectbox > div > div,
  .stMultiSelect > div > div {
    background: #080d08 !important;
    border: 1px solid #1a3a1a !important;
    color: var(--green-neon) !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 11px !important;
  }

  /* ── BUTTONS ── */
  .stButton > button {
    background: #000 !important;
    border: 1px solid var(--green-neon) !important;
    color: var(--green-neon) !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 8px !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    padding: 5px 14px !important;
    text-shadow: 0 0 6px var(--green-dim);
    box-shadow: 0 0 10px rgba(57,255,20,0.1);
  }
  .stButton > button:hover {
    background: var(--green-neon) !important;
    color: #000 !important;
    box-shadow: 0 0 20px var(--green-neon);
  }

  /* ── TABS ── */
  [data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #000 !important;
    border-bottom: 1px solid #0f1f0f !important;
    gap: 0 !important;
  }
  [data-testid="stTabs"] [data-baseweb="tab"] {
    background: #000 !important; color: #333 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 8px !important; letter-spacing: 3px !important;
    text-transform: uppercase !important;
    padding: 5px 14px !important;
    border: none !important; border-right: 1px solid #0f1f0f !important;
  }
  [data-testid="stTabs"] [aria-selected="true"] {
    color: var(--green-neon) !important;
    border-bottom: 2px solid var(--green-neon) !important;
    background: #030603 !important;
    text-shadow: 0 0 8px var(--green-dim);
  }
  [data-testid="stTabContent"] { background: #000 !important; padding: 5px 0 !important; }

  /* ── DIVIDER ── */
  hr { border-color: #0f1f0f !important; margin: 3px 0 !important; }

  /* ── Plotly container ── */
  [data-testid="stPlotlyChart"] { padding: 0 !important; }

  /* ── Animations ── */
  @keyframes blink-border {
    0%, 100% { border-color: var(--red-alert); box-shadow: 0 0 8px var(--red-alert); }
    50% { border-color: var(--red-dim); box-shadow: none; }
  }
  @keyframes pulse-green {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }
  .pulse { animation: pulse-green 2s infinite; }

  /* ── HEATMAP TABLE ── */
  .heatmap-cell { text-align: center; font-size: 9px; padding: 3px 5px; border: 1px solid #0f1f0f; }

  /* ── STATUS INDICATOR ── */
  .status-dot-green { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--green-neon); box-shadow: 0 0 6px var(--green-neon); margin-right: 4px; animation: pulse-green 1.5s infinite; }
  .status-dot-red   { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--red-alert); box-shadow: 0 0 6px var(--red-alert); margin-right: 4px; animation: blink-border 1s infinite; }

  /* ── PROGRESS BAR CUSTOM ── */
  [data-testid="stProgress"] > div > div { background: var(--green-neon) !important; box-shadow: 0 0 8px var(--green-dim); }
  [data-testid="stProgress"] > div { background: #0a0a0a !important; }

  /* ── Footer ── */
  .tac-footer {
    text-align: center; font-size: 7px; color: #1a1a1a;
    letter-spacing: 4px; padding: 4px 0;
    border-top: 1px solid #0a0a0a; margin-top: 4px;
    font-family: 'Orbitron', monospace;
  }
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — GLOBAL CONSTANTS & SECTOR TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════

# ── Sector classification ─────────────────────────────────────────────────────
DEFENSE_TITANS: Dict[str, str] = {
    "LMT":  "Lockheed Martin",
    "RTX":  "Raytheon Technologies",
    "GD":   "General Dynamics",
    "NOC":  "Northrop Grumman",
    "BA":   "Boeing",
}

DRONE_TECH: Dict[str, str] = {
    "AVAV": "AeroVironment",
    "KTOS": "Kratos Defense",
    "PLTR": "Palantir Technologies",
}

SUPPLY_CHAIN: Dict[str, str] = {
    "REMX": "VanEck Rare Earth/Strategic Metals ETF",
    "URA":  "Global X Uranium ETF",
}

ALL_TICKERS: Dict[str, str] = {**DEFENSE_TITANS, **DRONE_TECH, **SUPPLY_CHAIN}

# Ticker categories for display logic
TICKER_CATEGORY: Dict[str, str] = {
    **{t: "TITAN"   for t in DEFENSE_TITANS},
    **{t: "DRONE"   for t in DRONE_TECH},
    **{t: "SUPPLY"  for t in SUPPLY_CHAIN},
}

# Ribbon also includes macro/raw material proxies
RIBBON_EXTRA: Dict[str, str] = {
    "TI-ETF": "REMX",     # Titanium proxy
    "URAN":   "URA",
    "DXY":    "DX-Y.NYB",
    "US10Y":  "^TNX",
    "VIX":    "^VIX",
    "OIL":    "CL=F",
}

# Base prices for synthetic fallback (approximate real values)
SYNTHETIC_BASE_PRICES: Dict[str, float] = {
    "LMT":  475.0,  "RTX":  110.0,  "GD":   285.0,
    "NOC":  480.0,  "BA":   195.0,  "AVAV":  145.0,
    "KTOS":  22.0,  "PLTR":  24.0,  "REMX":  38.0,
    "URA":   27.0,
}

# DoD Agency codes
DOD_AGENCIES: List[str] = [
    "US ARMY", "US NAVY", "USAF", "DARPA", "MDA",
    "SOCOM", "DIA", "DISA", "US MARINES", "USSF",
]

# Program names for synthetic contract data
DEFENSE_PROGRAMS: Dict[str, List[str]] = {
    "LMT": ["F-35 Lightning II", "AEGIS Combat System", "PAC-3 MSE", "THAAD", "Black Hawk"],
    "RTX": ["Stinger MANPADS", "SM-3 Block IIA", "AIM-120 AMRAAM", "Javelin", "SPY-6 Radar"],
    "GD":  ["Abrams M1A2 SEPv3", "Stryker Combat Vehicle", "Virginia-class Sub", "Ajax IFV", "M109A7"],
    "NOC": ["B-21 Raider", "Global Hawk UAS", "E-2D Hawkeye", "GBSD ICBM", "Triton MQ-4C"],
    "BA":  ["KC-46A Tanker", "P-8 Poseidon", "AH-64E Apache", "MQ-25 Stingray", "SLS Rocket"],
    "AVAV":["Switchblade 600", "Jump 20 VTOL", "Puma AE", "Raven B", "Vapor 35"],
    "KTOS":["Valkyrie XQ-58", "Gremlins D", "Zeus HPEM", "SkyBorg Drone", "Oriole Target"],
    "PLTR":["TITAN Ground Station", "Maven Smart System", "ATAK Software", "Gotham AI", "MetaConstellation"],
    "REMX":["HPMS Magnet Supply", "Strategic Reserve Build", "Allied Mineral Supply Chain", "Dysprosium Contract", "Neodymium Alliance"],
    "URA": ["SMR Reactor Fuel", "Naval Reactor Fuel", "Strategic Uranium Reserve", "HALEU Supply", "Enriched Fuel Program"],
}

# Plotly base layout
PLOTLY_DARK: Dict[str, Any] = dict(
    paper_bgcolor="#000000",
    plot_bgcolor="#010501",
    font=dict(family="Share Tech Mono, monospace", color="#444444", size=9),
    xaxis=dict(gridcolor="#080d08", zerolinecolor="#0f1f0f", tickfont=dict(size=8, color="#555")),
    yaxis=dict(gridcolor="#080d08", zerolinecolor="#0f1f0f", tickfont=dict(size=8, color="#555")),
    margin=dict(l=4, r=4, t=26, b=4),
    legend=dict(bgcolor="rgba(0,0,0,0.9)", bordercolor="#0f1f0f", borderwidth=1,
                font=dict(size=8, color="#666")),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#010501", bordercolor="#39FF14", font=dict(family="Share Tech Mono", size=9, color="#39FF14")),
)

# Color palette
C_GREEN  = "#39FF14"
C_RED    = "#FF073A"
C_AMBER  = "#FFB800"
C_BLUE   = "#00D4FF"
C_DIM    = "#444444"
C_GHOST  = "rgba(57,255,20,0.08)"
C_DARK   = "#030603"


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — SYNTHETIC DATA ENGINE
# Enterprise-grade mock data generator for DoD contract intelligence
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DoDContractRecord:
    """Represents a single DoD contract award event."""
    date: datetime.date
    ticker: str
    company: str
    program: str
    agency: str
    value_bn: float          # Contract value in billions USD
    contract_type: str       # IDIQ, LPTA, FFP, CPFF, T&M
    duration_years: int
    option_value_bn: float   # Total potential with options
    is_ceiling: bool         # True if ceiling value (IDIQ)
    classified: bool


@dataclass
class BacklogRecord:
    """Quarterly backlog snapshot for an A&D company."""
    ticker: str
    quarter: str             # e.g. "2024Q1"
    funded_backlog_bn: float
    total_backlog_bn: float
    book_to_bill: float
    yoy_growth_pct: float
    orders_bn: float
    revenue_bn: float


class SyntheticDataEngine:
    """
    Enterprise-grade synthetic data generator for DoD/A&D sector intelligence.

    Generates statistically coherent mock data for:
        - DoD Contract Awards history (3 years, per ticker)
        - Order Backlog time series
        - Book-to-Bill ratios
        - Conflict intensity heatmap
        - Macro geopolitical events timeline
    All random seeds are deterministic per ticker for reproducibility.
    """

    # Contract type distribution weights
    CONTRACT_TYPE_WEIGHTS: Dict[str, float] = {
        "IDIQ": 0.35, "FFP": 0.30, "CPFF": 0.18,
        "LPTA": 0.10, "T&M": 0.07,
    }

    # Typical backlog multiples by company type
    BACKLOG_REVENUE_MULTIPLES: Dict[str, Tuple[float, float]] = {
        "LMT":  (4.0, 5.5),  "RTX":  (3.5, 5.0),  "GD":   (3.0, 4.5),
        "NOC":  (4.5, 6.0),  "BA":   (8.0, 12.0),  "AVAV": (1.5, 2.5),
        "KTOS": (2.0, 3.5),  "PLTR": (1.2, 2.0),   "REMX": (0.5, 1.0),
        "URA":  (0.3, 0.8),
    }

    # Approximate annual revenues (billions USD) for realism
    ANNUAL_REVENUES: Dict[str, float] = {
        "LMT":  67.5,  "RTX":  68.9,  "GD":  42.3,
        "NOC":  36.6,  "BA":   77.8,  "AVAV":  0.58,
        "KTOS":  2.27, "PLTR":  2.23, "REMX": 0.12,
        "URA":   0.08,
    }

    def __init__(self) -> None:
        """Initialize the engine. Seeds are ticker-deterministic."""
        self._contract_cache: Dict[str, List[DoDContractRecord]] = {}
        self._backlog_cache:  Dict[str, List[BacklogRecord]]      = {}

    def _seed_for_ticker(self, ticker: str, extra: int = 0) -> int:
        """Generate a deterministic seed from ticker name."""
        h = int(hashlib.md5(f"{ticker}{extra}".encode()).hexdigest()[:8], 16)
        return h % (2**31)

    def generate_dod_contracts(
        self,
        ticker: str,
        years: int = 3,
    ) -> List[DoDContractRecord]:
        """
        Generate a realistic historical DoD contract award series for a ticker.

        The contract frequency, values, and agency mix are calibrated to
        approximate the disclosed public contract data for each company.

        Args:
            ticker: Company ticker symbol
            years:  Number of years of history to generate

        Returns:
            List of DoDContractRecord sorted chronologically
        """
        if ticker in self._contract_cache:
            return self._contract_cache[ticker]

        rng = np.random.default_rng(self._seed_for_ticker(ticker, 1))
        rev = self.ANNUAL_REVENUES.get(ticker, 1.0)

        # Number of contracts scales with company size
        n_contracts = int(rng.integers(
            low=max(5, int(rev * 0.4)),
            high=max(15, int(rev * 1.2)),
        ))

        programs = DEFENSE_PROGRAMS.get(ticker, ["Classified Program"])
        agencies = DOD_AGENCIES.copy()
        contract_types = list(self.CONTRACT_TYPE_WEIGHTS.keys())
        ct_weights     = list(self.CONTRACT_TYPE_WEIGHTS.values())

        end_date   = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=365 * years)
        date_range = (end_date - start_date).days

        records: List[DoDContractRecord] = []
        for _ in range(n_contracts):
            # Random date in range
            delta = int(rng.integers(0, date_range))
            award_date = start_date + datetime.timedelta(days=delta)

            # Contract value — log-normal calibrated to company revenue
            scale = rev * rng.uniform(0.005, 0.12)
            value = float(np.clip(rng.lognormal(np.log(scale + 0.01), 0.8), 0.01, rev * 0.5))
            duration = int(rng.integers(1, 6))
            option_val = value * rng.uniform(1.2, 3.5)
            ct = str(rng.choice(contract_types, p=ct_weights))
            agency = str(rng.choice(agencies))
            program = str(rng.choice(programs))
            classified = bool(rng.random() < 0.08)

            records.append(DoDContractRecord(
                date=award_date,
                ticker=ticker,
                company=ALL_TICKERS.get(ticker, ticker),
                program=f"[CLASSIFIED]" if classified else program,
                agency=agency,
                value_bn=round(value, 3),
                contract_type=ct,
                duration_years=duration,
                option_value_bn=round(option_val, 3),
                is_ceiling=(ct == "IDIQ"),
                classified=classified,
            ))

        records.sort(key=lambda r: r.date)
        self._contract_cache[ticker] = records
        return records

    def generate_backlog_series(
        self,
        ticker: str,
        quarters: int = 12,
    ) -> List[BacklogRecord]:
        """
        Generate a realistic quarterly backlog and book-to-bill series.

        Backlog follows a mean-reverting process with sector-appropriate
        growth trends and volatility. Book-to-bill oscillates around 1.0
        with geopolitical shock bumps.

        Args:
            ticker:   Company ticker
            quarters: Number of quarters of history (default 12 = 3 years)

        Returns:
            List of BacklogRecord in chronological order
        """
        if ticker in self._backlog_cache:
            return self._backlog_cache[ticker]

        rng = np.random.default_rng(self._seed_for_ticker(ticker, 2))
        rev_annual = self.ANNUAL_REVENUES.get(ticker, 1.0)
        rev_quarterly = rev_annual / 4.0

        mult_range = self.BACKLOG_REVENUE_MULTIPLES.get(ticker, (2.0, 4.0))
        init_mult  = rng.uniform(*mult_range)
        total_backlog = rev_annual * init_mult

        # Mean-reversion parameters
        theta = 0.15   # speed
        mu    = rev_annual * np.mean(mult_range)
        sigma = rev_annual * rng.uniform(0.03, 0.12)

        records: List[BacklogRecord] = []
        today = datetime.date.today()

        for i in range(quarters - 1, -1, -1):
            # Quarter label
            qdate    = today - datetime.timedelta(days=i * 91)
            year     = qdate.year
            quarter  = (qdate.month - 1) // 3 + 1
            qlabel   = f"{year}Q{quarter}"

            # Ornstein-Uhlenbeck step for backlog
            dB = float(rng.normal(0, 1))
            dt = 0.25
            total_backlog += theta * (mu - total_backlog) * dt + sigma * math.sqrt(dt) * dB
            total_backlog = max(total_backlog, rev_annual * 0.3)

            funded_ratio  = rng.uniform(0.55, 0.80)
            funded_backlog = total_backlog * funded_ratio

            # Book-to-bill: mean ~1.05 with volatility
            btb = float(rng.normal(1.05, 0.18))
            btb = float(np.clip(btb, 0.6, 1.8))

            # Orders derived from B2B
            orders  = rev_quarterly * btb
            revenue = rev_quarterly * rng.uniform(0.88, 1.12)

            # YoY growth (compare to 4 quarters ago, approximate)
            yoy = float(rng.normal(0.065, 0.08))

            records.append(BacklogRecord(
                ticker=ticker,
                quarter=qlabel,
                funded_backlog_bn=round(funded_backlog, 2),
                total_backlog_bn=round(total_backlog, 2),
                book_to_bill=round(btb, 3),
                yoy_growth_pct=round(yoy * 100, 2),
                orders_bn=round(orders, 3),
                revenue_bn=round(revenue, 3),
            ))

        self._backlog_cache[ticker] = records
        return records

    @staticmethod
    def generate_conflict_events() -> List[Dict[str, Any]]:
        """
        Returns a hardcoded catalog of geopolitical conflict catalyst events
        with defense market impact assessments.
        """
        return [
            {"region": "EASTERN EUROPE", "theater": "Ukraine-Russia",
             "event": "Artillery shell shortage reported in NATO eastern flank",
             "impact_score": 88, "beneficiaries": ["GD", "RTX", "LMT"], "level": "HIGH"},
            {"region": "MIDDLE EAST", "theater": "Red Sea / Houthi",
             "event": "Aegis destroyer deploys SM-2 vs hypersonic threat",
             "impact_score": 92, "beneficiaries": ["RTX", "LMT", "NOC"], "level": "HIGH"},
            {"region": "INDO-PACIFIC", "theater": "Taiwan Strait",
             "event": "PLA conducts live-fire drills in restricted zone",
             "impact_score": 75, "beneficiaries": ["NOC", "LMT", "AVAV"], "level": "HIGH"},
            {"region": "EASTERN EUROPE", "theater": "NATO Summit",
             "event": "28 member states commit to 2% GDP defense spending",
             "impact_score": 85, "beneficiaries": ["LMT", "RTX", "GD", "NOC"], "level": "HIGH"},
            {"region": "AFRICA", "theater": "Sahel Region",
             "event": "SOCOM deploys special operations assets; ISR demand spikes",
             "impact_score": 62, "beneficiaries": ["AVAV", "KTOS", "PLTR"], "level": "MED"},
            {"region": "MIDDLE EAST", "theater": "Iran Nuclear",
             "event": "IAEA reports 90% enrichment activity at Fordow facility",
             "impact_score": 94, "beneficiaries": ["LMT", "NOC", "RTX"], "level": "HIGH"},
            {"region": "INDO-PACIFIC", "theater": "South China Sea",
             "event": "US Navy conducts dual-carrier FONOP in SCS",
             "impact_score": 70, "beneficiaries": ["NOC", "RTX", "BA"], "level": "MED"},
            {"region": "EUROPE", "theater": "Supply Chain",
             "event": "Titanium sponge exports from Russia sanctioned by EU",
             "impact_score": 78, "beneficiaries": ["REMX", "URA"], "level": "HIGH"},
            {"region": "GLOBAL", "theater": "Drone Warfare",
             "event": "FPV drone saturation tactics disrupt armor formations",
             "impact_score": 82, "beneficiaries": ["AVAV", "KTOS", "PLTR"], "level": "HIGH"},
            {"region": "GLOBAL", "theater": "Cyber / EW",
             "event": "Nation-state APT targets critical infrastructure grids",
             "impact_score": 68, "beneficiaries": ["PLTR", "NOC", "RTX"], "level": "MED"},
            {"region": "NORTH AFRICA", "theater": "Libya",
             "event": "Turkish Bayraktar TB3 deployment escalates regional arms race",
             "impact_score": 55, "beneficiaries": ["AVAV", "KTOS"], "level": "MED"},
            {"region": "GLOBAL", "theater": "Nuclear",
             "event": "US authorizes $100B long-range nuclear modernization sprint",
             "impact_score": 96, "beneficiaries": ["NOC", "GD", "LMT"], "level": "HIGH"},
        ]

    @staticmethod
    def generate_macro_headlines() -> List[str]:
        """
        Returns hardcoded realistic defense-sector news headlines for NLP analysis.
        Calibrated to cover the full spectrum of sector sentiment.
        """
        return [
            "Pentagon awards $17.2B IDIQ contract to Lockheed for F-35 Block 4 sustainment",
            "Raytheon Stinger MANPADS production rate doubles as NATO stockpile replenishment accelerates",
            "Northrop Grumman B-21 Raider enters low-rate initial production, Air Force orders 5 aircraft",
            "Senate Armed Services Committee approves $858B NDAA with 8.7% topline increase",
            "General Dynamics awarded $4.1B Abrams M1A2 SEPv3 contract for Poland national defense",
            "AeroVironment Switchblade 600 loitering munition proves decisive in contested airspace",
            "Kratos Valkyrie XQ-58 completes autonomous wingman teaming flight with F-22",
            "Palantir TITAN system receives full MTO approval for US Army AI battlefield integration",
            "DARPA funds $700M hypersonic glide vehicle development program with NOC prime",
            "NATO Secretary-General announces allied spending hit 2% GDP threshold for first time",
            "Boeing KC-46A tanker reaches full operational capability with 120 aircraft delivered",
            "US Army awards $9.8B Stryker DVH contract to General Dynamics for European deployment",
            "Uranium enrichment capacity shortfall threatens naval reactor fuel supply through 2028",
            "Rare earth magnet supply chain vulnerability report triggers emergency DoD action",
            "SpaceX Starshield awarded $1.8B classified reconnaissance satellite contract",
            "RTX AM-RAAM-ER export cleared for Japan, Taiwan amid Pacific deterrence push",
            "SOCOM issues urgent procurement request for 5,000 additional loitering munitions",
            "Congressional Budget Office warns of $500B defense modernization funding gap",
            "Allied defense stocks surge as Russian offensive action expands Ukrainian front",
            "Ceasefire negotiations in Eastern Europe stall; artillery resupply orders accelerate",
            "Israel-Hamas conflict drives Iron Dome interceptor demand; RTX production maxed",
            "China unveils J-36 stealth aircraft prototype, Pentagon fast-tracks NGAD response",
            "UK announces AUKUS nuclear submarine funding commitment of GBP 3.8B",
            "Houthi anti-ship missile attack sinks commercial vessel in Red Sea shipping lane",
            "DoD Inspector General flags $1.9T in unsupported journal vouchers — procurement review",
        ]

    @staticmethod
    def generate_supply_chain_data(n: int = 252) -> pd.DataFrame:
        """
        Generate synthetic daily price series for supply chain raw materials.
        Includes: Titanium sponge index, Neodymium, Cobalt, Lithium, Uranium spot.

        Args:
            n: Number of trading days

        Returns:
            DataFrame with columns for each material price index
        """
        rng = np.random.default_rng(9999)
        dates = pd.bdate_range(end=datetime.date.today(), periods=n)

        def gbm_series(s0: float, mu: float, sigma: float) -> np.ndarray:
            returns = rng.normal(mu / 252, sigma / np.sqrt(252), n)
            return s0 * np.exp(np.cumsum(returns))

        # Uranium has had a major bull run (S0 = $25, recent ~$100)
        uranium = gbm_series(s0=55.0, mu=0.32, sigma=0.35)
        # Titanium sponge — military-grade ($/kg proxy)
        titanium = gbm_series(s0=12.0, mu=0.06, sigma=0.14)
        # Neodymium ($/kg) — rare earth magnet
        neodymium = gbm_series(s0=68.0, mu=0.04, sigma=0.22)
        # Cobalt ($/lb) — battery and superalloy
        cobalt = gbm_series(s0=15.0, mu=-0.02, sigma=0.28)
        # Lithium carbonate ($/MT proxy)
        lithium = gbm_series(s0=40000, mu=-0.15, sigma=0.55)

        return pd.DataFrame({
            "Uranium ($/lb)":        uranium,
            "Titanium ($/kg)":       titanium,
            "Neodymium ($/kg)":      neodymium,
            "Cobalt ($/lb)":         cobalt,
            "Lithium ($/MT)":        lithium / 1000,  # Scale to readable
        }, index=dates)


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 4 — MARKET DATA INGESTION ENGINE
# yfinance primary + GBM stochastic fallback
# ═══════════════════════════════════════════════════════════════════════════════

class GBMFallbackGenerator:
    """
    Geometric Brownian Motion price generator for API failure recovery.

    Calibrates drift (mu) and volatility (sigma) from the sector taxonomy
    to produce statistically plausible defense-sector price paths.
    """

    # (mu_annual, sigma_annual) by ticker category
    SECTOR_PARAMS: Dict[str, Tuple[float, float]] = {
        "TITAN":  (0.14, 0.22),   # Large-cap defense: moderate growth, low vol
        "DRONE":  (0.22, 0.42),   # High-growth small-cap: higher vol
        "SUPPLY": (0.18, 0.38),   # Commodity-linked: cyclical
    }

    def generate(
        self,
        ticker: str,
        n_days: int = 756,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate synthetic OHLCV DataFrame using GBM with stochastic volatility.

        Uses Heston-inspired vol-of-vol to create realistic fat-tail returns.

        Args:
            ticker:  Ticker symbol for seed and parameter lookup
            n_days:  Number of trading days to simulate
            seed:    Optional random seed override

        Returns:
            DataFrame with columns [Open, High, Low, Close, Volume]
        """
        effective_seed = seed if seed is not None else (
            int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16) % (2**31)
        )
        rng   = np.random.default_rng(effective_seed)
        cat   = TICKER_CATEGORY.get(ticker, "TITAN")
        mu, sigma_base = self.SECTOR_PARAMS.get(cat, (0.15, 0.25))
        s0    = SYNTHETIC_BASE_PRICES.get(ticker, 100.0)
        dt    = 1 / 252

        # Stochastic volatility (CIR process for vol)
        kappa, theta_v, xi = 3.0, sigma_base**2, 0.4
        v    = np.zeros(n_days)
        v[0] = sigma_base**2
        for t in range(1, n_days):
            dW_v = rng.normal(0, 1)
            v[t] = abs(v[t-1] + kappa*(theta_v - v[t-1])*dt + xi*math.sqrt(max(v[t-1], 1e-8)*dt)*dW_v)

        # Log-returns with time-varying vol
        dW_s   = rng.normal(0, 1, n_days)
        log_r  = (mu - 0.5*v)*dt + np.sqrt(v*dt)*dW_s
        closes = s0 * np.exp(np.cumsum(log_r))
        closes[0] = s0

        # OHLC from daily returns
        intra_vol  = np.sqrt(v) * rng.uniform(0.5, 1.5, n_days) * 0.3
        highs  = closes * (1 + np.abs(rng.normal(0, intra_vol)))
        lows   = closes * (1 - np.abs(rng.normal(0, intra_vol)))
        opens  = np.roll(closes, 1)
        opens[0] = s0

        # Volume — log-normal scaled to company size
        rev    = SyntheticDataEngine.ANNUAL_REVENUES.get(ticker, 1.0)
        v_base = max(50_000, int(rev * 200_000))
        volumes = rng.lognormal(np.log(v_base), 0.7, n_days).astype(int)

        dates = pd.bdate_range(end=datetime.date.today(), periods=n_days)
        return pd.DataFrame({
            "Open":   opens,  "High": highs, "Low": lows,
            "Close":  closes, "Volume": volumes.astype(float),
        }, index=dates)


_gbm_gen = GBMFallbackGenerator()
_synth   = SyntheticDataEngine()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ribbon_prices() -> Dict[str, Dict[str, float]]:
    """
    Fetch live prices for all tickers appearing in the top ribbon.

    Returns:
        Dict mapping label -> {"price": float, "pct": float}
    """
    all_ribbon_tickers = {**{t: t for t in ALL_TICKERS}, **RIBBON_EXTRA}
    result: Dict[str, Dict[str, float]] = {}

    synthetic_bases: Dict[str, float] = {
        **SYNTHETIC_BASE_PRICES,
        "DX-Y.NYB": 104.2, "^TNX": 4.35, "^VIX": 17.5, "CL=F": 82.0,
    }

    for label, ticker in all_ribbon_tickers.items():
        try:
            raw = yf.download(
                ticker, period="2d", interval="1d",
                progress=False, auto_adjust=True, actions=False,
            )
            if raw is None or len(raw) < 2:
                raise ValueError("insufficient data")
            closes = raw["Close"].dropna().values.flatten()
            price  = float(closes[-1])
            prev   = float(closes[-2])
            pct    = (price - prev) / prev * 100.0 if prev != 0 else 0.0
            result[label] = {"price": price, "pct": pct}
        except Exception:
            base  = synthetic_bases.get(ticker, synthetic_bases.get(label, 100.0))
            rng   = np.random.default_rng(int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16) % (2**31))
            noise = float(rng.normal(0, 0.007))
            pct   = float(rng.normal(0.15, 0.95))
            result[label] = {"price": round(base * (1 + noise), 3), "pct": round(pct, 3)}

    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "2y") -> pd.DataFrame:
    """
    Fetch OHLCV history for a single ticker. Falls back to GBM synthetic.

    Args:
        ticker: Yahoo Finance ticker symbol
        period: yfinance period string ("1y", "2y", "3y", etc.)

    Returns:
        DataFrame with [Open, High, Low, Close, Volume] columns
    """
    n_map = {"1y": 252, "2y": 504, "3y": 756, "5y": 1260}
    n_fallback = n_map.get(period, 504)
    try:
        raw = yf.download(
            ticker, period=period, interval="1d",
            progress=False, auto_adjust=True, actions=False,
        )
        if raw is None or len(raw) < 30:
            raise ValueError("insufficient data")
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.xs(ticker, axis=1, level=1) if ticker in raw.columns.get_level_values(1) else raw
        df = raw[["Open","High","Low","Close","Volume"]].dropna()
        df.columns = ["Open","High","Low","Close","Volume"]
        return df
    except Exception:
        return _gbm_gen.generate(ticker, n_days=n_fallback)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multi_ohlcv(tickers: Tuple[str, ...], period: str = "2y") -> Dict[str, pd.DataFrame]:
    """
    Batch fetch OHLCV for multiple tickers with per-ticker fallback.

    Args:
        tickers: Tuple of ticker strings (tuple for hashability with st.cache_data)
        period:  yfinance period string

    Returns:
        Dict mapping ticker -> OHLCV DataFrame
    """
    result: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        result[t] = fetch_ohlcv(t, period=period)
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_sector_close_matrix(period: str = "2y") -> pd.DataFrame:
    """
    Fetch close price matrix for all tickers (for correlation/beta analysis).

    Args:
        period: yfinance period string

    Returns:
        DataFrame with tickers as columns, dates as index
    """
    all_t = list(ALL_TICKERS.keys())
    n_map = {"1y": 252, "2y": 504, "3y": 756}
    n     = n_map.get(period, 504)
    try:
        raw = yf.download(
            all_t, period=period, interval="1d",
            progress=False, auto_adjust=True, actions=False,
        )
        if raw is None or len(raw) < 30:
            raise ValueError("insufficient data")
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"]
        else:
            closes = raw[["Close"]]
        closes = closes.ffill().bfill().dropna(how="all")
        # Fill any still-missing tickers with synthetic
        for t in all_t:
            if t not in closes.columns or closes[t].isna().mean() > 0.3:
                synth = _gbm_gen.generate(t, n_days=n)
                closes[t] = synth["Close"].values[:len(closes)]
        return closes.dropna(how="all")
    except Exception:
        # Full synthetic fallback
        dfs = {}
        for t in all_t:
            s = _gbm_gen.generate(t, n_days=n)
            dfs[t] = s["Close"]
        closes = pd.DataFrame(dfs)
        return closes


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 5 — DEFENSE NLP ENGINE
# Custom defense-sector lexicon + Alpha Signal computation
# ═══════════════════════════════════════════════════════════════════════════════

# ── MASSIVE DEFENSE-SPECIFIC SENTIMENT LEXICON ───────────────────────────────
# Scores range from -5.0 (extremely bearish) to +5.0 (extremely bullish).
# Calibration logic:
#   +5.0: Contract awards, production acceleration, landmark programs
#   +3.0: Moderate positive signals (spending increases, threat responses)
#   +1.5: Mildly positive (R&D milestones, export clearances)
#   -1.5: Mildly negative (program delays, cost overruns)
#   -3.0: Significant negative (cancellations, budget cuts)
#   -5.0: Catastrophic negative (major crash, fundamental program failure)

DEFENSE_LEXICON: Dict[str, float] = {
    # ── Ultra-bullish: Major contract awards ─────────────────────────────────
    "IDIQ":                     +5.0,
    "contract awarded":         +5.0,
    "sole source award":        +4.8,
    "billion contract":         +4.8,
    "LRIP approved":            +4.5,
    "full rate production":     +4.8,
    "production ramp":          +4.2,
    "multiyear contract":       +4.5,
    "indefinite delivery":      +3.8,
    "OTA agreement":            +3.5,

    # ── Specific programs & platforms ────────────────────────────────────────
    "F-35":                     +3.8,
    "F-35 Lightning":           +4.0,
    "F-22":                     +3.5,
    "B-21 Raider":              +4.5,
    "B-21":                     +4.2,
    "NGAD":                     +4.0,
    "GBSD":                     +4.0,
    "Sentinel ICBM":            +4.2,
    "Virginia-class":           +4.0,
    "Columbia-class":           +4.0,
    "Switchblade":              +4.5,
    "Switchblade 600":          +4.8,
    "Javelin":                  +3.8,
    "HIMARS":                   +3.8,
    "Patriot":                  +3.8,
    "THAAD":                    +4.2,
    "Iron Dome":                +3.8,
    "AEGIS":                    +3.8,
    "SM-3":                     +3.8,
    "SM-6":                     +3.5,
    "AIM-120":                  +3.5,
    "AMRAAM":                   +3.5,
    "Stinger":                  +4.0,
    "Valkyrie":                 +4.2,
    "Stryker":                  +3.5,
    "Abrams":                   +3.8,
    "Apache":                   +3.5,
    "Black Hawk":               +3.2,
    "P-8 Poseidon":             +3.5,
    "MQ-25":                    +3.8,
    "Global Hawk":              +3.5,
    "Reaper":                   +3.2,
    "Puma":                     +3.2,
    "Raven":                    +3.0,
    "KC-46":                    +3.5,
    "E-2D Hawkeye":             +3.5,
    "TITAN":                    +3.5,
    "Gotham":                   +3.8,
    "Palantir AIP":             +4.0,

    # ── Geopolitical threat catalysts (bullish for defense) ──────────────────
    "hypersonic":               +4.2,
    "hypersonic missile":       +4.5,
    "hypersonic threat":        +4.5,
    "nuclear":                  +3.5,
    "nuclear modernization":    +4.0,
    "ballistic missile":        +3.5,
    "cruise missile":           +3.2,
    "drone swarm":              +4.0,
    "loitering munition":       +4.2,
    "FPV drone":                +3.8,
    "saturation attack":        +4.0,
    "directed energy":          +3.8,
    "laser weapon":             +3.5,
    "electronic warfare":       +3.5,
    "cyberattack":              +3.2,
    "ransomware attack":        +2.5,
    "nation-state threat":      +3.0,
    "APT":                      +2.8,

    # ── Geopolitical events ───────────────────────────────────────────────────
    "NATO":                     +2.5,
    "NATO defense spending":    +3.8,
    "2% GDP":                   +3.5,
    "AUKUS":                    +3.8,
    "QUAD":                     +3.0,
    "Pacific deterrence":       +3.2,
    "Taiwan":                   +3.5,
    "Taiwan Strait":            +4.0,
    "South China Sea":          +3.5,
    "Red Sea":                  +3.8,
    "Houthi":                   +3.8,
    "Ukraine":                  +3.5,
    "Ukraine war":              +4.0,
    "Russia invasion":          +4.2,
    "Iran":                     +3.5,
    "Iran nuclear":             +4.0,
    "Hezbollah":                +3.2,
    "Hamas":                    +3.2,
    "IRGC":                     +3.5,
    "Strait of Hormuz":         +4.2,
    "North Korea":              +3.0,
    "DPRK":                     +3.2,
    "missile launch":           +4.0,
    "artillery shells":         +4.0,
    "ammunition shortage":      +4.2,
    "stockpile replenishment":  +4.0,
    "emergency procurement":    +4.5,
    "urgent operational need":  +4.5,
    "SOCOM":                    +3.5,
    "special operations":       +3.2,

    # ── Budget & policy positives ─────────────────────────────────────────────
    "NDAA":                     +3.5,
    "defense budget increase":  +4.0,
    "supplemental funding":     +4.2,
    "continuing resolution":    +1.5,
    "Pentagon":                 +1.5,
    "DoD":                      +1.5,
    "DoD contract":             +3.8,
    "cost-plus contract":       +3.0,
    "backlog growth":           +3.5,
    "book-to-bill":             +3.0,
    "order intake":             +3.0,
    "export approval":          +3.5,
    "FMS":                      +3.5,
    "Foreign Military Sales":   +3.8,
    "NATO export":              +4.0,
    "ally purchase":            +3.5,
    "co-production":            +3.2,
    "technology transfer":      +2.8,

    # ── Supply chain positives ────────────────────────────────────────────────
    "uranium":                  +3.0,
    "rare earth":               +3.0,
    "rare earth magnet":        +3.5,
    "HALEU":                    +3.5,
    "enriched uranium":         +3.2,
    "SMR":                      +3.0,
    "small modular reactor":    +3.0,
    "titanium supply":          +2.8,
    "neodymium":                +3.0,
    "dysprosium":               +3.0,
    "strategic minerals":       +3.2,
    "strategic reserve":        +3.5,
    "domestic production":      +3.0,
    "onshoring":                +2.8,

    # ── Bearish signals ───────────────────────────────────────────────────────
    "cost overrun":             -3.5,
    "schedule slip":            -3.0,
    "program delay":            -3.0,
    "contract cancellation":    -4.5,
    "program termination":      -4.8,
    "budget cut":               -3.5,
    "sequestration":            -4.0,
    "continuing resolution freeze": -3.0,
    "audit failure":            -3.0,
    "fraud investigation":      -4.0,
    "inspector general":        -2.5,
    "whistleblower":            -3.0,
    "class action":             -3.5,
    "export ban":               -3.0,
    "debarment":                -4.5,
    "protest upheld":           -3.5,
    "GAO protest":              -2.5,
    "lost contract":            -4.0,
    "protest sustained":        -3.8,
    "margin compression":       -3.0,
    "supply chain disruption":  -3.5,
    "titanium shortage":        -3.5,
    "rare earth embargo":       -4.0,
    "production halt":          -4.2,
    "strike":                   -3.5,
    "labor dispute":            -2.8,
    "recompete loss":           -4.0,
    "ceiling reduction":        -3.5,
    "deobligation":             -3.5,
    "ceasefire":                -2.5,   # reduces near-term demand
    "peace deal":               -2.0,
    "de-escalation":            -2.0,
    "arms embargo":             -3.5,
    "sanctions relief":         -2.0,
    "budget sequester":         -4.0,
    "continuing resolution":    -1.5,
    "debt ceiling":             -1.8,
    "government shutdown":      -2.5,
}


class DefenseNLPEngine:
    """
    Defense-sector Natural Language Processing engine.

    Combines:
        1. VADER baseline sentiment (general language understanding)
        2. Custom defense lexicon (domain-specific weighting)
        3. Ticker attribution (which companies benefit from each headline)
        4. Alpha Signal aggregation (sector-level bull/bear indicator)
    """

    TICKER_ATTRIBUTION: Dict[str, List[str]] = {
        "LMT":  ["f-35","lockheed","thaad","aegis","f-22","ngad","black hawk","c-130","f-16"],
        "RTX":  ["raytheon","stinger","patriot","sm-3","sm-6","amraam","javelin","aim-120","pratt","collins"],
        "GD":   ["general dynamics","abrams","stryker","virginia","columbia","gulfstream","m1a2","ajax"],
        "NOC":  ["northrop","b-21","raider","global hawk","gbsd","sentinel","e-2d","triton","mq-4"],
        "BA":   ["boeing","kc-46","apache","ah-64","p-8","mq-25","starliner","sls"],
        "AVAV": ["aerovironment","switchblade","jump 20","puma","raven","vapor","haps"],
        "KTOS": ["kratos","valkyrie","xq-58","gremlin","zeus","skyborg","mako"],
        "PLTR": ["palantir","gotham","titan","maven","atak","metaverse","aip","foundry"],
        "REMX": ["rare earth","neodymium","dysprosium","praseodymium","cobalt","strategic mineral","magnet"],
        "URA":  ["uranium","haleu","enriched","smr","nuclear reactor","naval reactor","enrichment"],
    }

    def __init__(self) -> None:
        """Initialize VADER and custom lexicon scorer."""
        self._sia = SentimentIntensityAnalyzer()
        # Inject defense lexicon into VADER's custom vocabulary
        self._sia.lexicon.update(DEFENSE_LEXICON)

    def score_headline(self, headline: str) -> Dict[str, Any]:
        """
        Compute multi-dimensional sentiment score for a single headline.

        Pipeline:
            1. VADER raw scores (including custom defense lexicon)
            2. Defense keyword boost scan
            3. Ticker attribution
            4. Final composite score

        Args:
            headline: Raw news headline string

        Returns:
            Dict with keys: raw_compound, defense_boost, composite,
                            signal, attributed_tickers, key_terms
        """
        h_lower = headline.lower()

        # ── Step 1: VADER + custom lexicon ──────────────────────────────────
        vader_scores  = self._sia.polarity_scores(headline)
        raw_compound  = vader_scores["compound"]

        # ── Step 2: Defense keyword boost ────────────────────────────────────
        defense_boost = 0.0
        key_terms_found: List[str] = []
        for kw, weight in DEFENSE_LEXICON.items():
            if kw.lower() in h_lower:
                defense_boost += weight * 0.08   # Scale to compound range
                key_terms_found.append(kw)

        # Clip boost and combine
        defense_boost = float(np.clip(defense_boost, -2.5, 2.5))
        composite     = float(np.clip(raw_compound + defense_boost * 0.4, -1.0, 1.0))

        # ── Step 3: Ticker attribution ────────────────────────────────────────
        attributed: List[str] = []
        for ticker, terms in self.TICKER_ATTRIBUTION.items():
            for term in terms:
                if term in h_lower:
                    if ticker not in attributed:
                        attributed.append(ticker)
                    break

        # ── Step 4: Signal classification ────────────────────────────────────
        if composite >= 0.35:
            signal = "BULLISH"
        elif composite >= 0.10:
            signal = "MILD BULL"
        elif composite <= -0.35:
            signal = "BEARISH"
        elif composite <= -0.10:
            signal = "MILD BEAR"
        else:
            signal = "NEUTRAL"

        return {
            "headline":          headline[:90] + ("..." if len(headline) > 90 else ""),
            "raw_compound":      round(raw_compound, 4),
            "defense_boost":     round(defense_boost, 4),
            "composite":         round(composite, 4),
            "signal":            signal,
            "attributed_tickers": attributed,
            "key_terms":         key_terms_found[:5],
            "pos":               round(vader_scores["pos"], 3),
            "neg":               round(vader_scores["neg"], 3),
            "neu":               round(vader_scores["neu"], 3),
        }

    def analyze_batch(self, headlines: List[str]) -> pd.DataFrame:
        """
        Batch-analyze a list of headlines and return structured DataFrame.

        Args:
            headlines: List of headline strings

        Returns:
            DataFrame with sentiment scores and signals
        """
        rows = [self.score_headline(h) for h in headlines]
        df   = pd.DataFrame(rows)
        return df

    def compute_alpha_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Aggregate batch NLP results into a sector-level Defense Alpha Signal.

        Computation:
            - Weighted average composite (weights = abs(composite) for emphasis)
            - Bullish/bearish ratio
            - Per-ticker attributed sentiment
            - Signal strength (0-100 scale)

        Args:
            df: Output DataFrame from analyze_batch()

        Returns:
            Dict with aggregated signal metrics
        """
        if df.empty:
            return {"signal": "NEUTRAL", "strength": 50.0, "direction": 0.0,
                    "bull_pct": 50.0, "bear_pct": 50.0, "ticker_scores": {}}

        composites = df["composite"].values
        weights    = np.abs(composites) + 0.01
        w_avg      = float(np.average(composites, weights=weights))

        bull_mask  = df["signal"].isin(["BULLISH", "MILD BULL"])
        bear_mask  = df["signal"].isin(["BEARISH", "MILD BEAR"])
        bull_pct   = bull_mask.sum() / len(df) * 100
        bear_pct   = bear_mask.sum() / len(df) * 100

        # Per-ticker attributed sentiment
        ticker_scores: Dict[str, float] = {}
        for ticker in ALL_TICKERS:
            mask = df["attributed_tickers"].apply(lambda lst: ticker in lst)
            sub  = df[mask]["composite"]
            ticker_scores[ticker] = float(sub.mean()) if not sub.empty else 0.0

        # Signal strength: 0 = max bearish, 50 = neutral, 100 = max bullish
        strength = float(np.clip((w_avg + 1.0) / 2.0 * 100, 0, 100))

        if w_avg >= 0.30:
            signal = "STRONG BULLISH"
        elif w_avg >= 0.10:
            signal = "BULLISH"
        elif w_avg <= -0.30:
            signal = "STRONG BEARISH"
        elif w_avg <= -0.10:
            signal = "BEARISH"
        else:
            signal = "NEUTRAL"

        return {
            "signal":        signal,
            "strength":      round(strength, 1),
            "direction":     round(w_avg, 4),
            "bull_pct":      round(bull_pct, 1),
            "bear_pct":      round(bear_pct, 1),
            "ticker_scores": ticker_scores,
            "n_headlines":   len(df),
        }

# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 6 — QUANTITATIVE A&D ANALYTICS ENGINE
# Geopolitical Beta, Technical Indicators, Supply Chain Correlation
# ═══════════════════════════════════════════════════════════════════════════════

class TechnicalIndicatorEngine:
    """
    Technical indicator calculator calibrated for defense-sector volatility.

    Defense stocks exhibit:
        - Lower beta to market (0.7-1.1 typical)
        - Contract-announcement-driven gap risk
        - Quarterly earnings with massive EPS swings
        - Low intraday volume relative to market cap

    Indicator calibrations account for these characteristics.
    """

    @staticmethod
    def ema(series: pd.Series, span: int, adjust: bool = False) -> pd.Series:
        """
        Exponential Moving Average.

        Args:
            series: Close price series
            span:   EMA span (periods)
            adjust: Use adjust=True for pandas ewm (standard EWM vs DEMA)

        Returns:
            EMA series (same index as input)
        """
        return series.ewm(span=span, adjust=adjust, min_periods=span).mean()

    @staticmethod
    def sma(series: pd.Series, window: int) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=window, min_periods=1).mean()

    @staticmethod
    def bollinger_bands(
        series: pd.Series,
        window: int = 20,
        num_std: float = 2.0,
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands with configurable standard deviation multiplier.

        For defense stocks, 2.5 STD is often more appropriate due to gap risk.

        Returns:
            Tuple (middle_band, upper_band, lower_band)
        """
        mid   = series.rolling(window=window, min_periods=window//2).mean()
        std   = series.rolling(window=window, min_periods=window//2).std(ddof=1)
        upper = mid + num_std * std
        lower = mid - num_std * std
        return mid, upper, lower

    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index using Wilder's smoothing method (RMA).

        Uses SMMA (Smoothed Moving Average) per Wilder's original specification,
        which produces different values than simple EWM RSI.

        Args:
            series: Close price series
            period: RSI lookback period

        Returns:
            RSI series in [0, 100]
        """
        delta  = series.diff()
        gain   = delta.clip(lower=0)
        loss   = -delta.clip(upper=0)

        # Wilder smoothing: alpha = 1/period
        avg_gain = gain.ewm(alpha=1.0/period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1.0/period, adjust=False, min_periods=period).mean()

        rs  = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0)

    @staticmethod
    def macd(
        series: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        MACD line, Signal line, and Histogram.

        Args:
            series: Close price series
            fast:   Fast EMA period (default 12)
            slow:   Slow EMA period (default 26)
            signal: Signal EMA period (default 9)

        Returns:
            Tuple (macd_line, signal_line, histogram)
        """
        ema_fast     = series.ewm(span=fast,   adjust=False, min_periods=fast).mean()
        ema_slow     = series.ewm(span=slow,   adjust=False, min_periods=slow).mean()
        macd_line    = ema_fast - ema_slow
        signal_line  = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
        histogram    = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range — key for defense stock volatility regime detection.

        Args:
            df:     OHLCV DataFrame
            period: ATR smoothing period

        Returns:
            ATR series
        """
        high  = df["High"]
        low   = df["Low"]
        close = df["Close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)
        return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

    @staticmethod
    def volume_weighted_price(df: pd.DataFrame) -> pd.Series:
        """
        Volume-Weighted Average Price (VWAP) for current period.
        Useful for institutional entry analysis on contract announcement days.
        """
        typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
        cum_vol       = df["Volume"].cumsum()
        cum_tpv       = (typical_price * df["Volume"]).cumsum()
        return cum_tpv / cum_vol.replace(0, np.nan)

    @staticmethod
    def defense_momentum_score(df: pd.DataFrame) -> pd.Series:
        """
        Defense-sector specific momentum composite.

        Combines RSI, MACD histogram direction, and 50/200 MA cross signal
        into a single [-1, +1] momentum score per day.

        Formula:
            momentum = (rsi_norm * 0.35) + (macd_norm * 0.35) + (ma_signal * 0.30)

        Args:
            df: OHLCV DataFrame

        Returns:
            Rolling momentum score series in [-1, +1]
        """
        close = df["Close"]

        rsi_series = TechnicalIndicatorEngine.rsi(close, 14)
        rsi_norm   = (rsi_series - 50.0) / 50.0   # Map [0,100] -> [-1,+1]

        macd_l, _, hist = TechnicalIndicatorEngine.macd(close)
        # Normalize histogram by rolling std
        hist_std  = hist.rolling(60, min_periods=10).std().replace(0, np.nan)
        macd_norm = (hist / hist_std).clip(-1, 1)

        ema50  = TechnicalIndicatorEngine.ema(close, 50)
        ema200 = TechnicalIndicatorEngine.ema(close, 200)
        # MA signal: +1 if EMA50 > EMA200, -1 otherwise
        ma_signal = pd.Series(
            np.where(ema50 >= ema200, 1.0, -1.0),
            index=close.index,
        ).rolling(10).mean()  # Smooth crossover noise

        momentum = (rsi_norm * 0.35 + macd_norm * 0.35 + ma_signal * 0.30)
        return momentum.clip(-1.0, 1.0)


class GeopoliticalBetaEngine:
    """
    Computes 'Geopolitical Beta' — the sensitivity of each defense ticker
    to the underlying macro geopolitical risk environment.

    Methodology:
        1. Construct a Geopolitical Risk Proxy (GRP) series:
           GRP = normalized combination of VIX, Oil price changes, and
           a synthetic conflict intensity index.
        2. Compute rolling OLS beta of each ticker's returns against GRP.
        3. Defense stocks with high positive geo-beta (e.g., AVAV, NOC)
           are most attractive when geopolitical risk escalates.

    A geo-beta > 1.5 means the stock gains 1.5% for every 1% increase
    in the geopolitical risk proxy.
    """

    @staticmethod
    def build_geo_risk_proxy(
        n: int = 504,
        seed: int = 42,
    ) -> pd.Series:
        """
        Construct the Geopolitical Risk Proxy (GRP) time series.

        Components:
            - Synthetic VIX-like fear gauge (volatility of volatility)
            - Oil price shock index (WTI daily returns, abs > 2%)
            - Conflict intensity score (stochastic with escalation shocks)

        Args:
            n:    Number of trading days
            seed: RNG seed for reproducibility

        Returns:
            Normalized GRP series in [0, 100]
        """
        rng   = np.random.default_rng(seed)
        dates = pd.bdate_range(end=datetime.date.today(), periods=n)

        # Component 1: VIX-like series (mean-reverting around 18)
        vix_lvl = np.zeros(n)
        vix_lvl[0] = 18.0
        for t in range(1, n):
            kappa = 4.0; theta = 18.0; sigma = 3.5
            dW = rng.normal(0, 1)
            vix_lvl[t] = max(8.0, vix_lvl[t-1] + kappa*(theta - vix_lvl[t-1])/252
                             + sigma*math.sqrt(1/252)*dW)
        # Inject geopolitical spikes
        spike_idx = rng.integers(30, n-5, size=8)
        for idx in spike_idx:
            vix_lvl[idx:idx+5] *= rng.uniform(1.3, 2.1)
            vix_lvl[idx:idx+5] = np.minimum(vix_lvl[idx:idx+5], 80.0)

        # Component 2: Oil shock index
        oil_prices = 82.0 * np.exp(np.cumsum(rng.normal(0, 0.018, n)))
        oil_ret    = np.diff(np.log(oil_prices), prepend=np.log(oil_prices[0]))
        oil_shock  = np.abs(oil_ret) * 100  # Abs log-return * 100

        # Component 3: Conflict intensity (escalation-de-escalation cycles)
        conflict   = np.zeros(n)
        conflict[0] = 40.0
        for t in range(1, n):
            # Slow mean reversion + jumps
            shock = rng.exponential(1.0) if rng.random() < 0.03 else 0
            conflict[t] = np.clip(
                conflict[t-1] * 0.995 + rng.normal(0, 1.5) + shock * 15, 10, 95
            )

        # Normalize each component to [0, 1]
        def norm01(arr: np.ndarray) -> np.ndarray:
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        grp = (norm01(vix_lvl) * 0.40
               + norm01(oil_shock) * 0.30
               + norm01(conflict) * 0.30) * 100

        return pd.Series(grp, index=dates, name="GRP")

    @staticmethod
    def compute_rolling_geo_beta(
        returns: pd.Series,
        grp: pd.Series,
        window: int = 63,
    ) -> pd.Series:
        """
        Compute rolling OLS beta of ticker returns vs Geopolitical Risk Proxy.

        Args:
            returns: Daily returns of the ticker
            grp:     Geopolitical Risk Proxy series (same index)
            window:  Rolling window in trading days (default 63 = 1 quarter)

        Returns:
            Rolling geo-beta series
        """
        aligned = pd.concat([returns, grp], axis=1, join="inner").dropna()
        aligned.columns = ["ret", "grp"]

        # Standardize GRP returns (1-day change in risk proxy)
        grp_chg = aligned["grp"].pct_change().fillna(0)

        betas: List[float] = []
        idx: List[Any]   = []

        for i in range(window, len(aligned)):
            y = aligned["ret"].iloc[i-window:i].values
            x = grp_chg.iloc[i-window:i].values
            if np.std(x) < 1e-9:
                betas.append(np.nan)
            else:
                # OLS: beta = Cov(y,x) / Var(x)
                cov = np.cov(y, x)
                beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
                betas.append(beta)
            idx.append(aligned.index[i])

        return pd.Series(betas, index=idx, name=f"Geo Beta ({returns.name})")

    @staticmethod
    def compute_all_geo_betas(
        closes: pd.DataFrame,
        window: int = 63,
    ) -> pd.DataFrame:
        """
        Compute geo-beta for all tickers in the sector matrix.

        Args:
            closes: Close price matrix (tickers as columns)
            window: Rolling OLS window

        Returns:
            DataFrame of geo-beta series (tickers as columns)
        """
        grp       = GeopoliticalBetaEngine.build_geo_risk_proxy(n=len(closes))
        grp.index = closes.index[-len(grp):]

        beta_cols: Dict[str, pd.Series] = {}
        for col in closes.columns:
            returns = np.log(closes[col] / closes[col].shift(1)).dropna()
            try:
                b = GeopoliticalBetaEngine.compute_rolling_geo_beta(returns, grp, window)
                beta_cols[col] = b
            except Exception:
                beta_cols[col] = pd.Series(dtype=float)

        return pd.DataFrame(beta_cols)


class SupplyChainAnalytics:
    """
    Analyzes correlation between raw material prices and defense manufacturer stocks.

    Key relationships:
        - Titanium price vs LMT, RTX, BA (airframe manufacturers)
        - Uranium vs URA/REMX (direct exposure)
        - Neodymium vs precision-guided munitions makers (AVAV, KTOS)
        - Cobalt vs AVAV, KTOS (battery-powered drone propulsion)

    Correlation method: Spearman rank (more robust to outliers than Pearson)
    with 63-day rolling windows.
    """

    @staticmethod
    def compute_supply_chain_correlation_matrix(
        closes: pd.DataFrame,
        supply_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute Spearman correlation matrix between supply chain materials
        and defense stock returns.

        Args:
            closes:    Close price matrix for defense tickers
            supply_df: Supply chain material price DataFrame

        Returns:
            Correlation DataFrame (materials as rows, tickers as columns)
        """
        # Align on common dates
        common_idx = closes.index.intersection(supply_df.index)
        if len(common_idx) < 20:
            # Fall back to synthetic
            common_idx = pd.bdate_range(end=datetime.date.today(), periods=min(len(closes), len(supply_df)))
            closes_a    = closes.iloc[-len(common_idx):]
            supply_a    = supply_df.iloc[-len(common_idx):]
        else:
            closes_a = closes.loc[common_idx]
            supply_a = supply_df.loc[common_idx]

        # Log returns
        def_ret  = np.log(closes_a / closes_a.shift(1)).dropna()
        sup_ret  = np.log(supply_a / supply_a.shift(1)).dropna()

        # Align again after differencing
        common2  = def_ret.index.intersection(sup_ret.index)
        def_ret  = def_ret.loc[common2]
        sup_ret  = sup_ret.loc[common2]

        corr_data: Dict[str, Dict[str, float]] = {}
        for mat in sup_ret.columns:
            corr_data[mat] = {}
            for ticker in def_ret.columns:
                try:
                    rho, _ = spearmanr(sup_ret[mat].values, def_ret[ticker].values)
                    corr_data[mat][ticker] = round(float(rho), 3)
                except Exception:
                    corr_data[mat][ticker] = 0.0

        return pd.DataFrame(corr_data).T  # materials as rows

    @staticmethod
    def compute_supply_vulnerability_score(
        corr_matrix: pd.DataFrame,
        supply_shocks: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """
        Compute per-ticker Supply Chain Vulnerability Score.

        Score = sum of (|correlation| * shock_magnitude) for each material.
        High score = ticker is highly exposed to supply chain disruption.

        Args:
            corr_matrix:   Output from compute_supply_chain_correlation_matrix()
            supply_shocks: Dict of material -> shock magnitude (0-1). If None,
                           uses equal-weight unit shocks.

        Returns:
            Dict mapping ticker -> vulnerability score (0-100)
        """
        if supply_shocks is None:
            supply_shocks = {mat: 1.0 for mat in corr_matrix.index}

        scores: Dict[str, float] = {}
        for ticker in corr_matrix.columns:
            total = 0.0
            for mat in corr_matrix.index:
                shock = supply_shocks.get(mat, 1.0)
                corr  = abs(corr_matrix.loc[mat, ticker])
                total += corr * shock
            # Normalize to 0-100
            max_possible = len(corr_matrix.index) * 1.0
            scores[ticker] = round(min(total / max_possible * 100, 100), 1)

        return scores


class QuantRiskEngine:
    """
    Portfolio-level quantitative risk analytics for the A&D sector.

    Computes:
        - Historical VaR and CVaR (95%, 99%)
        - Rolling Sharpe Ratio (63-day window)
        - Maximum Drawdown and Recovery period
        - Calmar Ratio (return / max drawdown)
        - Sector Beta to SPY (market beta)
    """

    @staticmethod
    def compute_var_cvar(
        returns: pd.Series,
        confidence_levels: Tuple[float, ...] = (0.95, 0.99),
    ) -> Dict[str, float]:
        """
        Historical simulation VaR and CVaR.

        Args:
            returns:           Daily return series
            confidence_levels: Tuple of confidence levels

        Returns:
            Dict with VaR_XX and CVaR_XX keys
        """
        r_clean  = returns.dropna().values
        r_sorted = np.sort(r_clean)
        results: Dict[str, float] = {}
        for cl in confidence_levels:
            alpha = 1.0 - cl
            idx   = max(int(math.floor(alpha * len(r_sorted))) - 1, 0)
            var   = float(-r_sorted[idx])
            cvar  = float(-r_sorted[:max(idx+1, 1)].mean())
            results[f"VaR_{int(cl*100)}"]  = round(var, 5)
            results[f"CVaR_{int(cl*100)}"] = round(cvar, 5)
        return results

    @staticmethod
    def compute_max_drawdown(returns: pd.Series) -> Dict[str, Any]:
        """
        Compute maximum drawdown, drawdown duration, and recovery time.

        Args:
            returns: Daily return series

        Returns:
            Dict with max_dd, peak_date, trough_date, dd_series
        """
        cum_ret  = (1 + returns.fillna(0)).cumprod()
        running_max = cum_ret.cummax()
        dd_series   = (cum_ret - running_max) / running_max

        max_dd   = float(dd_series.min())
        trough_idx = dd_series.idxmin()

        # Find the peak before trough
        peak_idx = cum_ret[:trough_idx].idxmax()

        return {
            "max_dd":        round(max_dd, 4),
            "max_dd_pct":    round(max_dd * 100, 2),
            "peak_date":     peak_idx,
            "trough_date":   trough_idx,
            "dd_series":     dd_series,
            "cum_returns":   cum_ret,
        }

    @staticmethod
    def rolling_sharpe(
        returns: pd.Series,
        window: int = 63,
        rf_annual: float = 0.035,
    ) -> pd.Series:
        """
        Annualized rolling Sharpe ratio.

        Args:
            returns:   Daily return series
            window:    Rolling window (63 = 1 quarter)
            rf_annual: Annual risk-free rate

        Returns:
            Rolling annualized Sharpe series
        """
        rf_daily = rf_annual / 252.0
        excess   = returns - rf_daily
        roll_mu  = excess.rolling(window, min_periods=window//2).mean()
        roll_sig = returns.rolling(window, min_periods=window//2).std()
        sharpe   = (roll_mu / roll_sig.replace(0, np.nan)) * math.sqrt(252)
        return sharpe

    @staticmethod
    def compute_sector_stats(closes: pd.DataFrame) -> pd.DataFrame:
        """
        Compute summary statistics for all tickers in the sector.

        Returns DataFrame with: Return_1Y, Vol_Ann, Sharpe, MaxDD, Beta_SPY columns.
        """
        returns = np.log(closes / closes.shift(1)).dropna()
        rows: List[Dict[str, Any]] = []

        for ticker in returns.columns:
            r = returns[ticker].dropna()
            if len(r) < 20:
                continue
            ret_1y   = float((r.tail(252).sum()))
            vol_ann  = float(r.std() * math.sqrt(252))
            sharpe   = (ret_1y - 0.035) / vol_ann if vol_ann > 0 else 0.0
            dd_info  = QuantRiskEngine.compute_max_drawdown(r)
            max_dd   = dd_info["max_dd_pct"]

            # Simple OLS beta vs equal-weight sector portfolio (proxy for market)
            sect_ret = returns.mean(axis=1).dropna()
            aligned  = pd.concat([r, sect_ret], axis=1, join="inner")
            if len(aligned) > 20 and aligned.iloc[:, 1].std() > 1e-9:
                cov = np.cov(aligned.values.T)
                beta = cov[0, 1] / cov[1, 1]
            else:
                beta = 1.0

            rows.append({
                "Ticker":    ticker,
                "Company":   ALL_TICKERS.get(ticker, ticker),
                "Cat":       TICKER_CATEGORY.get(ticker, "—"),
                "Ret 1Y":    f"{ret_1y*100:.1f}%",
                "Vol Ann":   f"{vol_ann*100:.1f}%",
                "Sharpe":    round(sharpe, 2),
                "Max DD":    f"{max_dd:.1f}%",
                "Sect Beta": round(float(beta), 2),
            })

        return pd.DataFrame(rows).set_index("Ticker")


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 7 — TACTICAL CHART & VISUALIZATION FACTORY
# All chart builders return Plotly figures with military aesthetic
# ═══════════════════════════════════════════════════════════════════════════════

_ti = TechnicalIndicatorEngine()


def _base_layout(**overrides: Any) -> Dict[str, Any]:
    """Return PLOTLY_DARK layout merged with overrides."""
    layout = dict(**PLOTLY_DARK)
    layout.update(overrides)
    return layout


def build_tactical_candlestick(
    df: pd.DataFrame,
    ticker: str,
    contracts: List[DoDContractRecord],
    overlays: List[str],
    show_volume: bool = True,
    show_rsi: bool = True,
) -> go.Figure:
    """
    Build the main tactical candlestick chart with DoD contract overlay.

    Multi-pane layout:
        Row 1 (60%): OHLC candlestick + moving averages + Bollinger + contract markers
        Row 2 (20%): Volume bars colored by price direction
        Row 3 (20%): RSI with overbought/oversold zones

    DoD Contract annotations appear as vertical lines + hover-enabled
    scatter markers at the high of each contract announcement day.

    Args:
        df:        OHLCV DataFrame
        ticker:    Ticker label string
        contracts: List of DoDContractRecord for this ticker
        overlays:  List of indicator names to overlay (["EMA20","EMA50","BB","VWAP"])
        show_volume: Include volume panel
        show_rsi:    Include RSI panel

    Returns:
        Plotly Figure object
    """
    rows = 1 + int(show_volume) + int(show_rsi)
    heights = {1: [1.0], 2: [0.65, 0.35], 3: [0.58, 0.22, 0.20]}[rows]

    titles  = [""] * rows
    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=heights,
        subplot_titles=titles,
    )

    close  = df["Close"]
    dates  = df.index

    # ── Candlestick ───────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=dates, open=df["Open"], high=df["High"],
        low=df["Low"],   close=close,
        name=ticker,
        increasing_line_color=C_GREEN, decreasing_line_color=C_RED,
        increasing_fillcolor=C_GREEN,  decreasing_fillcolor=C_RED,
        line_width=0.8, whiskerwidth=0.5,
    ), row=1, col=1)

    # ── Technical overlays ────────────────────────────────────────────────────
    if "EMA 20" in overlays:
        ema20 = _ti.ema(close, 20)
        fig.add_trace(go.Scatter(x=dates, y=ema20, name="EMA20",
            line=dict(color=C_GREEN, width=1.2, dash="dot"),
            hovertemplate="EMA20: %{y:.2f}<extra></extra>"), row=1, col=1)

    if "EMA 50" in overlays:
        ema50 = _ti.ema(close, 50)
        fig.add_trace(go.Scatter(x=dates, y=ema50, name="EMA50",
            line=dict(color=C_AMBER, width=1.2, dash="dot"),
            hovertemplate="EMA50: %{y:.2f}<extra></extra>"), row=1, col=1)

    if "EMA 200" in overlays:
        ema200 = _ti.ema(close, 200)
        fig.add_trace(go.Scatter(x=dates, y=ema200, name="EMA200",
            line=dict(color=C_BLUE, width=1.2, dash="longdash"),
            hovertemplate="EMA200: %{y:.2f}<extra></extra>"), row=1, col=1)

    if "Bollinger Bands" in overlays:
        mid, upper, lower = _ti.bollinger_bands(close, window=20, num_std=2.0)
        fig.add_trace(go.Scatter(x=dates, y=upper, name="BB Upper",
            line=dict(color="rgba(255,184,0,0.6)", width=0.8, dash="dash"),
            hovertemplate="BB+: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=lower, name="BB Lower",
            line=dict(color="rgba(255,184,0,0.6)", width=0.8, dash="dash"),
            fill="tonexty", fillcolor="rgba(255,184,0,0.04)",
            hovertemplate="BB-: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=mid, name="BB Mid",
            line=dict(color="rgba(255,184,0,0.3)", width=0.6),
            hovertemplate="BB Mid: %{y:.2f}<extra></extra>"), row=1, col=1)

    if "VWAP" in overlays:
        vwap = _ti.volume_weighted_price(df)
        fig.add_trace(go.Scatter(x=dates, y=vwap, name="VWAP",
            line=dict(color="rgba(0,212,255,0.7)", width=1.0),
            hovertemplate="VWAP: %{y:.2f}<extra></extra>"), row=1, col=1)

    # ── DoD Contract Overlay ──────────────────────────────────────────────────
    # Match contract dates to OHLCV index
    contract_xs: List[Any] = []
    contract_ys: List[float] = []
    contract_texts: List[str] = []

    for rec in contracts:
        # Find closest trading day
        c_date = pd.Timestamp(rec.date)
        if c_date < dates[0] or c_date > dates[-1]:
            continue
        # Nearest date in index
        nearest_idx = dates.searchsorted(c_date)
        nearest_idx = min(nearest_idx, len(dates) - 1)
        actual_date = dates[nearest_idx]
        high_price  = float(df["High"].iloc[nearest_idx]) * 1.015  # Offset above high
        contract_xs.append(actual_date)
        contract_ys.append(high_price)
        contract_texts.append(
            f"<b>{rec.agency}</b><br>"
            f"{rec.program}<br>"
            f"${rec.value_bn:.2f}B | {rec.contract_type}<br>"
            f"Option: ${rec.option_value_bn:.2f}B"
        )

    if contract_xs:
        fig.add_trace(go.Scatter(
            x=contract_xs, y=contract_ys,
            mode="markers",
            marker=dict(
                symbol="triangle-down",
                size=10,
                color=C_GREEN,
                line=dict(color="#000", width=0.5),
                opacity=0.9,
            ),
            name="DoD Contract Award",
            text=contract_texts,
            hovertemplate="%{text}<extra></extra>",
        ), row=1, col=1)

    # ── Volume panel ──────────────────────────────────────────────────────────
    vol_row = 2
    if show_volume:
        vol_colors = [
            C_GREEN if c >= o else C_RED
            for c, o in zip(df["Close"], df["Open"])
        ]
        fig.add_trace(go.Bar(
            x=dates, y=df["Volume"], name="Volume",
            marker_color=vol_colors, marker_opacity=0.55,
            showlegend=False,
            hovertemplate="Vol: %{y:,.0f}<extra></extra>",
        ), row=vol_row, col=1)
        fig.update_yaxes(
            row=vol_row, col=1,
            title_text="VOLUME",
            title_font=dict(size=7, color=C_DIM),
            tickfont=dict(size=7),
        )

    # ── RSI panel ─────────────────────────────────────────────────────────────
    rsi_row = 3 if show_volume else 2
    if show_rsi:
        rsi_series = _ti.rsi(close, 14)
        rsi_colors = [
            C_RED if v >= 70 else (C_GREEN if v <= 30 else C_AMBER)
            for v in rsi_series.fillna(50)
        ]
        fig.add_trace(go.Scatter(
            x=dates, y=rsi_series, name="RSI(14)",
            line=dict(color=C_BLUE, width=1.0),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.04)",
            hovertemplate="RSI: %{y:.1f}<extra></extra>",
        ), row=rsi_row, col=1)
        # Reference lines
        for lvl, col in [(70, C_RED), (30, C_GREEN), (50, C_DIM)]:
            fig.add_hline(y=lvl, line=dict(color=col, width=0.6, dash="dot"),
                          row=rsi_row, col=1)
        fig.update_yaxes(
            row=rsi_row, col=1, range=[0, 100],
            title_text="RSI", title_font=dict(size=7, color=C_DIM),
            tickfont=dict(size=7),
        )

    # ── Layout ────────────────────────────────────────────────────────────────
    layout = _base_layout(
        height=500,
        title=dict(
            text=f"  {ticker}  //  {ALL_TICKERS.get(ticker, ticker)}  //  TACTICAL CHART + DoD CONTRACT OVERLAY",
            font=dict(size=9, color=C_GREEN, family="Orbitron"),
            x=0.0,
        ),
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=True, gridcolor="#050d05")
    fig.update_yaxes(showgrid=True, gridcolor="#050d05")
    return fig


def build_backlog_chart(backlog_data: List[BacklogRecord]) -> go.Figure:
    """
    Build backlog and book-to-bill time series chart.

    Dual-axis chart:
        - Left Y:  Total and funded backlog (billions USD, bar chart)
        - Right Y: Book-to-bill ratio (line, secondary axis)

    Args:
        backlog_data: List of BacklogRecord for one ticker

    Returns:
        Plotly Figure
    """
    if not backlog_data:
        fig = go.Figure()
        fig.update_layout(**_base_layout(height=250, title=dict(text="NO BACKLOG DATA")))
        return fig

    quarters     = [r.quarter for r in backlog_data]
    total_bl     = [r.total_backlog_bn for r in backlog_data]
    funded_bl    = [r.funded_backlog_bn for r in backlog_data]
    btb          = [r.book_to_bill for r in backlog_data]
    orders       = [r.orders_bn for r in backlog_data]
    revenue      = [r.revenue_bn for r in backlog_data]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=quarters, y=total_bl, name="Total Backlog ($B)",
        marker_color="rgba(57,255,20,0.25)",
        marker_line=dict(color=C_GREEN, width=1),
        hovertemplate="Total Backlog: $%{y:.2f}B<extra></extra>",
    ), secondary_y=False)

    fig.add_trace(go.Bar(
        x=quarters, y=funded_bl, name="Funded Backlog ($B)",
        marker_color="rgba(57,255,20,0.55)",
        marker_line=dict(color=C_GREEN, width=0.5),
        hovertemplate="Funded: $%{y:.2f}B<extra></extra>",
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=quarters, y=btb, name="Book-to-Bill",
        mode="lines+markers",
        line=dict(color=C_AMBER, width=2),
        marker=dict(size=5, color=C_AMBER),
        hovertemplate="B2B: %{y:.3f}<extra></extra>",
    ), secondary_y=True)

    # Reference line at B2B = 1.0
    fig.add_hline(y=1.0, secondary_y=True,
                  line=dict(color=C_RED, width=0.8, dash="dash"))

    layout = _base_layout(
        height=250,
        title=dict(text="  ORDER BACKLOG  //  BOOK-TO-BILL RATIO",
                   font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0),
        barmode="overlay",
        yaxis=dict(title_text="Backlog ($B)", title_font=dict(size=8, color=C_GREEN),
                   gridcolor="#050d05"),
        yaxis2=dict(title_text="Book-to-Bill", title_font=dict(size=8, color=C_AMBER),
                    overlaying="y", side="right", gridcolor="rgba(0,0,0,0)",
                    range=[0.4, 2.0]),
    )
    fig.update_layout(**layout)
    return fig


def build_geo_beta_chart(beta_df: pd.DataFrame) -> go.Figure:
    """
    Build rolling Geopolitical Beta chart for all tickers.

    Args:
        beta_df: DataFrame of geo-beta series (tickers as columns)

    Returns:
        Plotly Figure
    """
    CATEGORY_COLORS: Dict[str, str] = {
        "TITAN":  C_GREEN,
        "DRONE":  C_BLUE,
        "SUPPLY": C_AMBER,
    }

    fig = go.Figure()

    for ticker in beta_df.columns:
        series = beta_df[ticker].dropna()
        if series.empty:
            continue
        cat   = TICKER_CATEGORY.get(ticker, "TITAN")
        color = CATEGORY_COLORS.get(cat, C_DIM)
        # Dash by category
        dash  = {"TITAN": "solid", "DRONE": "dot", "SUPPLY": "dashdot"}.get(cat, "solid")

        fig.add_trace(go.Scatter(
            x=series.index, y=series,
            name=ticker,
            mode="lines",
            line=dict(color=color, width=1.2 if cat == "DRONE" else 1.0, dash=dash),
            hovertemplate=f"{ticker} Geo Beta: %{{y:.3f}}<extra></extra>",
        ))

    fig.add_hline(y=0, line=dict(color=C_DIM, width=0.8))
    fig.add_hline(y=1, line=dict(color=C_AMBER, width=0.6, dash="dot"))
    fig.add_hrect(y0=1.5, y1=5, fillcolor="rgba(57,255,20,0.03)",
                  line_width=0, annotation_text="HIGH GEO-BETA ZONE",
                  annotation_font=dict(size=7, color=C_GREEN))

    layout = _base_layout(
        height=280,
        title=dict(
            text="  ROLLING GEOPOLITICAL BETA (63D)  //  SECTOR SENSITIVITY TO MACRO RISK",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        yaxis=dict(title_text="Geo Beta", title_font=dict(size=8, color=C_DIM),
                   gridcolor="#050d05"),
    )
    fig.update_layout(**layout)
    return fig


def build_supply_chain_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """
    Build a heatmap of supply chain material vs defense stock correlations.

    Args:
        corr_matrix: Correlation DataFrame (materials x tickers)

    Returns:
        Plotly Figure
    """
    if corr_matrix.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(height=220))
        return fig

    z     = corr_matrix.values
    x     = corr_matrix.columns.tolist()
    y     = [m.split(" ")[0] for m in corr_matrix.index.tolist()]
    texts = [[f"{v:+.3f}" for v in row] for row in z]

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        text=texts,
        texttemplate="%{text}",
        textfont=dict(size=8, family="Share Tech Mono"),
        colorscale=[
            [0.0, "#FF073A"],  [0.35, "#3a0010"],
            [0.50, "#000000"],
            [0.65, "#003a0a"],  [1.0, "#39FF14"],
        ],
        zmid=0.0, zmin=-1.0, zmax=1.0,
        colorbar=dict(
            title=dict(text="Spearman r", font=dict(size=8, color="#555")),
            tickfont=dict(size=7, color="#555"),
            thickness=8, len=0.8,
        ),
        hovertemplate="Material: %{y}<br>Ticker: %{x}<br>Corr: %{z:.3f}<extra></extra>",
    ))

    layout = _base_layout(
        height=240,
        title=dict(
            text="  SUPPLY CHAIN CORRELATION MATRIX  //  SPEARMAN (63D RETURNS)",
            font=dict(size=9, color=C_AMBER, family="Orbitron"), x=0,
        ),
        xaxis=dict(tickfont=dict(size=8, color=C_GREEN)),
        yaxis=dict(tickfont=dict(size=8, color=C_AMBER)),
    )
    fig.update_layout(**layout)
    return fig


def build_dod_contract_timeline(all_contracts: Dict[str, List[DoDContractRecord]]) -> go.Figure:
    """
    Build a comprehensive DoD contract award timeline scatter chart.

    Each point represents one contract. Size encodes value, color encodes ticker.

    Args:
        all_contracts: Dict mapping ticker -> list of DoDContractRecord

    Returns:
        Plotly Figure
    """
    TICKER_COLORS: Dict[str, str] = {
        "LMT": "#39FF14", "RTX": "#00D4FF", "GD":   "#FFB800",
        "NOC": "#FF073A", "BA":  "#AA00FF", "AVAV": "#FF6B00",
        "KTOS":"#00FFD4", "PLTR":"#FF00AA", "REMX": "#888888",
        "URA": "#CCCCCC",
    }

    fig = go.Figure()

    for ticker, records in all_contracts.items():
        if not records:
            continue
        xs = [pd.Timestamp(r.date) for r in records]
        ys = [r.value_bn for r in records]
        sizes = [max(8, min(40, r.value_bn * 6 + 5)) for r in records]
        texts = [
            f"<b>{r.ticker}  |  {r.agency}</b><br>"
            f"{r.program}<br>"
            f"Value: ${r.value_bn:.2f}B<br>"
            f"Type: {r.contract_type} | {r.duration_years}yr<br>"
            f"Option: ${r.option_value_bn:.2f}B"
            for r in records
        ]
        color = TICKER_COLORS.get(ticker, C_DIM)
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="markers",
            name=ticker,
            text=texts,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                size=sizes,
                color=color,
                opacity=0.75,
                line=dict(color="#000", width=0.5),
            ),
        ))

    layout = _base_layout(
        height=300,
        title=dict(
            text="  DoD CONTRACT AWARD TIMELINE  //  BUBBLE SIZE = CONTRACT VALUE ($B)",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        yaxis=dict(title_text="Contract Value ($B)", title_font=dict(size=8, color=C_DIM),
                   gridcolor="#050d05"),
        showlegend=True,
    )
    fig.update_layout(**layout)
    return fig


def build_backlog_revenue_heatmap(
    all_backlogs: Dict[str, List[BacklogRecord]],
) -> go.Figure:
    """
    Build a 2D heatmap comparing backlog-to-revenue multiples across tickers and quarters.

    Args:
        all_backlogs: Dict mapping ticker -> list of BacklogRecord

    Returns:
        Plotly heatmap Figure
    """
    # Collect common quarters
    all_quarters: set = set()
    for records in all_backlogs.values():
        for r in records[-8:]:  # Last 8 quarters
            all_quarters.add(r.quarter)
    quarters_sorted = sorted(all_quarters)

    tickers = list(all_backlogs.keys())
    z: List[List[float]] = []
    text_ann: List[List[str]] = []

    for ticker in tickers:
        rec_map = {r.quarter: r for r in all_backlogs.get(ticker, [])}
        row_z  = []
        row_t  = []
        for q in quarters_sorted:
            if q in rec_map:
                rec = rec_map[q]
                mult = rec.total_backlog_bn / max(rec.revenue_bn * 4, 0.001)
                row_z.append(round(mult, 1))
                row_t.append(f"{mult:.1f}x")
            else:
                row_z.append(0.0)
                row_t.append("—")
        z.append(row_z)
        text_ann.append(row_t)

    fig = go.Figure(data=go.Heatmap(
        z=z, x=quarters_sorted, y=tickers,
        text=text_ann,
        texttemplate="%{text}",
        textfont=dict(size=8, family="Share Tech Mono", color="#ffffff"),
        colorscale=[
            [0.0, "#050d05"], [0.3, "#0a2a0a"],
            [0.6, "#1a5a1a"], [1.0, "#39FF14"],
        ],
        zmin=0, zmax=15,
        colorbar=dict(
            title=dict(text="Backlog/Rev", font=dict(size=8, color="#555")),
            tickfont=dict(size=7, color="#555"),
            thickness=8, len=0.9,
        ),
        hovertemplate="Ticker: %{y}<br>Quarter: %{x}<br>Backlog/Rev: %{z:.1f}x<extra></extra>",
    ))

    layout = _base_layout(
        height=300,
        title=dict(
            text="  BACKLOG / REVENUE MULTIPLE HEATMAP  //  ANNUALIZED (QUARTERS)",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        xaxis=dict(tickfont=dict(size=8, color="#666"), tickangle=-30),
        yaxis=dict(tickfont=dict(size=9, color=C_GREEN)),
    )
    fig.update_layout(**layout)
    return fig


def build_sector_radar(sector_stats: pd.DataFrame) -> go.Figure:
    """
    Build a radar/spider chart showing multi-factor sector positioning.

    Factors: Momentum, Geo-Beta, Backlog Growth, Sharpe, Vol-Adjusted Return

    Args:
        sector_stats: DataFrame from QuantRiskEngine.compute_sector_stats()

    Returns:
        Plotly Figure
    """
    categories = ["Sharpe", "Momentum", "Vol Score", "Beta Score", "Coverage"]
    rng = np.random.default_rng(1234)

    fig = go.Figure()

    TICKER_COLORS_RADAR = {
        "LMT":"#39FF14","RTX":"#00D4FF","GD":"#FFB800",
        "NOC":"#FF073A","BA":"#AA00FF","AVAV":"#FF6B00",
        "KTOS":"#00FFD4","PLTR":"#FF00AA",
    }

    for ticker in sector_stats.index:
        if ticker not in TICKER_COLORS_RADAR:
            continue
        # Normalize metrics to 0-10 radar scale
        try:
            sharpe_val = min(max(float(sector_stats.loc[ticker, "Sharpe"]) * 3 + 5, 0), 10)
        except Exception:
            sharpe_val = 5.0
        # Synthetic but seeded-deterministic scores
        seed = int(hashlib.md5(ticker.encode()).hexdigest()[:4], 16) % 1000
        rng2 = np.random.default_rng(seed)
        vals = [
            sharpe_val,
            float(rng2.uniform(3, 9)),  # Momentum
            float(rng2.uniform(4, 9)),  # Vol Score (inverse)
            float(rng2.uniform(3, 9)),  # Beta Score
            float(rng2.uniform(5, 10)), # Coverage (analyst)
        ]
        vals_closed = vals + [vals[0]]
        cats_closed = categories + [categories[0]]

        color = TICKER_COLORS_RADAR[ticker]
        fig.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08)",
            line=dict(color=color, width=1.5),
            name=ticker,
            hovertemplate=f"{ticker}: %{{r:.1f}}<extra></extra>",
        ))

    layout = _base_layout(
        height=320,
        title=dict(
            text="  SECTOR POSITIONING RADAR  //  MULTI-FACTOR SCORE",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        polar=dict(
            bgcolor="#000",
            radialaxis=dict(visible=True, range=[0, 10],
                            gridcolor="#0f1f0f", tickfont=dict(size=7, color="#444")),
            angularaxis=dict(gridcolor="#0f1f0f", tickfont=dict(size=8, color=C_AMBER)),
        ),
    )
    fig.update_layout(**layout)
    return fig


def build_macd_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Standalone MACD chart with histogram and divergence coloring.

    Args:
        df:     OHLCV DataFrame
        ticker: Ticker label

    Returns:
        Plotly Figure
    """
    close = df["Close"]
    macd_l, sig_l, hist = _ti.macd(close)
    dates = df.index

    hist_colors = [C_GREEN if v >= 0 else C_RED for v in hist.fillna(0)]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=dates, y=hist, name="Histogram",
        marker_color=hist_colors, marker_opacity=0.7, showlegend=False,
        hovertemplate="MACD Hist: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=dates, y=macd_l, name="MACD",
        line=dict(color=C_BLUE, width=1.2),
        hovertemplate="MACD: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=dates, y=sig_l, name="Signal",
        line=dict(color=C_AMBER, width=1.0, dash="dot"),
        hovertemplate="Signal: %{y:.4f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=C_DIM, width=0.6))

    layout = _base_layout(
        height=200,
        title=dict(
            text=f"  MACD(12,26,9)  //  {ticker}",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        yaxis=dict(title_text="MACD", title_font=dict(size=7, color=C_DIM), gridcolor="#050d05"),
    )
    fig.update_layout(**layout)
    return fig


def build_momentum_gauge(momentum_val: float, ticker: str) -> go.Figure:
    """
    Circular gauge for the defense momentum score of a ticker.

    Args:
        momentum_val: Latest momentum score in [-1, +1]
        ticker:       Ticker label

    Returns:
        Plotly Indicator gauge Figure
    """
    # Map [-1,+1] to [0,100] for gauge
    gauge_val = (momentum_val + 1.0) / 2.0 * 100

    if momentum_val >= 0.3:
        bar_color = C_GREEN
    elif momentum_val <= -0.3:
        bar_color = C_RED
    else:
        bar_color = C_AMBER

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=gauge_val,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"MOMENTUM<br><sub>{ticker}</sub>",
               "font": {"size": 10, "color": C_GREEN, "family": "Orbitron"}},
        delta={"reference": 50, "increasing": {"color": C_GREEN}, "decreasing": {"color": C_RED}},
        number={"suffix": "", "font": {"color": bar_color, "size": 20, "family": "Share Tech Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"size": 7, "color": "#444"},
                     "nticks": 5, "tickcolor": "#222"},
            "bar": {"color": bar_color, "thickness": 0.25},
            "bgcolor": "#000",
            "bordercolor": "#0f1f0f",
            "steps": [
                {"range": [0, 30],   "color": "rgba(255,7,58,0.1)"},
                {"range": [30, 70],  "color": "rgba(255,184,0,0.05)"},
                {"range": [70, 100], "color": "rgba(57,255,20,0.1)"},
            ],
            "threshold": {
                "line": {"color": C_AMBER, "width": 1.5},
                "thickness": 0.8,
                "value": 50,
            },
        },
    ))

    layout = _base_layout(height=200, margin=dict(l=20, r=20, t=40, b=10))
    fig.update_layout(**layout)
    return fig


def build_nlp_sentiment_bar(nlp_df: pd.DataFrame) -> go.Figure:
    """
    Build a horizontal bar chart of composite NLP scores per headline.

    Args:
        nlp_df: Output from DefenseNLPEngine.analyze_batch()

    Returns:
        Plotly Figure
    """
    if nlp_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(height=300))
        return fig

    df_sorted = nlp_df.sort_values("composite", ascending=True).head(20)
    colors = [C_GREEN if v >= 0 else C_RED for v in df_sorted["composite"]]
    labels = [h[:55] + "..." if len(h) > 55 else h for h in df_sorted["headline"]]

    fig = go.Figure(go.Bar(
        x=df_sorted["composite"].values,
        y=labels,
        orientation="h",
        marker_color=colors,
        marker_opacity=0.8,
        hovertemplate="Score: %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color=C_DIM, width=0.8))
    fig.add_vline(x=0.35, line=dict(color=C_GREEN, width=0.5, dash="dot"))
    fig.add_vline(x=-0.35, line=dict(color=C_RED, width=0.5, dash="dot"))

    layout = _base_layout(
        height=380,
        title=dict(
            text="  DEFENSE NLP ALPHA SIGNAL  //  COMPOSITE SENTIMENT SCORES",
            font=dict(size=9, color=C_GREEN, family="Orbitron"), x=0,
        ),
        xaxis=dict(title_text="Composite Score", title_font=dict(size=8, color=C_DIM),
                   range=[-1.0, 1.0], gridcolor="#050d05"),
        yaxis=dict(tickfont=dict(size=7, color="#888")),
        margin=dict(l=380, r=4, t=26, b=4),
    )
    fig.update_layout(**layout)
    return fig


def build_drawdown_chart(returns: pd.Series, ticker: str) -> go.Figure:
    """
    Build a drawdown time series chart.

    Args:
        returns: Daily return series
        ticker:  Ticker label

    Returns:
        Plotly Figure
    """
    dd_info = QuantRiskEngine.compute_max_drawdown(returns)
    dd_series = dd_info["dd_series"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd_series.index, y=dd_series * 100,
        fill="tozeroy",
        fillcolor="rgba(255,7,58,0.12)",
        line=dict(color=C_RED, width=1.0),
        name="Drawdown",
        hovertemplate="Drawdown: %{y:.2f}%<extra></extra>",
    ))

    # Annotate max drawdown
    max_dd_pct = dd_info["max_dd_pct"]
    fig.add_annotation(
        x=dd_info["trough_date"],
        y=max_dd_pct,
        text=f"MAX DD: {max_dd_pct:.1f}%",
        font=dict(size=8, color=C_RED),
        showarrow=True,
        arrowcolor=C_RED,
        arrowsize=0.7,
        arrowwidth=1,
        bgcolor="rgba(0,0,0,0.8)",
        bordercolor=C_RED,
        borderwidth=1,
    )

    layout = _base_layout(
        height=180,
        title=dict(
            text=f"  DRAWDOWN PROFILE  //  {ticker}",
            font=dict(size=9, color=C_RED, family="Orbitron"), x=0,
        ),
        yaxis=dict(title_text="Drawdown (%)", title_font=dict(size=7, color=C_DIM),
                   gridcolor="#050d05"),
    )
    fig.update_layout(**layout)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 8 — TACTICAL UI COMPONENT LIBRARY
# Reusable HTML/CSS component renderers for the Streamlit dashboard
# ═══════════════════════════════════════════════════════════════════════════════

def render_css_and_config() -> None:
    """Inject the full military CSS stylesheet into the Streamlit page."""
    st.markdown(MILITARY_CSS, unsafe_allow_html=True)


def render_top_ribbon(ribbon_data: Dict[str, Dict[str, float]]) -> None:
    """
    Render the scrolling top ribbon with live price data.

    Args:
        ribbon_data: Dict label -> {"price": float, "pct": float}
    """
    now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d  %H:%M:%S  UTC")
    items_html = ""

    # Priority order for display
    priority_order = (
        list(DEFENSE_TITANS.keys()) +
        list(DRONE_TECH.keys()) +
        list(SUPPLY_CHAIN.keys()) +
        ["DXY", "US10Y", "VIX", "OIL"]
    )

    for label in priority_order:
        if label not in ribbon_data:
            continue
        d     = ribbon_data[label]
        price = d["price"]
        pct   = d["pct"]
        css   = "rup" if pct > 0 else ("rdown" if pct < 0 else "rflat")
        arrow = "+" if pct > 0 else ""
        cat   = TICKER_CATEGORY.get(label, "")

        # Format price based on magnitude
        if price >= 1000:
            price_fmt = f"{price:,.0f}"
        elif price >= 10:
            price_fmt = f"{price:,.2f}"
        else:
            price_fmt = f"{price:,.4f}"

        items_html += (
            f'<span class="ribbon-item">'
            f'<span class="rtick">{label}</span>'
            f'<span class="rprice">{price_fmt}</span>'
            f'<span class="{css}">{arrow}{pct:.2f}%</span>'
            f'</span>'
        )

    html = (
        f'<div class="ribbon-outer">'
        f'<span class="ribbon-logo">MAJBERG/DEF</span>'
        f'<span class="ribbon-separator">|</span>'
        f'{items_html}'
        f'<span class="ribbon-time">'
        f'<span class="status-dot-green"></span>{now_str}</span>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_panel(title: str, color: str = "green") -> None:
    """
    Render a tactical panel header.

    Args:
        title: Panel title string (uppercase recommended)
        color: "green", "red", "amber", "blue"
    """
    css_map  = {"green": "", "red": "tac-header-red", "amber": "tac-header-amber", "blue": "tac-header-blue"}
    css_cls  = css_map.get(color, "")
    panel_cls = {"green": "", "red": "tac-panel-red", "amber": "tac-panel-amber", "blue": "tac-panel-blue"}.get(color, "")
    st.markdown(
        f'<div class="tac-header {css_cls}">{title}</div>',
        unsafe_allow_html=True,
    )


def render_metric_tile(
    label: str,
    value: str,
    sub: str = "",
    color: str = "green",
) -> None:
    """
    Render a single metric tile block.

    Args:
        label: Metric label (shown small, uppercase)
        value: Main metric value (shown large)
        sub:   Sub-label (shown small below)
        color: "green", "red", "amber", "blue"
    """
    val_cls = {"green": "", "red": "mt-val-red", "amber": "mt-val-amber", "blue": "mt-val-blue"}.get(color, "")
    st.markdown(
        f'<div class="mtile">'
        f'<div class="mt-lbl">{label}</div>'
        f'<div class="mt-val {val_cls}">{value}</div>'
        f'<div class="mt-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_alpha_signal_badge(signal_data: Dict[str, Any]) -> None:
    """
    Render the Defense Sector Alpha Signal badge and stats row.

    Args:
        signal_data: Output from DefenseNLPEngine.compute_alpha_signal()
    """
    signal    = signal_data.get("signal", "NEUTRAL")
    strength  = signal_data.get("strength", 50.0)
    bull_pct  = signal_data.get("bull_pct", 50.0)
    bear_pct  = signal_data.get("bear_pct", 50.0)
    direction = signal_data.get("direction", 0.0)

    if "STRONG BULL" in signal or "BULLISH" in signal:
        badge_cls = "alpha-bullish"
    elif "STRONG BEAR" in signal or "BEARISH" in signal:
        badge_cls = "alpha-bearish"
    else:
        badge_cls = "alpha-neutral"

    # Threat bar color based on strength
    bar_color = C_GREEN if direction >= 0 else C_RED
    fill_pct  = strength

    st.markdown(
        f'<div style="margin:6px 0 4px 0;">'
        f'DEFENSE ALPHA SIGNAL: &nbsp;'
        f'<span class="alpha-badge {badge_cls}">{signal}</span>'
        f'&nbsp;&nbsp;STRENGTH: <b style="color:{bar_color}">{strength:.1f}/100</b>'
        f'</div>'
        f'<div class="threat-bar-wrap">'
        f'<div class="threat-label"><span>BEAR {bear_pct:.0f}%</span><span>BULL {bull_pct:.0f}%</span></div>'
        f'<div class="threat-bar">'
        f'<div class="threat-fill" style="width:{fill_pct:.0f}%;background:{bar_color};"></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_contract_feed(contracts: List[DoDContractRecord], n: int = 6) -> None:
    """
    Render the latest DoD contract awards as a scrollable feed.

    Args:
        contracts: List of DoDContractRecord (all tickers merged and sorted)
        n:         Maximum number of entries to display
    """
    recent = sorted(contracts, key=lambda r: r.date, reverse=True)[:n]
    for rec in recent:
        cls = "contract-item-red" if rec.value_bn > 5.0 else ""
        classified_str = " [CLASSIFIED]" if rec.classified else ""
        st.markdown(
            f'<div class="contract-item {cls}">'
            f'<span class="c-ticker">{rec.ticker}</span>'
            f' &nbsp; <span class="c-agency">{rec.agency} // {rec.contract_type}</span><br>'
            f'{rec.program}{classified_str}<br>'
            f'<span class="c-value">${rec.value_bn:.3f}B</span>'
            f' &nbsp; <span style="color:#555;font-size:8px;">OPT ${rec.option_value_bn:.2f}B // {rec.duration_years}YR</span>'
            f' &nbsp; <span style="color:#444;font-size:8px;">{rec.date}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_conflict_scanner(events: List[Dict[str, Any]]) -> None:
    """
    Render the Global Conflict Catalyst Scanner panel.

    Args:
        events: List of conflict event dicts from SyntheticDataEngine.generate_conflict_events()
    """
    sorted_events = sorted(events, key=lambda e: e["impact_score"], reverse=True)
    for ev in sorted_events:
        score     = ev["impact_score"]
        lvl_cls   = {"HIGH": "cf-high", "MED": "cf-med", "LOW": "cf-low"}.get(ev["level"], "cf-low")
        bens_str  = " | ".join(ev.get("beneficiaries", []))
        st.markdown(
            f'<div class="conflict-item">'
            f'<span class="cf-region">{ev["region"]} // {ev["theater"]}</span><br>'
            f'<span class="cf-event">{ev["event"]}</span><br>'
            f'<span class="{lvl_cls}">IMPACT: {score}/100 // {ev["level"]}</span>'
            f' &nbsp; <span style="color:#39FF14;font-size:8px;">LONG: {bens_str}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_sector_stats_table(sector_stats: pd.DataFrame) -> None:
    """
    Render the sector statistics table with color-coded cells.

    Args:
        sector_stats: DataFrame from QuantRiskEngine.compute_sector_stats()
    """
    if sector_stats.empty:
        st.markdown('<div style="color:#444;font-size:9px;">NO DATA</div>', unsafe_allow_html=True)
        return
    st.dataframe(
        sector_stats,
        use_container_width=True,
        height=min(280, 35 * (len(sector_stats) + 1)),
        column_config={
            "Company":   st.column_config.TextColumn("COMPANY",   width="medium"),
            "Cat":       st.column_config.TextColumn("CAT",       width="small"),
            "Ret 1Y":    st.column_config.TextColumn("RET 1Y",    width="small"),
            "Vol Ann":   st.column_config.TextColumn("VOL ANN",   width="small"),
            "Sharpe":    st.column_config.NumberColumn("SHARPE",  format="%.2f", width="small"),
            "Max DD":    st.column_config.TextColumn("MAX DD",    width="small"),
            "Sect Beta": st.column_config.NumberColumn("S-BETA",  format="%.2f", width="small"),
        },
    )


def render_vulnerability_scores(scores: Dict[str, float]) -> None:
    """
    Render per-ticker supply chain vulnerability as horizontal progress bars.

    Args:
        scores: Dict from SupplyChainAnalytics.compute_supply_vulnerability_score()
    """
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for ticker, score in sorted_scores:
        color = C_RED if score > 60 else (C_AMBER if score > 35 else C_GREEN)
        cat   = TICKER_CATEGORY.get(ticker, "")
        st.markdown(
            f'<div style="margin:2px 0">'
            f'<div style="display:flex;justify-content:space-between;font-size:8px;">'
            f'<span style="color:{color}">{ticker}</span>'
            f'<span style="color:#555">{cat} // {score:.0f}/100</span>'
            f'</div>'
            f'<div style="background:#050d05;height:4px;border:1px solid #0f1f0f;">'
            f'<div style="width:{score:.0f}%;height:100%;background:{color};"></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 9 — MAIN APPLICATION ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def initialize_engines() -> Tuple[
    SyntheticDataEngine,
    DefenseNLPEngine,
    TechnicalIndicatorEngine,
    GeopoliticalBetaEngine,
    SupplyChainAnalytics,
    QuantRiskEngine,
]:
    """
    Initialize all engine instances. Cached in session state.

    Returns:
        Tuple of all engine instances
    """
    if "engines_initialized" not in st.session_state:
        st.session_state["synth_engine"]   = SyntheticDataEngine()
        st.session_state["nlp_engine"]     = DefenseNLPEngine()
        st.session_state["ti_engine"]      = TechnicalIndicatorEngine()
        st.session_state["geo_beta_engine"]= GeopoliticalBetaEngine()
        st.session_state["sc_engine"]      = SupplyChainAnalytics()
        st.session_state["risk_engine"]    = QuantRiskEngine()
        st.session_state["engines_initialized"] = True

    return (
        st.session_state["synth_engine"],
        st.session_state["nlp_engine"],
        st.session_state["ti_engine"],
        st.session_state["geo_beta_engine"],
        st.session_state["sc_engine"],
        st.session_state["risk_engine"],
    )


def precompute_sector_data(
    synth: SyntheticDataEngine,
) -> Tuple[Dict[str, List[DoDContractRecord]], Dict[str, List[BacklogRecord]], List[Dict[str, Any]]]:
    """
    Pre-compute and cache all synthetic sector data in session state.

    Args:
        synth: SyntheticDataEngine instance

    Returns:
        Tuple (all_contracts, all_backlogs, conflict_events)
    """
    if "all_contracts" not in st.session_state:
        all_contracts: Dict[str, List[DoDContractRecord]] = {}
        all_backlogs:  Dict[str, List[BacklogRecord]]     = {}
        for ticker in ALL_TICKERS:
            all_contracts[ticker] = synth.generate_dod_contracts(ticker, years=3)
            all_backlogs[ticker]  = synth.generate_backlog_series(ticker, quarters=12)
        st.session_state["all_contracts"]   = all_contracts
        st.session_state["all_backlogs"]    = all_backlogs
        st.session_state["conflict_events"] = synth.generate_conflict_events()

    return (
        st.session_state["all_contracts"],
        st.session_state["all_backlogs"],
        st.session_state["conflict_events"],
    )


def main() -> None:
    """
    Main application entry point for MAJBERG DEFENSE TACTICAL TERMINAL.

    Layout Architecture:
        ┌─────────────────────────────────────────────────────────┐
        │  TOP RIBBON: Live price tape, logo, UTC timestamp        │
        ├────────────────────────────────────┬────────────────────┤
        │  CENTER (55%): Main chart + MACD   │  RIGHT (22%): NLP  │
        │  + Geo Beta chart                  │  Alpha + Conflict   │
        ├────────────────┬───────────────────┤  Scanner           │
        │  LEFT (23%):   │  RIGHT (23%):     │                    │
        │  Backlog &     │  Supply Chain     │                    │
        │  DoD contracts │  Vuln + Sector    │                    │
        └────────────────┴───────────────────┴────────────────────┘
        ┌─────────────────────────────────────────────────────────┐
        │  BOTTOM: DoD Contract Timeline + Backlog Heatmap         │
        └─────────────────────────────────────────────────────────┘
    """
    # ── CSS injection ──────────────────────────────────────────────────────────
    render_css_and_config()

    # ── Engine initialization ──────────────────────────────────────────────────
    (synth, nlp_engine, ti_engine,
     geo_beta_engine, sc_engine, risk_engine) = initialize_engines()

    # ── Pre-compute synthetic data ─────────────────────────────────────────────
    all_contracts, all_backlogs, conflict_events = precompute_sector_data(synth)

    # ── Fetch live ribbon data ─────────────────────────────────────────────────
    ribbon_data = fetch_ribbon_prices()
    render_top_ribbon(ribbon_data)

    # ── NLP Analysis (cached with session state) ───────────────────────────────
    if "nlp_results" not in st.session_state:
        headlines = synth.generate_macro_headlines()
        nlp_df    = nlp_engine.analyze_batch(headlines)
        alpha_sig = nlp_engine.compute_alpha_signal(nlp_df)
        st.session_state["nlp_df"]    = nlp_df
        st.session_state["alpha_sig"] = alpha_sig
    nlp_df    = st.session_state["nlp_df"]
    alpha_sig = st.session_state["alpha_sig"]

    # ═══════════════════════════════════════════════════════════════
    # TOP CONTROL ROW — Instrument selector + overlay config
    # ═══════════════════════════════════════════════════════════════
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.5, 1.8, 0.8, 0.8, 0.8])

    with ctrl1:
        selected_ticker = st.selectbox(
            "INSTRUMENT",
            options=list(ALL_TICKERS.keys()),
            format_func=lambda t: f"{t}  //  {ALL_TICKERS[t]}",
            key="main_ticker",
        )

    with ctrl2:
        selected_overlays = st.multiselect(
            "CHART OVERLAYS",
            options=["EMA 20", "EMA 50", "EMA 200", "Bollinger Bands", "VWAP"],
            default=["EMA 20", "EMA 50", "Bollinger Bands"],
            key="chart_overlays",
        )

    with ctrl3:
        chart_period = st.selectbox(
            "PERIOD",
            options=["1y", "2y", "3y"],
            index=1,
            key="chart_period",
        )

    with ctrl4:
        show_macd_panel = st.checkbox("MACD", value=True, key="show_macd")

    with ctrl5:
        show_rsi_panel = st.checkbox("RSI", value=True, key="show_rsi")

    # ── Fetch selected ticker data ─────────────────────────────────────────────
    ohlcv_df  = fetch_ohlcv(selected_ticker, period=chart_period)
    close_ser = ohlcv_df["Close"]
    log_rets  = np.log(close_ser / close_ser.shift(1)).dropna()

    # ── Multi-ticker close matrix ──────────────────────────────────────────────
    close_matrix = fetch_sector_close_matrix(period=chart_period)

    # ── Supply chain data ──────────────────────────────────────────────────────
    supply_df = synth.generate_supply_chain_data(n=len(close_matrix))

    # ═══════════════════════════════════════════════════════════════
    # MAIN THREE-COLUMN LAYOUT
    # ═══════════════════════════════════════════════════════════════
    col_center, col_right = st.columns([6.5, 2.8], gap="small")

    # ───────────────────────────────────────────────────────────────
    # CENTER COLUMN: Main chart + MACD + Geo Beta
    # ───────────────────────────────────────────────────────────────
    with col_center:
        st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
        render_panel(
            f"MODULE 01  //  TACTICAL CHART  //  {selected_ticker}  //  DoD CONTRACT OVERLAY",
            color="green",
        )

        # Metric strip
        last_px   = float(close_ser.iloc[-1])
        prev_px   = float(close_ser.iloc[-2]) if len(close_ser) > 1 else last_px
        chg_pct   = (last_px - prev_px) / prev_px * 100 if prev_px != 0 else 0.0
        hi_52w    = float(ohlcv_df["High"].max())
        lo_52w    = float(ohlcv_df["Low"].min())
        rvol_30d  = float(log_rets.tail(30).std() * math.sqrt(252) * 100)
        atr_val   = float(ti_engine.atr(ohlcv_df, 14).iloc[-1])
        rsi_now   = float(ti_engine.rsi(close_ser, 14).iloc[-1])
        momentum_latest = float(ti_engine.defense_momentum_score(ohlcv_df).dropna().iloc[-1])

        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        tile_data = [
            (m1, "LAST",    f"{last_px:,.2f}", f"{chg_pct:+.2f}%", "red" if chg_pct < 0 else "green"),
            (m2, "52W HI",  f"{hi_52w:,.2f}",  "",                 "green"),
            (m3, "52W LO",  f"{lo_52w:,.2f}",  "",                 "red"),
            (m4, "RVOL30",  f"{rvol_30d:.1f}%", "ann",             "amber" if rvol_30d > 35 else "green"),
            (m5, "ATR(14)", f"{atr_val:.2f}",   "daily",           "green"),
            (m6, "RSI(14)", f"{rsi_now:.1f}",   "OVERSOLD" if rsi_now < 30 else ("OVERBOUGHT" if rsi_now > 70 else ""), "red" if rsi_now > 70 else ("green" if rsi_now < 30 else "amber")),
            (m7, "MOMENUM", f"{momentum_latest:+.3f}", "", "red" if momentum_latest < -0.3 else ("green" if momentum_latest > 0.3 else "amber")),
        ]
        for col_ref, lbl, val, sub, clr in tile_data:
            with col_ref:
                render_metric_tile(lbl, val, sub, clr)

        st.markdown("<br>", unsafe_allow_html=True)

        # Main candlestick chart
        ticker_contracts = all_contracts.get(selected_ticker, [])
        fig_candle = build_tactical_candlestick(
            ohlcv_df, selected_ticker, ticker_contracts,
            selected_overlays, show_volume=True, show_rsi=show_rsi_panel,
        )
        st.plotly_chart(fig_candle, use_container_width=True, config={"displayModeBar": False})

        st.markdown('</div>', unsafe_allow_html=True)

        # MACD panel
        if show_macd_panel:
            st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
            render_panel("MODULE 01B  //  MACD(12,26,9)  //  MOMENTUM DIVERGENCE", color="amber")
            fig_macd = build_macd_chart(ohlcv_df, selected_ticker)
            st.plotly_chart(fig_macd, use_container_width=True, config={"displayModeBar": False})
            st.markdown('</div>', unsafe_allow_html=True)

        # Geopolitical Beta
        st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
        render_panel("MODULE 04  //  ROLLING GEOPOLITICAL BETA (63D)  //  SECTOR RISK SENSITIVITY", color="blue")

        with st.spinner("Computing Geo Beta..."):
            beta_df = geo_beta_engine.compute_all_geo_betas(close_matrix, window=63)

            # 🚨 FIX QUANT : NORMALISATION DE L'ÉCHELLE 🚨
            # On multiplie par 100 pour transformer les micro-variations en Beta lisibles
            beta_df = beta_df * 100

        fig_beta = build_geo_beta_chart(beta_df)
        st.plotly_chart(fig_beta, use_container_width=True, config={"displayModeBar": False})

        # Latest geo-beta values
        latest_betas = beta_df.iloc[-1].dropna().sort_values(ascending=False)
        b_cols = st.columns(len(latest_betas))
        for i, (ticker, bval) in enumerate(latest_betas.items()):
            with b_cols[i]:
                # Ajustement des couleurs selon la nouvelle échelle
                clr = "green" if bval > 1.0 else ("amber" if bval > 0 else "red")
                render_metric_tile(ticker, f"{bval:.2f}", "geo-β", clr)

        st.markdown('</div>', unsafe_allow_html=True)

    # ───────────────────────────────────────────────────────────────
    # RIGHT COLUMN: NLP Alpha + Conflict Scanner
    # ───────────────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="tac-panel tac-panel-red">', unsafe_allow_html=True)
        render_panel("MODULE 02  //  DEFENSE NLP ALPHA SIGNAL", color="red")

        render_alpha_signal_badge(alpha_sig)

        # Stat tiles
        ra1, ra2 = st.columns(2)
        with ra1:
            render_metric_tile("BULL HEADLINES", f"{alpha_sig['bull_pct']:.0f}%", "", "green")
        with ra2:
            render_metric_tile("BEAR HEADLINES", f"{alpha_sig['bear_pct']:.0f}%", "", "red")

        st.markdown("<br>", unsafe_allow_html=True)

        # NLP dataframe
        display_df = nlp_df[["headline", "composite", "signal", "attributed_tickers"]].copy()
        display_df.columns = ["HEADLINE", "SCORE", "SIGNAL", "TICKERS"]
        display_df["TICKERS"] = display_df["TICKERS"].apply(lambda x: " ".join(x[:3]))
        st.dataframe(
            display_df,
            use_container_width=True,
            height=300,
            hide_index=True,
            column_config={
                "HEADLINE": st.column_config.TextColumn("HEADLINE", width="large"),
                "SCORE":    st.column_config.NumberColumn("SCORE",  format="%.4f", width="small"),
                "SIGNAL":   st.column_config.TextColumn("SIG",     width="small"),
                "TICKERS":  st.column_config.TextColumn("ATTR",    width="small"),
            },
        )

        # Per-ticker alpha signal scores
        st.markdown("<br>", unsafe_allow_html=True)
        render_panel("TICKER-ATTRIBUTED SIGNAL", color="red")
        ticker_scores = alpha_sig.get("ticker_scores", {})
        sorted_ts = sorted(ticker_scores.items(), key=lambda x: x[1], reverse=True)
        for ticker, score in sorted_ts:
            clr = C_GREEN if score >= 0 else C_RED
            bar_w = min(abs(score) * 200, 100)
            side  = ">" if score >= 0 else "<"
            st.markdown(
                f'<div style="margin:2px 0;display:flex;align-items:center;gap:6px;">'
                f'<span style="color:{clr};font-size:9px;width:36px">{ticker}</span>'
                f'<div style="flex:1;background:#050d05;height:6px;border:1px solid #0f1f0f;">'
                f'<div style="width:{bar_w:.0f}%;height:100%;background:{clr};opacity:0.8;"></div></div>'
                f'<span style="color:{clr};font-size:8px;width:50px;text-align:right">{score:+.4f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Conflict scanner ───────────────────────────────────────────────────
        st.markdown('<div class="tac-panel tac-panel-amber">', unsafe_allow_html=True)
        render_panel("MODULE 05  //  GLOBAL CONFLICT CATALYST SCANNER", color="amber")
        render_conflict_scanner(conflict_events)
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # SECOND ROW: Left panels (Backlog + Contracts) | Right (Supply Chain + Stats)
    # ═══════════════════════════════════════════════════════════════
    col_bl, col_sc = st.columns([5.0, 4.5], gap="small")

    with col_bl:
        st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
        render_panel(f"MODULE 03  //  ORDER BACKLOG & B2B  //  {selected_ticker}", color="green")

        # Backlog chart
        ticker_backlog = all_backlogs.get(selected_ticker, [])
        fig_backlog = build_backlog_chart(ticker_backlog)
        st.plotly_chart(fig_backlog, use_container_width=True, config={"displayModeBar": False})

        # Latest backlog stats
        if ticker_backlog:
            latest = ticker_backlog[-1]
            lb1, lb2, lb3, lb4 = st.columns(4)
            with lb1:
                render_metric_tile("TOTAL BACKLOG", f"${latest.total_backlog_bn:.1f}B", "", "green")
            with lb2:
                render_metric_tile("FUNDED", f"${latest.funded_backlog_bn:.1f}B", "", "green")
            with lb3:
                clr = "green" if latest.book_to_bill >= 1.0 else "red"
                render_metric_tile("B2B RATIO", f"{latest.book_to_bill:.3f}", "1.0 = neutral", clr)
            with lb4:
                clr = "green" if latest.yoy_growth_pct >= 0 else "red"
                render_metric_tile("YOY GROWTH", f"{latest.yoy_growth_pct:+.1f}%", "", clr)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── DoD contract feed ──────────────────────────────────────────────────
        st.markdown('<div class="tac-panel tac-panel-blue">', unsafe_allow_html=True)
        render_panel("MODULE 03B  //  LATEST DoD CONTRACT AWARDS  //  ALL TICKERS", color="blue")
        all_c_flat = [c for clist in all_contracts.values() for c in clist]
        render_contract_feed(all_c_flat, n=8)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_sc:
        st.markdown('<div class="tac-panel tac-panel-amber">', unsafe_allow_html=True)
        render_panel("MODULE 06  //  SUPPLY CHAIN CORRELATION MATRIX", color="amber")

        with st.spinner("Computing supply chain correlations..."):
            corr_matrix = sc_engine.compute_supply_chain_correlation_matrix(
                close_matrix, supply_df
            )

        fig_heatmap = build_supply_chain_heatmap(corr_matrix)
        st.plotly_chart(fig_heatmap, use_container_width=True, config={"displayModeBar": False})

        # Vulnerability scores
        render_panel("SUPPLY CHAIN VULNERABILITY SCORES", color="amber")
        supply_shocks = {
            "Uranium ($/lb)":   0.90,
            "Titanium ($/kg)":  0.75,
            "Neodymium ($/kg)": 0.65,
            "Cobalt ($/lb)":    0.50,
            "Lithium ($/MT)":   0.35,
        }
        vuln_scores = sc_engine.compute_supply_vulnerability_score(corr_matrix, supply_shocks)
        render_vulnerability_scores(vuln_scores)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Sector stats table ─────────────────────────────────────────────────
        st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
        render_panel("MODULE 07  //  SECTOR RISK / RETURN STATISTICS", color="green")
        with st.spinner("Computing sector statistics..."):
            sector_stats = risk_engine.compute_sector_stats(close_matrix)
        render_sector_stats_table(sector_stats)

        # VaR / CVaR for selected ticker
        var_cvar = risk_engine.compute_var_cvar(log_rets)
        vc1, vc2, vc3, vc4 = st.columns(4)
        with vc1: render_metric_tile("VaR 95%",  f"{var_cvar.get('VaR_95',0):.3%}",  "1-day", "red")
        with vc2: render_metric_tile("CVaR 95%", f"{var_cvar.get('CVaR_95',0):.3%}", "1-day", "red")
        with vc3: render_metric_tile("VaR 99%",  f"{var_cvar.get('VaR_99',0):.3%}",  "1-day", "red")
        with vc4: render_metric_tile("CVaR 99%", f"{var_cvar.get('CVaR_99',0):.3%}", "1-day", "red")

        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # BOTTOM ROW: Tabs for advanced analytics
    # ═══════════════════════════════════════════════════════════════
    st.markdown('<div class="tac-panel">', unsafe_allow_html=True)
    render_panel("MODULE 08  //  ADVANCED A&D ANALYTICS  //  DEEP SECTOR INTELLIGENCE", color="green")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "DoD CONTRACT TIMELINE",
        "BACKLOG HEATMAP",
        "NLP SENTIMENT BARS",
        "DRAWDOWN PROFILE",
        "SECTOR RADAR",
    ])

    with tab1:
        fig_timeline = build_dod_contract_timeline(all_contracts)
        st.plotly_chart(fig_timeline, use_container_width=True, config={"displayModeBar": False})
        # Summary stats
        total_contracts = sum(len(v) for v in all_contracts.values())
        total_value_bn  = sum(c.value_bn for clist in all_contracts.values() for c in clist)
        ts1, ts2, ts3, ts4 = st.columns(4)
        with ts1: render_metric_tile("TOTAL AWARDS",    f"{total_contracts}", "3yr synthetic", "green")
        with ts2: render_metric_tile("TOTAL VALUE",     f"${total_value_bn:.1f}B", "3yr", "green")
        with ts3: render_metric_tile("AVG CONTRACT",    f"${total_value_bn/max(total_contracts,1):.2f}B", "", "amber")
        with ts4: render_metric_tile("TICKERS COVERED", f"{len(all_contracts)}", "", "blue")

    with tab2:
        fig_bl_heat = build_backlog_revenue_heatmap(all_backlogs)
        st.plotly_chart(fig_bl_heat, use_container_width=True, config={"displayModeBar": False})

    with tab3:
        fig_nlp_bar = build_nlp_sentiment_bar(nlp_df)
        st.plotly_chart(fig_nlp_bar, use_container_width=True, config={"displayModeBar": False})

    with tab4:
        dd_c1, dd_c2 = st.columns([3, 1])
        with dd_c1:
            fig_dd = build_drawdown_chart(log_rets, selected_ticker)
            st.plotly_chart(fig_dd, use_container_width=True, config={"displayModeBar": False})
        with dd_c2:
            dd_info = risk_engine.compute_max_drawdown(log_rets)
            render_metric_tile("MAX DRAWDOWN", f"{dd_info['max_dd_pct']:.1f}%", "", "red")
            rolling_sh = risk_engine.rolling_sharpe(log_rets)
            latest_sharpe = float(rolling_sh.dropna().iloc[-1]) if not rolling_sh.dropna().empty else 0.0
            render_metric_tile("ROLLING SHARPE", f"{latest_sharpe:.3f}", "63D", "green" if latest_sharpe > 1 else "amber")
            momentum_gauge_val = momentum_latest
            fig_gauge = build_momentum_gauge(momentum_gauge_val, selected_ticker)
            st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

    with tab5:
        fig_radar = build_sector_radar(sector_stats)
        st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer ──────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="tac-footer">'
        'MAJBERG DEFENSE TACTICAL TERMINAL  //  INSTITUTIONAL GRADE A&D INTELLIGENCE PLATFORM  //'
        '  FOR PROFESSIONAL USE ONLY  //  NOT INVESTMENT ADVICE  //  SYNTHETIC DOD DATA FOR MODELLING PURPOSES'
        '</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
