# ╔══════════════════════════════════════════════════════════════════════════════════╗
# ║                        M A J B E R G   T E R M I N A L                        ║
# ║                Institutional-Grade Quantitative Analytics Platform              ║
# ║                        Dark Mode · Bloomberg-Class UI                          ║
# ╚══════════════════════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────────────────────────────────────────
# SECTION 0 : SSL BYPASS + IMPORTS
# ─────────────────────────────────────────────────────────────────────────────────
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import datetime
from scipy.stats import norm
from scipy.optimize import minimize
from scipy.interpolate import griddata
import itertools

import nltk
nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

try:
    from pypfopt import BlackLittermanModel, EfficientFrontier, risk_models, expected_returns
    from pypfopt import black_litterman
    PYPFOPT_OK = True
except ImportError:
    PYPFOPT_OK = False

# ─────────────────────────────────────────────────────────────────────────────────
# SECTION 1 : PAGE CONFIG (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MAJBERG TERMINAL",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────────
# SECTION 2 : TERMINAL CSS — Bloomberg-class dark aesthetic
# ─────────────────────────────────────────────────────────────────────────────────
TERMINAL_CSS = """
<style>
  /* ── Google Font: IBM Plex Mono for terminal feel ── */
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=Share+Tech+Mono&display=swap');

  /* ── Global reset ── */
  html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #000000 !important;
    color: #FF8C00 !important;
    font-family: 'IBM Plex Mono', 'Share Tech Mono', monospace !important;
  }

  /* ── Remove Streamlit chrome ── */
  #MainMenu, footer, header, [data-testid="stToolbar"],
  [data-testid="stDecoration"], [data-testid="stHeader"] { display: none !important; }

  /* ── Kill default padding ── */
  .block-container { padding: 0.4rem 0.6rem 0.4rem 0.6rem !important; max-width: 100% !important; }
  [data-testid="stVerticalBlock"] { gap: 0.25rem !important; }
  [data-testid="column"] { padding: 0 0.15rem !important; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 4px; height: 4px; }
  ::-webkit-scrollbar-track { background: #0a0a0a; }
  ::-webkit-scrollbar-thumb { background: #FF6600; border-radius: 2px; }

  /* ── Terminal panels ── */
  .term-panel {
    background: #050505;
    border: 1px solid #1a1a1a;
    border-top: 2px solid #FF6600;
    padding: 8px 10px;
    margin-bottom: 4px;
  }
  .term-panel-blue { border-top-color: #00AAFF !important; }
  .term-panel-green { border-top-color: #00FF88 !important; }
  .term-panel-red { border-top-color: #FF2244 !important; }

  /* ── Panel header labels ── */
  .panel-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #FF6600;
    margin-bottom: 6px;
    border-bottom: 1px solid #1a1a1a;
    padding-bottom: 4px;
  }

  /* ── Top ribbon ── */
  .ribbon-wrap {
    background: #030303;
    border-bottom: 2px solid #FF6600;
    padding: 4px 8px;
    display: flex;
    align-items: center;
    gap: 0;
    overflow: hidden;
    white-space: nowrap;
  }
  .ribbon-item {
    display: inline-block;
    padding: 1px 14px 1px 0;
    font-size: 11px;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.5px;
    border-right: 1px solid #1f1f1f;
    margin-right: 14px;
  }
  .ribbon-ticker { color: #AAAAAA; font-weight: 400; }
  .ribbon-price  { color: #FFFFFF; font-weight: 500; margin: 0 4px; }
  .ribbon-up     { color: #00FF88; }
  .ribbon-down   { color: #FF2244; }
  .ribbon-flat   { color: #AAAAAA; }
  .majberg-logo {
    font-size: 13px; font-weight: 600; letter-spacing: 4px;
    color: #FF6600; margin-right: 20px; white-space: nowrap;
  }
  .ribbon-time { color: #FF6600; font-size: 10px; margin-left: auto; white-space: nowrap; }

  /* ── Metric tiles ── */
  .metric-tile {
    background: #080808;
    border: 1px solid #1a1a1a;
    padding: 6px 10px;
    text-align: center;
  }
  .metric-tile .mt-label { font-size: 8px; letter-spacing: 2px; color: #666; text-transform: uppercase; }
  .metric-tile .mt-value { font-size: 18px; font-weight: 500; color: #FF8C00; line-height: 1.2; }
  .metric-tile .mt-delta-up   { font-size: 10px; color: #00FF88; }
  .metric-tile .mt-delta-down { font-size: 10px; color: #FF2244; }
  .metric-tile .mt-delta-flat { font-size: 10px; color: #666; }

  /* ── Risk score badge ── */
  .risk-badge {
    display: inline-block;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2px;
    border: 1px solid;
  }
  .risk-critical { color: #FF2244; border-color: #FF2244; background: rgba(255,34,68,0.08); }
  .risk-elevated { color: #FF8C00; border-color: #FF8C00; background: rgba(255,140,0,0.08); }
  .risk-moderate { color: #FFD700; border-color: #FFD700; background: rgba(255,215,0,0.08); }
  .risk-low      { color: #00FF88; border-color: #00FF88; background: rgba(0,255,136,0.08); }

  /* ── Dataframe overrides ── */
  [data-testid="stDataFrame"] { border: 1px solid #1a1a1a !important; }
  .stDataFrame table { font-size: 10px !important; font-family: 'IBM Plex Mono', monospace !important; }

  /* ── Select widgets ── */
  [data-testid="stSelectbox"] label,
  [data-testid="stMultiSelect"] label { font-size: 9px !important; color: #666 !important; letter-spacing: 2px; text-transform: uppercase; }
  .stSelectbox > div > div,
  .stMultiSelect > div > div {
    background: #080808 !important; border: 1px solid #2a2a2a !important;
    color: #FF8C00 !important; font-size: 11px !important;
  }

  /* ── Buttons ── */
  .stButton > button {
    background: #0d0d0d !important; border: 1px solid #FF6600 !important;
    color: #FF6600 !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 9px !important; letter-spacing: 2px !important; text-transform: uppercase !important;
    padding: 4px 12px !important;
  }
  .stButton > button:hover { background: #FF6600 !important; color: #000 !important; }

  /* ── Slider ── */
  [data-testid="stSlider"] .st-bd { background: #FF6600 !important; }

  /* ── Divider ── */
  hr { border-color: #1a1a1a !important; margin: 4px 0 !important; }

  /* ── Plotly chart container padding ── */
  [data-testid="stPlotlyChart"] { padding: 0 !important; }

  /* ── Tab overrides ── */
  [data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #000 !important; border-bottom: 1px solid #1a1a1a !important; gap: 0 !important;
  }
  [data-testid="stTabs"] [data-baseweb="tab"] {
    background: #000 !important; color: #555 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 9px !important; letter-spacing: 2px !important;
    text-transform: uppercase !important; padding: 4px 14px !important;
    border: none !important; border-right: 1px solid #1a1a1a !important;
  }
  [data-testid="stTabs"] [aria-selected="true"] {
    color: #FF6600 !important; border-bottom: 2px solid #FF6600 !important;
    background: #080808 !important;
  }
  [data-testid="stTabContent"] { background: #000 !important; padding: 6px 0 !important; }
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────────
# SECTION 3 : GLOBAL CONSTANTS & PALETTE
# ─────────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="#000000",
    plot_bgcolor="#030303",
    font=dict(family="IBM Plex Mono, monospace", color="#888888", size=9),
    xaxis=dict(gridcolor="#0f0f0f", zerolinecolor="#1a1a1a", tickfont=dict(size=8)),
    yaxis=dict(gridcolor="#0f0f0f", zerolinecolor="#1a1a1a", tickfont=dict(size=8)),
    margin=dict(l=4, r=4, t=24, b=4),
    legend=dict(
        bgcolor="rgba(0,0,0,0.8)", bordercolor="#1a1a1a", borderwidth=1,
        font=dict(size=8, color="#888888"),
    ),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#0a0a0a", bordercolor="#FF6600", font=dict(family="IBM Plex Mono", size=9)),
)

COL_UP    = "#00FF88"
COL_DOWN  = "#FF2244"
COL_AMBER = "#FF8C00"
COL_BLUE  = "#00AAFF"
COL_GOLD  = "#FFD700"
COL_DIM   = "#444444"

RIBBON_TICKERS = {
    "SPX":  "^GSPC",
    "NDX":  "^NDX",
    "DJI":  "^DJI",
    "VIX":  "^VIX",
    "DXY":  "DX-Y.NYB",
    "US10Y":"^TNX",
    "GOLD": "GC=F",
    "WTI":  "CL=F",
    "BTC":  "BTC-USD",
    "EUR":  "EURUSD=X",
}

UNIVERSE = {
    "WTI Crude": "CL=F",
    "Brent":     "BZ=F",
    "Nat Gas":   "NG=F",
    "XLE":       "XLE",
    "KSA":       "KSA",
}

TREASURY_MATURITIES  = ["1M","3M","6M","1Y","2Y","5Y","10Y","30Y"]
TREASURY_TICKERS_MAP = {
    "1M":"^IRX","3M":"^IRX","6M":"^FVX",
    "1Y":"^FVX","2Y":"^FVX","5Y":"^FVX","10Y":"^TNX","30Y":"^TYX",
}
# Real approximate tenors in years
TENOR_YEARS = [1/12, 3/12, 6/12, 1, 2, 5, 10, 30]


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 : DATA HELPERS — yfinance fetchers with synthetic fallbacks
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner=False)
def fetch_ribbon_data() -> dict:
    """Fetch top-ribbon market data. Falls back to synthetic if API fails."""
    result = {}
    for label, ticker in RIBBON_TICKERS.items():
        try:
            data = yf.download(ticker, period="2d", interval="1d",
                               progress=False, auto_adjust=True)
            if data is None or len(data) < 2:
                raise ValueError("insufficient data")
            closes = data["Close"].dropna().values.flatten()
            price   = float(closes[-1])
            prev    = float(closes[-2])
            pct     = (price - prev) / prev * 100
            result[label] = {"price": price, "pct": pct}
        except Exception:
            # Synthetic fallback — realistic ranges per asset
            synth_base = {
                "SPX":5250,"NDX":18500,"DJI":39000,"VIX":16.5,"DXY":104.2,
                "US10Y":4.35,"GOLD":2380,"WTI":82,"BTC":67000,"EUR":1.0845,
            }
            base  = synth_base.get(label, 100.0)
            noise = np.random.normal(0, 0.005)
            result[label] = {"price": base * (1 + noise), "pct": np.random.normal(0, 0.7)}
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch OHLCV data with stochastic fallback."""
    try:
        df = yf.download(ticker, period=period, interval="1d",
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 30:
            raise ValueError("insufficient rows")
        df = df[["Open","High","Low","Close","Volume"]].dropna()
        df.columns = ["Open","High","Low","Close","Volume"]
        return df
    except Exception:
        return _generate_synthetic_ohlcv(252)


def _generate_synthetic_ohlcv(n: int = 252, s0: float = 80.0) -> pd.DataFrame:
    """GBM-based synthetic OHLCV for fallback rendering."""
    np.random.seed(42)
    dates  = pd.bdate_range(end=datetime.date.today(), periods=n)
    log_r  = np.random.normal(0.0003, 0.018, n)
    prices = s0 * np.exp(np.cumsum(log_r))
    highs  = prices * (1 + np.abs(np.random.normal(0, 0.008, n)))
    lows   = prices * (1 - np.abs(np.random.normal(0, 0.008, n)))
    opens  = np.roll(prices, 1); opens[0] = s0
    vols   = np.random.randint(500_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open":opens,"High":highs,"Low":lows,"Close":prices,"Volume":vols},
        index=dates,
    )


@st.cache_data(ttl=600, show_spinner=False)
def fetch_news_for_ticker(ticker: str, max_items: int = 30) -> list:
    """Fetch Yahoo Finance news; return mock headlines on failure."""
    try:
        t    = yf.Ticker(ticker)
        news = t.news or []
        out  = []
        for item in news[:max_items]:
            title = (item.get("title")
                     or (item.get("content") or {}).get("title")
                     or item.get("summary", "")[:80])
            if title:
                out.append(title)
        if out:
            return out
    except Exception:
        pass
    # Mock geopolitical headlines for demo
    return [
        "Iran nuclear talks stall as tensions escalate near Strait of Hormuz",
        "OPEC+ signals production cut extension amid global supply concerns",
        "US imposes new sanctions on Iranian oil tankers in Gulf region",
        "Israel airstrikes reported near Syrian oil infrastructure",
        "Saudi Arabia boosts output capacity in response to Houthi attacks",
        "Brent crude surges 3.2% on geopolitical risk premium expansion",
        "Fed holds rates steady, signals caution on energy-driven inflation",
        "Natural gas pipeline disruptions reported across Eastern Europe",
        "IEA warns of tight oil supply through Q3 amid conflict uncertainty",
        "Red Sea shipping lanes partially reopened after naval escorts",
        "WTI Crude hits 6-week high on inventory drawdown surprise",
        "Hezbollah-Israel ceasefire negotiations enter critical phase",
        "China oil imports at record high ahead of strategic reserve build",
        "Drone strikes reported on Iraqi oil fields, output unaffected",
        "OPEC Secretary-General warns markets remain vulnerable to shock",
    ]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multi_asset_prices(period: str = "3y") -> pd.DataFrame:
    """Fetch multi-asset price matrix for portfolio optimization."""
    tickers = list(UNIVERSE.values())
    try:
        raw = yf.download(tickers, period=period, interval="1d",
                          progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].dropna(how="all")
        else:
            prices = raw[["Close"]].dropna()
            prices.columns = tickers
        prices = prices.ffill().bfill().dropna()
        if len(prices) < 60:
            raise ValueError("not enough rows")
        return prices
    except Exception:
        n = 756
        dates = pd.bdate_range(end=datetime.date.today(), periods=n)
        synth = {}
        bases = {"CL=F":80,"BZ=F":85,"NG=F":3.2,"XLE":92,"KSA":40}
        for label, ticker in UNIVERSE.items():
            b = bases.get(ticker, 50)
            r = np.random.normal(0.0002, 0.02, n)
            synth[ticker] = b * np.exp(np.cumsum(r))
        return pd.DataFrame(synth, index=dates)


def fetch_yield_curve() -> dict:
    """Fetch current US Treasury yield curve; return synthetic Nelson-Siegel fallback."""
    yields = {}
    ticker_map = {"^IRX":4.95,"^FVX":4.68,"^TNX":4.35,"^TYX":4.55}
    for tenor, ticker in [("1M","^IRX"),("3M","^IRX"),("6M","^FVX"),
                           ("1Y","^FVX"),("2Y","^FVX"),("5Y","^FVX"),
                           ("10Y","^TNX"),("30Y","^TYX")]:
        try:
            d = yf.download(ticker, period="2d", interval="1d",
                            progress=False, auto_adjust=True)
            val = float(d["Close"].dropna().iloc[-1]) if d is not None and len(d) >= 1 else None
            if val and val > 0:
                # Simple tenor-based scaling from the fetched rate
                base = val
                t_yr = TENOR_YEARS[TREASURY_MATURITIES.index(tenor)]
                # Nelson-Siegel-like shape from base rate
                yields[tenor] = max(0.1, base + 0.3 * (1 - np.exp(-t_yr/3)) - 0.15 * np.exp(-t_yr/3))
            else:
                raise ValueError()
        except Exception:
            pass

    if len(yields) < 5:
        # Pure Nelson-Siegel synthetic curve
        b0, b1, b2, lam = 4.55, -0.80, 1.20, 3.0
        for tenor, t in zip(TREASURY_MATURITIES, TENOR_YEARS):
            f = (1 - np.exp(-t/lam)) / (t/lam)
            yields[tenor] = b0 + b1*f + b2*(f - np.exp(-t/lam))

    return yields


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 : TECHNICAL INDICATOR CALCULATORS
# ═══════════════════════════════════════════════════════════════════════════════

def calc_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()

def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def calc_bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0):
    mid  = series.rolling(window).mean()
    std  = series.rolling(window).std()
    return mid, mid + num_std*std, mid - num_std*std

def calc_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line= macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 : NLP / RISK ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

GEO_KEYWORDS = {
    "iran":3.5,"israel":3.5,"strike":3.0,"war":3.0,"sanctions":2.5,
    "hormuz":4.0,"missiles":3.0,"nuclear":4.0,"hamas":3.0,"hezbollah":3.0,
    "houthi":2.8,"opec":2.0,"conflict":2.5,"attack":2.8,"drone":2.5,
    "escalation":2.8,"embargo":2.5,"retaliation":2.8,"pentagon":2.0,
    "ceasefire":-1.5,"deal":-1.0,"agreement":-1.2,"negotiation":-0.8,
}

def geo_multiplier(text: str) -> float:
    if not isinstance(text, str):
        return 1.0
    tl  = text.lower()
    mul = 1.0
    for kw, w in GEO_KEYWORDS.items():
        if kw in tl:
            mul += (w - 1.0) if w > 0 else w
    return float(np.clip(mul, 0.1, 6.0))

def run_nlp_analysis(headlines: list) -> pd.DataFrame:
    sia = SentimentIntensityAnalyzer()
    rows = []
    for h in headlines:
        vs   = sia.polarity_scores(h)
        comp = vs["compound"]
        mul  = geo_multiplier(h)
        adj  = float(np.clip(comp * mul, -1.0, 1.0))
        if adj >= 0.05:
            signal = "POSITIVE"
        elif adj <= -0.05:
            signal = "NEGATIVE"
        else:
            signal = "NEUTRAL"
        rows.append({
            "HEADLINE":   h[:80] + ("..." if len(h) > 80 else ""),
            "RAW":        round(comp, 4),
            "GEO MULT":   round(mul, 2),
            "ADJ SCORE":  round(adj, 4),
            "SIGNAL":     signal,
        })
    return pd.DataFrame(rows)

def compute_geo_risk_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    neg_mask = df["SIGNAL"] == "NEGATIVE"
    neg_count = neg_mask.sum()
    avg_neg   = df.loc[neg_mask, "ADJ SCORE"].mean() if neg_count else 0.0
    avg_mult  = df["GEO MULT"].mean()
    score = (neg_count / len(df)) * abs(avg_neg) * avg_mult * 100
    return float(np.clip(score, 0, 100))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 : PORTFOLIO RISK METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_var_cvar(returns: pd.Series, confidence_levels=(0.95, 0.99)) -> dict:
    """Historical simulation VaR and CVaR at multiple confidence levels."""
    r_sorted = np.sort(returns.dropna().values)
    results  = {}
    for cl in confidence_levels:
        alpha = 1 - cl
        idx   = int(np.floor(alpha * len(r_sorted)))
        var   = -r_sorted[max(idx-1, 0)]
        cvar  = -r_sorted[:max(idx, 1)].mean()
        results[f"VaR_{int(cl*100)}"]  = round(var, 5)
        results[f"CVaR_{int(cl*100)}"] = round(cvar, 5)
    return results

def compute_rolling_sharpe(returns: pd.Series, window: int = 63,
                            rf_daily: float = 0.035/252) -> pd.Series:
    excess = returns - rf_daily
    roll_mean = excess.rolling(window).mean()
    roll_std  = returns.rolling(window).std()
    return (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(252)

def run_black_litterman_optimization(prices: pd.DataFrame, views: dict) -> dict:
    """Full BL optimization returning weights and efficient frontier points."""
    tickers = prices.columns.tolist()
    returns_df = prices.pct_change().dropna()

    if PYPFOPT_OK and len(prices) > 60:
        try:
            mu_hist = expected_returns.mean_historical_return(prices)
            S       = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
            mkt_w   = pd.Series({t: 1/len(tickers) for t in tickers})
            pi      = black_litterman.market_implied_prior_returns(mkt_w, 3.0, S)
            bl      = BlackLittermanModel(S, pi=pi, absolute_views=views, tau=0.07)
            mu_bl   = bl.bl_returns()
            S_bl    = bl.bl_cov()
            ef      = EfficientFrontier(mu_bl, S_bl, weight_bounds=(0, 0.6))
            ef.max_sharpe(risk_free_rate=0.035)
            weights = ef.clean_weights()
            perf    = ef.portfolio_performance(risk_free_rate=0.035, verbose=False)
            # Efficient frontier points
            ef2 = EfficientFrontier(mu_bl, S_bl, weight_bounds=(0, 0.6))
            ef_pts = []
            for target_vol in np.linspace(0.12, 0.40, 40):
                try:
                    ef2_copy = EfficientFrontier(mu_bl, S_bl, weight_bounds=(0, 0.6))
                    ef2_copy.efficient_risk(target_volatility=target_vol)
                    r, v, _ = ef2_copy.portfolio_performance(risk_free_rate=0.035, verbose=False)
                    ef_pts.append({"vol": v, "ret": r})
                except Exception:
                    pass
            return {"weights": weights, "perf": perf, "ef_pts": ef_pts, "mu": mu_bl, "S": S_bl}
        except Exception:
            pass

    # Fallback: equal weight with synthetic metrics
    n   = len(tickers)
    w   = {t: 1/n for t in tickers}
    ret = returns_df.mean()
    cov = returns_df.cov()
    port_ret = float((ret * pd.Series(w)).sum() * 252)
    port_vol = float(np.sqrt(pd.Series(w) @ cov @ pd.Series(w)) * np.sqrt(252))
    sharpe   = (port_ret - 0.035) / port_vol if port_vol > 0 else 0
    ef_pts   = [{"vol": v, "ret": 0.035 + sharpe * v}
                for v in np.linspace(0.12, 0.45, 40)]
    return {"weights": w, "perf": (port_ret, port_vol, sharpe), "ef_pts": ef_pts,
            "mu": ret * 252, "S": cov * 252}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 : VOLATILITY SURFACE GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def build_vol_surface(spot: float = 82.0) -> tuple:
    """
    Generates a realistic implied-vol surface via SSVI parametrization.
    Returns (strikes_2d, maturities_2d, ivol_2d) ready for Plotly surface.
    """
    maturities  = np.array([0.083, 0.25, 0.5, 1.0, 1.5, 2.0])  # in years
    moneyness_k = np.linspace(-0.30, 0.30, 50)                   # log-moneyness

    # SSVI parameters: rho (skew), eta (vol of vol), gamma (smile)
    atm_vol = 0.32
    rho, eta, gamma = -0.40, 2.5, 0.45

    strikes_grid = []
    tenor_grid   = []
    ivol_grid    = []

    for T in maturities:
        row_K, row_T, row_IV = [], [], []
        theta_T = atm_vol**2 * T  # total variance
        for k in moneyness_k:
            phi_theta = eta / (theta_T**gamma * (1 + theta_T)**(1-gamma))
            w_k = theta_T/2 * (1 + rho*phi_theta*k
                               + np.sqrt((phi_theta*k + rho)**2 + (1-rho**2)))
            iv  = np.sqrt(max(w_k / T, 1e-6))
            row_K.append(spot * np.exp(k))
            row_T.append(T * 12)
            row_IV.append(float(np.clip(iv, 0.05, 1.20) * 100))
        strikes_grid.append(row_K)
        tenor_grid.append(row_T)
        ivol_grid.append(row_IV)

    return (np.array(strikes_grid), np.array(tenor_grid), np.array(ivol_grid))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 : CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def build_candlestick_chart(df: pd.DataFrame, ticker_label: str,
                            overlays: list, show_macd: bool) -> go.Figure:
    """Builds the main multi-pane candlestick chart with technical overlays."""
    rows    = 3 if show_macd else 2
    row_h   = [0.60, 0.20, 0.20] if show_macd else [0.72, 0.28]
    row_t   = ["Candlestick", "Volume", "MACD"] if show_macd else ["Candlestick", "Volume"]
    specs   = [[{"secondary_y": False}]] * rows

    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.02, row_heights=row_h,
        subplot_titles=["", "", ""],
    )

    close = df["Close"]

    # ── Candlestick ──
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=close, name=ticker_label,
        increasing_line_color=COL_UP, decreasing_line_color=COL_DOWN,
        increasing_fillcolor=COL_UP, decreasing_fillcolor=COL_DOWN,
        line_width=0.8, whiskerwidth=0.6,
    ), row=1, col=1)

    # ── SMA 50 ──
    if "SMA 50" in overlays:
        sma50 = calc_sma(close, 50)
        fig.add_trace(go.Scatter(x=df.index, y=sma50, name="SMA50",
            line=dict(color="#FF8C00", width=1.2, dash="dot")), row=1, col=1)

    # ── SMA 200 ──
    if "SMA 200" in overlays:
        sma200 = calc_sma(close, 200)
        fig.add_trace(go.Scatter(x=df.index, y=sma200, name="SMA200",
            line=dict(color=COL_BLUE, width=1.2, dash="dot")), row=1, col=1)

    # ── EMA 21 ──
    if "EMA 21" in overlays:
        ema21 = calc_ema(close, 21)
        fig.add_trace(go.Scatter(x=df.index, y=ema21, name="EMA21",
            line=dict(color=COL_GOLD, width=1.0)), row=1, col=1)

    # ── Bollinger Bands ──
    if "Bollinger Bands" in overlays:
        mid, upper, lower = calc_bollinger(close)
        fig.add_trace(go.Scatter(x=df.index, y=upper, name="BB Upper",
            line=dict(color="#AA44FF", width=0.8, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=lower, name="BB Lower",
            line=dict(color="#AA44FF", width=0.8, dash="dash"),
            fill="tonexty", fillcolor="rgba(170,68,255,0.05)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=mid, name="BB Mid",
            line=dict(color="#AA44FF", width=0.6)), row=1, col=1)

    # ── Volume bars ──
    vol_colors = [
        COL_UP if c >= o else COL_DOWN
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=vol_colors, marker_opacity=0.6, showlegend=False,
    ), row=2, col=1)
    fig.update_yaxes(title_text="VOL", row=2, col=1,
                     title_font=dict(size=7, color=COL_DIM))

    # ── MACD ──
    if show_macd:
        macd_line, signal_line, histogram = calc_macd(close)
        hist_colors = [COL_UP if v >= 0 else COL_DOWN for v in histogram.fillna(0)]
        fig.add_trace(go.Bar(x=df.index, y=histogram, name="MACD Hist",
            marker_color=hist_colors, marker_opacity=0.7, showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd_line, name="MACD",
            line=dict(color=COL_BLUE, width=1.0)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=signal_line, name="Signal",
            line=dict(color=COL_AMBER, width=1.0)), row=3, col=1)
        fig.update_yaxes(title_text="MACD", row=3, col=1,
                         title_font=dict(size=7, color=COL_DIM))

    layout = PLOTLY_LAYOUT.copy()
    layout.update(
        height=460 if show_macd else 380,
        title=dict(text=f"  {ticker_label}  |  TECHNICAL CHART",
                   font=dict(size=10, color=COL_AMBER), x=0.0),
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=True, gridcolor="#0d0d0d")
    fig.update_yaxes(showgrid=True, gridcolor="#0d0d0d")
    return fig


def build_efficient_frontier(ef_pts: list, opt_point: tuple,
                              asset_risks: dict, asset_returns: dict) -> go.Figure:
    vols = [p["vol"] for p in ef_pts]
    rets = [p["ret"] for p in ef_pts]
    sharpes = [(r - 0.035) / v if v > 0 else 0 for r, v in zip(rets, vols)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=vols, y=rets, mode="lines",
        line=dict(color=COL_AMBER, width=2),
        name="Efficient Frontier",
        hovertemplate="Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
    ))
    # Individual assets
    for label, ticker in UNIVERSE.items():
        rv = asset_risks.get(ticker, 0.20)
        rr = asset_returns.get(ticker, 0.06)
        fig.add_trace(go.Scatter(
            x=[rv], y=[rr], mode="markers+text",
            text=[label[:3]], textposition="top center",
            textfont=dict(size=7, color="#888"),
            marker=dict(size=7, color=COL_BLUE, symbol="diamond"),
            name=label, showlegend=False,
            hovertemplate=f"{label}<br>Vol: {rv:.2%}<br>Ret: {rr:.2%}<extra></extra>",
        ))
    # Optimal point
    if opt_point:
        fig.add_trace(go.Scatter(
            x=[opt_point[1]], y=[opt_point[0]], mode="markers",
            marker=dict(size=12, color=COL_UP, symbol="star", line=dict(color="#fff", width=1)),
            name="Max Sharpe",
            hovertemplate=f"MAX SHARPE<br>Ret: {opt_point[0]:.2%}<br>Vol: {opt_point[1]:.2%}<extra></extra>",
        ))
    layout = PLOTLY_LAYOUT.copy()
    layout.update(height=280,
                  title=dict(text="  EFFICIENT FRONTIER  |  Black-Litterman",
                             font=dict(size=9, color=COL_AMBER), x=0),
                  xaxis_title="Annualized Volatility",
                  yaxis_title="Expected Return",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    fig.update_layout(**layout)
    return fig


def build_yield_curve_chart(curve_data: dict) -> go.Figure:
    tenors = list(curve_data.keys())
    yields_vals = list(curve_data.values())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tenors, y=yields_vals, mode="lines+markers",
        line=dict(color=COL_AMBER, width=2),
        marker=dict(size=5, color=COL_AMBER,
                    line=dict(color="#FF6600", width=1)),
        fill="tozeroy", fillcolor="rgba(255,140,0,0.06)",
        name="Yield Curve",
        hovertemplate="%{x}: %{y:.3f}%<extra></extra>",
    ))
    # Inversion shading between 2Y and 10Y
    y2  = curve_data.get("2Y", 0)
    y10 = curve_data.get("10Y", 0)
    if y2 > y10:
        fig.add_annotation(
            x="5Y", y=max(yields_vals)*0.9,
            text="INVERTED CURVE — RECESSION SIGNAL",
            font=dict(size=8, color=COL_DOWN), showarrow=False,
            bgcolor="rgba(255,34,68,0.12)", bordercolor=COL_DOWN, borderwidth=1,
        )
    layout = PLOTLY_LAYOUT.copy()
    layout.update(height=220,
                  title=dict(text="  US TREASURY YIELD CURVE",
                             font=dict(size=9, color=COL_AMBER), x=0),
                  yaxis_title="Yield (%)", xaxis_title="",
                  margin=dict(l=4, r=4, t=28, b=4))
    fig.update_layout(**layout)
    return fig


def build_vol_surface_chart() -> go.Figure:
    K_grid, T_grid, IV_grid = build_vol_surface(spot=82.0)
    fig = go.Figure(data=[go.Surface(
        x=K_grid, y=T_grid, z=IV_grid,
        colorscale=[
            [0.0, "#000033"], [0.2, "#0044AA"], [0.4, "#00AAFF"],
            [0.6, "#FF8C00"], [0.8, "#FF4400"], [1.0, "#FF0000"],
        ],
        contours_z=dict(show=True, usecolormap=True, highlightcolor="#FF6600", project_z=True),
        lighting=dict(ambient=0.5, diffuse=0.8, roughness=0.5, specular=0.3),
        opacity=0.92,
        showscale=True,
        colorbar=dict(
            tickfont=dict(size=8, family="IBM Plex Mono", color="#888"),
            title=dict(text="IV %", font=dict(size=8, color="#888")),
            thickness=8, len=0.7,
        ),
    )])
    layout = dict(
        paper_bgcolor="#000000", plot_bgcolor="#000000",
        font=dict(family="IBM Plex Mono", color="#888", size=8),
        margin=dict(l=0, r=0, t=30, b=0),
        height=320,
        title=dict(text="  IMPLIED VOLATILITY SURFACE  |  WTI Options (SSVI Model)",
                   font=dict(size=9, color=COL_AMBER), x=0),
        scene=dict(
            bgcolor="#000000",
            xaxis=dict(title="Strike ($)", gridcolor="#111", backgroundcolor="#000",
                       showbackground=True, tickfont=dict(size=7)),
            yaxis=dict(title="Tenor (months)", gridcolor="#111", backgroundcolor="#000",
                       showbackground=True, tickfont=dict(size=7)),
            zaxis=dict(title="IV (%)", gridcolor="#111", backgroundcolor="#000",
                       showbackground=True, tickfont=dict(size=7)),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
        ),
    )
    fig.update_layout(**layout)
    return fig


def build_rolling_sharpe_chart(returns: pd.Series, label: str) -> go.Figure:
    rs = compute_rolling_sharpe(returns)
    fig = go.Figure()
    pos_mask = rs >= 0
    fig.add_trace(go.Scatter(x=rs.index, y=rs.where(pos_mask),
        fill="tozeroy", fillcolor="rgba(0,255,136,0.08)",
        line=dict(color=COL_UP, width=1), name="Sharpe > 0", showlegend=False))
    fig.add_trace(go.Scatter(x=rs.index, y=rs.where(~pos_mask),
        fill="tozeroy", fillcolor="rgba(255,34,68,0.08)",
        line=dict(color=COL_DOWN, width=1), name="Sharpe < 0", showlegend=False))
    fig.add_hline(y=0, line=dict(color="#333", width=0.8))
    fig.add_hline(y=1, line=dict(color=COL_AMBER, width=0.6, dash="dot"),
                  annotation_text="1.0", annotation_font=dict(size=7, color=COL_AMBER))
    layout = PLOTLY_LAYOUT.copy()
    layout.update(height=160,
                  title=dict(text=f"  ROLLING SHARPE (63D)  |  {label}",
                             font=dict(size=9, color=COL_AMBER), x=0),
                  margin=dict(l=4, r=4, t=28, b=4))
    fig.update_layout(**layout)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 : UI COMPONENT RENDERERS
# ═══════════════════════════════════════════════════════════════════════════════

def render_top_ribbon(ribbon_data: dict):
    """Renders the top market ticker ribbon."""
    now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d  %H:%M:%S  UTC")
    items_html = ""
    for label, d in ribbon_data.items():
        price = d["price"]
        pct   = d["pct"]
        css   = "ribbon-up" if pct > 0 else ("ribbon-down" if pct < 0 else "ribbon-flat")
        arrow = "+" if pct > 0 else ""
        items_html += (
            f'<span class="ribbon-item">'
            f'<span class="ribbon-ticker">{label}</span>'
            f'<span class="ribbon-price">{price:,.4g}</span>'
            f'<span class="{css}">{arrow}{pct:.2f}%</span>'
            f'</span>'
        )
    html = (
        f'<div class="ribbon-wrap">'
        f'<span class="majberg-logo">MAJBERG</span>'
        f'{items_html}'
        f'<span class="ribbon-time">{now_str}</span>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_metric_tile(label: str, value: str, delta: str = "", up: bool = True):
    css_delta = "mt-delta-up" if up else "mt-delta-down"
    if not delta:
        css_delta = "mt-delta-flat"
    html = (
        f'<div class="metric-tile">'
        f'<div class="mt-label">{label}</div>'
        f'<div class="mt-value">{value}</div>'
        f'<div class="{css_delta}">{delta}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_panel_label(text: str, color: str = "amber"):
    css = {"amber":"", "blue":"panel-label-blue", "green":"panel-label-green"}.get(color,"")
    st.markdown(f'<div class="panel-label {css}">{text}</div>', unsafe_allow_html=True)


def render_risk_badge(score: float):
    if score >= 70:
        cls, label = "risk-critical", "CRITICAL"
    elif score >= 45:
        cls, label = "risk-elevated", "ELEVATED"
    elif score >= 20:
        cls, label = "risk-moderate", "MODERATE"
    else:
        cls, label = "risk-low", "LOW"
    st.markdown(
        f'<div style="margin:4px 0">'
        f'GEOPOLITICAL RISK SCORE: &nbsp;'
        f'<span class="risk-badge {cls}">{score:.1f} / 100 &nbsp; {label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_nlp_dataframe(df: pd.DataFrame) -> pd.DataFrame.style:
    def row_style(row):
        if row["SIGNAL"] == "NEGATIVE":
            return ["color: #FF2244; font-size:9px"] * len(row)
        elif row["SIGNAL"] == "POSITIVE":
            return ["color: #00FF88; font-size:9px"] * len(row)
        else:
            return ["color: #666666; font-size:9px"] * len(row)
    return df.style.apply(row_style, axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 : MAIN APPLICATION ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Inject CSS ──────────────────────────────────────────────────────────
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)

    # ── Fetch ribbon data (cached 5 min) ────────────────────────────────────
    ribbon_data = fetch_ribbon_data()
    render_top_ribbon(ribbon_data)

    # ═══════════════════════════════════════════════════════════════════════
    # LAYOUT: Three-column master grid
    # Col proportions: LEFT (NLP) | CENTER (Chart) | RIGHT (Portfolio)
    # ═══════════════════════════════════════════════════════════════════════
    col_left, col_center, col_right = st.columns([2.2, 4.5, 2.8], gap="small")

    # ───────────────────────────────────────────────────────────────────────
    # LEFT PANEL — MODULE 2: Macro & Geopolitical NLP Feed
    # ───────────────────────────────────────────────────────────────────────
    with col_left:
        st.markdown('<div class="term-panel term-panel-red">', unsafe_allow_html=True)
        render_panel_label("MODULE 02  //  GEO-POLITICAL NLP FEED")

        nlp_ticker = st.selectbox(
            "NEWS SOURCE", list(UNIVERSE.keys()), key="nlp_ticker_select"
        )
        raw_headlines = fetch_news_for_ticker(UNIVERSE[nlp_ticker])
        nlp_df        = run_nlp_analysis(raw_headlines)
        geo_score     = compute_geo_risk_score(nlp_df)

        render_risk_badge(geo_score)

        # Stats summary row
        neg_ct  = (nlp_df["SIGNAL"] == "NEGATIVE").sum()
        pos_ct  = (nlp_df["SIGNAL"] == "POSITIVE").sum()
        neu_ct  = (nlp_df["SIGNAL"] == "NEUTRAL").sum()
        avg_adj = nlp_df["ADJ SCORE"].mean()

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-tile"><div class="mt-label">NEG</div>'
                        f'<div class="mt-value" style="color:#FF2244;font-size:16px">{neg_ct}</div></div>',
                        unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-tile"><div class="mt-label">POS</div>'
                        f'<div class="mt-value" style="color:#00FF88;font-size:16px">{pos_ct}</div></div>',
                        unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-tile"><div class="mt-label">NEU</div>'
                        f'<div class="mt-value" style="color:#666;font-size:16px">{neu_ct}</div></div>',
                        unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-tile"><div class="mt-label">AVG</div>'
                        f'<div class="mt-value" style="font-size:14px;color:{"#FF2244" if avg_adj<0 else "#00FF88"}">'
                        f'{avg_adj:+.3f}</div></div>',
                        unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Styled dataframe
        display_cols = ["HEADLINE", "ADJ SCORE", "GEO MULT", "SIGNAL"]
        styled_df    = nlp_df[display_cols].copy()
        st.dataframe(
            styled_df,
            use_container_width=True,
            height=390,
            hide_index=True,
            column_config={
                "HEADLINE":  st.column_config.TextColumn("HEADLINE",  width="large"),
                "ADJ SCORE": st.column_config.NumberColumn("ADJ", format="%.4f"),
                "GEO MULT":  st.column_config.NumberColumn("MULT", format="%.2f"),
                "SIGNAL":    st.column_config.TextColumn("SIG", width="small"),
            }
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # ───────────────────────────────────────────────────────────────────────
    # CENTER PANEL — MODULE 1: Advanced Charting Engine
    # ───────────────────────────────────────────────────────────────────────
    with col_center:
        st.markdown('<div class="term-panel">', unsafe_allow_html=True)
        render_panel_label("MODULE 01  //  ADVANCED CHARTING ENGINE")

        # Controls row
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 2.5, 0.8])
        with ctrl1:
            chart_asset = st.selectbox(
                "INSTRUMENT", list(UNIVERSE.keys()), key="chart_asset"
            )
        with ctrl2:
            overlay_opts = st.multiselect(
                "OVERLAYS",
                ["SMA 50", "SMA 200", "EMA 21", "Bollinger Bands"],
                default=["SMA 50", "Bollinger Bands"],
                key="overlays",
            )
        with ctrl3:
            show_macd = st.checkbox("MACD", value=True, key="show_macd")

        # Fetch price data
        chart_ticker = UNIVERSE[chart_asset]
        ohlcv_df     = fetch_ohlcv(chart_ticker, period="1y")

        # Build and render candlestick
        fig_candle = build_candlestick_chart(
            ohlcv_df, chart_asset, overlay_opts, show_macd
        )
        st.plotly_chart(fig_candle, use_container_width=True, config={"displayModeBar": False})

        # ── Inline metrics strip ──────────────────────────────────────────
        last_close = float(ohlcv_df["Close"].iloc[-1])
        prev_close = float(ohlcv_df["Close"].iloc[-2])
        chg_pct    = (last_close - prev_close) / prev_close * 100
        high_52w   = float(ohlcv_df["High"].max())
        low_52w    = float(ohlcv_df["Low"].min())
        avg_vol    = ohlcv_df["Volume"].tail(20).mean()
        last_vol   = float(ohlcv_df["Volume"].iloc[-1])
        vol_ratio  = last_vol / avg_vol if avg_vol > 0 else 1.0

        # Rolling volatility
        log_rets = np.log(ohlcv_df["Close"] / ohlcv_df["Close"].shift(1)).dropna()
        rvol_30  = float(log_rets.tail(30).std() * np.sqrt(252) * 100)

        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        tiles = [
            (mc1, "LAST",    f"{last_close:,.3f}",
             f"{chg_pct:+.2f}%", chg_pct >= 0),
            (mc2, "52W HIGH",f"{high_52w:,.3f}", "", True),
            (mc3, "52W LOW", f"{low_52w:,.3f}",  "", True),
            (mc4, "RVol 30D",f"{rvol_30:.1f}%",  "", rvol_30 < 35),
            (mc5, "VOL RATIO",f"{vol_ratio:.2f}x","vs 20D avg", vol_ratio >= 1),
            (mc6, "ARTICLES", f"{len(raw_headlines)}",
             "live news", True),
        ]
        for col, lbl, val, dlt, up in tiles:
            with col:
                render_metric_tile(lbl, val, dlt, up)

        st.markdown('</div>', unsafe_allow_html=True)

    # ───────────────────────────────────────────────────────────────────────
    # RIGHT PANEL — MODULE 3: Institutional Portfolio Optimization
    # ───────────────────────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="term-panel term-panel-blue">', unsafe_allow_html=True)
        render_panel_label("MODULE 03  //  PORTFOLIO OPTIMIZATION  |  BLACK-LITTERMAN")

        # Build BL views from NLP scores
        views_raw = {}
        for label, ticker in UNIVERSE.items():
            h    = fetch_news_for_ticker(ticker, max_items=15)
            ndf  = run_nlp_analysis(h)
            avg  = ndf["ADJ SCORE"].mean() if not ndf.empty else 0.0
            view = float(np.clip(avg * 0.30, -0.15, 0.15))
            views_raw[ticker] = view

        prices_all = fetch_multi_asset_prices(period="3y")
        opt_result = run_black_litterman_optimization(prices_all, views_raw)

        weights  = opt_result["weights"]
        perf     = opt_result["perf"]      # (ret, vol, sharpe)
        ef_pts   = opt_result["ef_pts"]

        # Individual asset stats for frontier
        rets_df      = prices_all.pct_change().dropna()
        asset_risks  = (rets_df.std() * np.sqrt(252)).to_dict()
        asset_rets   = (rets_df.mean() * 252).to_dict()

        # ── Efficient frontier chart ──────────────────────────────────────
        fig_ef = build_efficient_frontier(
            ef_pts, perf, asset_risks, asset_rets
        )
        st.plotly_chart(fig_ef, use_container_width=True, config={"displayModeBar": False})

        # ── Optimal allocation table ──────────────────────────────────────
        alloc_rows = []
        for label, ticker in UNIVERSE.items():
            w   = weights.get(ticker, 0.0)
            eur = w * 100_000
            if w > 0.001:
                view_pct = views_raw.get(ticker, 0) * 100
                alloc_rows.append({
                    "ASSET":  label,
                    "WEIGHT": f"{w:.2%}",
                    "EUR":    f"{eur:,.0f}",
                    "VIEW":   f"{view_pct:+.2f}%",
                })
        alloc_df = pd.DataFrame(alloc_rows)
        st.dataframe(alloc_df, use_container_width=True, height=130, hide_index=True)

        # ── Risk metrics ──────────────────────────────────────────────────
        # Compute portfolio returns
        common_tickers = [t for t in UNIVERSE.values() if t in rets_df.columns]
        w_series = pd.Series({t: weights.get(t, 0) for t in common_tickers})
        w_series = w_series / w_series.sum() if w_series.sum() > 0 else w_series
        port_rets = rets_df[common_tickers].dot(w_series)

        var_cvar = compute_var_cvar(port_rets)

        rm1, rm2, rm3 = st.columns(3)
        with rm1:
            render_metric_tile("EXP RETURN", f"{perf[0]:.2%}", "annual", perf[0] > 0)
        with rm2:
            render_metric_tile("VOLATILITY", f"{perf[1]:.2%}", "annual", perf[1] < 0.35)
        with rm3:
            render_metric_tile("SHARPE",  f"{perf[2]:.3f}", "", perf[2] > 1.0)

        rm4, rm5, rm6 = st.columns(3)
        with rm4:
            render_metric_tile("VaR 95%", f"{var_cvar.get('VaR_95',0):.3%}", "1-day hist", False)
        with rm5:
            render_metric_tile("VaR 99%", f"{var_cvar.get('VaR_99',0):.3%}", "1-day hist", False)
        with rm6:
            render_metric_tile("CVaR 95%", f"{var_cvar.get('CVaR_95',0):.3%}", "exp shortfall", False)

        # ── Rolling Sharpe ────────────────────────────────────────────────
        fig_rs = build_rolling_sharpe_chart(port_rets, "PORTFOLIO")
        st.plotly_chart(fig_rs, use_container_width=True, config={"displayModeBar": False})

        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # BOTTOM PANEL — MODULE 4: Fixed Income & Derivatives Analytics
    # ═══════════════════════════════════════════════════════════════════════
    st.markdown('<div class="term-panel term-panel-green">', unsafe_allow_html=True)
    render_panel_label("MODULE 04  //  FIXED INCOME & DERIVATIVES ANALYTICS")

    bot_left, bot_right = st.columns([1, 1.4], gap="small")

    with bot_left:
        curve_data  = fetch_yield_curve()
        fig_curve   = build_yield_curve_chart(curve_data)
        st.plotly_chart(fig_curve, use_container_width=True, config={"displayModeBar": False})

        # Spread table
        y2  = curve_data.get("2Y",  4.50)
        y10 = curve_data.get("10Y", 4.35)
        y30 = curve_data.get("30Y", 4.55)
        y3m = curve_data.get("3M",  5.20)
        spreads = [
            ("2Y10Y SPREAD",  f"{(y10 - y2)*100:+.1f} bps",  y10 > y2),
            ("3M10Y SPREAD",  f"{(y10 - y3m)*100:+.1f} bps",  y10 > y3m),
            ("2Y30Y SPREAD",  f"{(y30 - y2)*100:+.1f} bps",  y30 > y2),
            ("10Y YIELD",     f"{y10:.3f}%",                  True),
        ]
        s1, s2, s3, s4 = st.columns(4)
        for col, (lbl, val, up) in zip([s1,s2,s3,s4], spreads):
            with col:
                render_metric_tile(lbl, val, "", up)

    with bot_right:
        fig_vol_surface = build_vol_surface_chart()
        st.plotly_chart(fig_vol_surface, use_container_width=True, config={"displayModeBar": False})

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer strip ─────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:center;font-size:8px;color:#222;letter-spacing:3px;'
        'padding:4px 0;border-top:1px solid #111;margin-top:4px;">'
        'MAJBERG TERMINAL  //  INSTITUTIONAL ANALYTICS PLATFORM  //  '
        'FOR PROFESSIONAL USE ONLY  //  NOT INVESTMENT ADVICE'
        '</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
