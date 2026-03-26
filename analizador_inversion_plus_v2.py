#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analizador técnico + fundamental de inversión — versión ampliada v2

Novedades de esta versión:
- Calendario de earnings + alerta si está cerca de resultados.
- Bloque de valuación relativa por sector con benchmarks simples por industria/sector.
- Filtro de extensión táctica para no "sobrecomprar" activos muy estirados.
- Si hay varias velas verdes consecutivas + sobreextensión, el sistema baja convicción
  e incluso puede sugerir "esperar pullback / tomar parciales", aunque el sesgo de fondo
  siga siendo alcista.

Dependencias:
    pip install yfinance pandas numpy colorama
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from colorama import Back, Fore, Style, init

init(autoreset=True)

MIN_ROWS_REQUIRED = 220
DEFAULT_PERIOD = "18mo"
DEFAULT_INTERVAL = "1d"


# ============================================================
# PRESENTACIÓN
# ============================================================

def header(title: str = "ANALIZADOR TÉCNICO Y FUNDAMENTAL DE INVERSIÓN") -> None:
    width = 86
    print(f"\n{Fore.CYAN}{'═' * width}")
    print(f"{Fore.CYAN}║{Fore.YELLOW}{title:^{width - 2}}{Fore.CYAN}║")
    print(f"{Fore.CYAN}{'═' * width}{Style.RESET_ALL}")


def section(title: str) -> None:
    width = 86
    txt = f" {title} "
    fill = max(0, width - len(txt) - 2)
    print(f"\n{Fore.CYAN}┌{Fore.YELLOW}{txt}{Fore.CYAN}{'─' * fill}┐{Style.RESET_ALL}")


def warn(msg: str) -> None:
    print(f"  {Fore.YELLOW}⚠{Style.RESET_ALL} {msg}")


def err(msg: str) -> None:
    print(f"  {Fore.RED}✗{Style.RESET_ALL} {msg}")


def format_money(value: float, currency: str = "USD") -> str:
    if value is None or pd.isna(value):
        return "N/D"
    return f"{currency} {value:,.2f}"


def format_large_number(value: Optional[float], currency: str = "USD") -> str:
    if value is None or pd.isna(value):
        return "N/D"
    value = float(value)
    abs_v = abs(value)
    if abs_v >= 1e12:
        return f"{currency} {value / 1e12:,.2f}T"
    if abs_v >= 1e9:
        return f"{currency} {value / 1e9:,.2f}B"
    if abs_v >= 1e6:
        return f"{currency} {value / 1e6:,.2f}M"
    return f"{currency} {value:,.0f}"


def format_pct(value: Optional[float]) -> str:
    if value is None or pd.isna(value):
        return "N/D"
    return f"{value * 100:.1f}%"


def safe_float(value: object) -> Optional[float]:
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def signal_badge(signal: str) -> str:
    badges = {
        "ALCISTA FUERTE": f"{Back.GREEN}{Fore.WHITE} ▲▲ ALCISTA FUERTE {Style.RESET_ALL}",
        "ALCISTA":        f"{Back.GREEN}{Fore.WHITE} ▲ ALCISTA {Style.RESET_ALL}",
        "NEUTRAL":        f"{Back.YELLOW}{Fore.BLACK} ◆ NEUTRAL {Style.RESET_ALL}",
        "BAJISTA":        f"{Back.RED}{Fore.WHITE} ▼ BAJISTA {Style.RESET_ALL}",
        "BAJISTA FUERTE": f"{Back.RED}{Fore.WHITE} ▼▼ BAJISTA FUERTE {Style.RESET_ALL}",
    }
    return badges.get(signal, signal)


# ============================================================
# BENCHMARKS SECTORIALES SIMPLES
# ============================================================

SECTOR_VALUATION_BENCHMARKS = {
    "Technology": {"pe_low": 18, "pe_high": 35, "pb_low": 4, "pb_high": 10, "ps_low": 4, "ps_high": 10, "ev_ebitda_low": 14, "ev_ebitda_high": 28},
    "Financial Services": {"pe_low": 8, "pe_high": 14, "pb_low": 0.8, "pb_high": 1.8, "ps_low": 1, "ps_high": 4, "ev_ebitda_low": 6, "ev_ebitda_high": 12},
    "Healthcare": {"pe_low": 15, "pe_high": 28, "pb_low": 2, "pb_high": 6, "ps_low": 3, "ps_high": 8, "ev_ebitda_low": 10, "ev_ebitda_high": 20},
    "Consumer Defensive": {"pe_low": 14, "pe_high": 24, "pb_low": 2, "pb_high": 6, "ps_low": 1.5, "ps_high": 4.5, "ev_ebitda_low": 9, "ev_ebitda_high": 17},
    "Consumer Cyclical": {"pe_low": 12, "pe_high": 22, "pb_low": 2, "pb_high": 6, "ps_low": 1, "ps_high": 4, "ev_ebitda_low": 8, "ev_ebitda_high": 16},
    "Industrials": {"pe_low": 14, "pe_high": 24, "pb_low": 2, "pb_high": 5, "ps_low": 1, "ps_high": 3, "ev_ebitda_low": 8, "ev_ebitda_high": 15},
    "Energy": {"pe_low": 7, "pe_high": 14, "pb_low": 1, "pb_high": 2.5, "ps_low": 0.8, "ps_high": 2.5, "ev_ebitda_low": 4, "ev_ebitda_high": 8},
    "Basic Materials": {"pe_low": 10, "pe_high": 18, "pb_low": 1.2, "pb_high": 3, "ps_low": 1, "ps_high": 3, "ev_ebitda_low": 5, "ev_ebitda_high": 10},
    "Utilities": {"pe_low": 14, "pe_high": 22, "pb_low": 1.2, "pb_high": 2.5, "ps_low": 1.5, "ps_high": 4, "ev_ebitda_low": 8, "ev_ebitda_high": 14},
    "Real Estate": {"pe_low": 12, "pe_high": 24, "pb_low": 1, "pb_high": 2.5, "ps_low": 3, "ps_high": 10, "ev_ebitda_low": 10, "ev_ebitda_high": 22},
    "Communication Services": {"pe_low": 12, "pe_high": 24, "pb_low": 2, "pb_high": 5, "ps_low": 1.5, "ps_high": 5, "ev_ebitda_low": 7, "ev_ebitda_high": 14},
    "N/D": {"pe_low": 12, "pe_high": 24, "pb_low": 1.5, "pb_high": 4, "ps_low": 1.5, "ps_high": 4.5, "ev_ebitda_low": 7, "ev_ebitda_high": 14},
}


# ============================================================
# DATACLASSES
# ============================================================

@dataclass
class AssetMeta:
    ticker: str
    long_name: str
    exchange: str
    sector: str
    industry: str
    currency: str
    quote_type: str
    raw_info: Dict[str, object]


@dataclass
class EarningsSnapshot:
    next_earnings_date: Optional[pd.Timestamp]
    days_to_earnings: Optional[int]
    is_near: bool
    label: str


@dataclass
class FundamentalSnapshot:
    market_cap: Optional[float]
    enterprise_value: Optional[float]
    trailing_pe: Optional[float]
    forward_pe: Optional[float]
    peg_ratio: Optional[float]
    price_to_book: Optional[float]
    price_to_sales: Optional[float]
    ev_to_ebitda: Optional[float]
    profit_margin: Optional[float]
    operating_margin: Optional[float]
    gross_margin: Optional[float]
    roe: Optional[float]
    roa: Optional[float]
    debt_to_equity: Optional[float]
    current_ratio: Optional[float]
    quick_ratio: Optional[float]
    revenue_growth: Optional[float]
    earnings_growth: Optional[float]
    free_cashflow: Optional[float]
    operating_cashflow: Optional[float]
    dividend_yield: Optional[float]
    beta: Optional[float]
    analyst_target_mean: Optional[float]


@dataclass
class RelativeValuationSnapshot:
    sector_used: str
    pe_view: str
    pb_view: str
    ps_view: str
    ev_ebitda_view: str
    summary: str


@dataclass
class TechnicalSnapshot:
    price: float
    sma20: float
    sma50: float
    sma200: float
    ema9: float
    ema21: float
    rsi14: float
    macd: float
    macd_signal: float
    macd_hist: float
    bb_upper: float
    bb_mid: float
    bb_lower: float
    bb_pct: float
    atr14: float
    atr_pct: float
    stoch_k: float
    stoch_d: float
    adx14: float
    plus_di: float
    minus_di: float
    obv: float
    obv_20ago: float
    vol_now: float
    vol_avg20: float
    vol_ratio: float
    dollar_vol_now: float
    dollar_vol_avg20: float
    zero_volume_days_60: int
    realized_vol_20d: float
    realized_vol_126d: float
    realized_vol_ratio: float
    vol_regime: str
    high_52w: float
    low_52w: float
    ret_1d: float
    ret_1w: float
    ret_1m: float
    ret_3m: float
    ret_6m: float
    consecutive_green_candles: int
    consecutive_up_closes: int
    extension_score: int
    tactical_stretch_label: str


@dataclass
class ScoredSignal:
    score: int
    max_abs_score: int
    bias: str
    confidence: str
    details: List[Tuple[str, str, int]]
    tactical_signals_enabled: bool
    liquidity_reliability: str
    volatility_regime: str
    tactical_action: str


@dataclass
class RiskLevels:
    atr_stop_long: float
    atr_stop_short: float
    upside_1atr: float
    upside_2atr: float
    downside_1atr: float
    downside_2atr: float
    atr_pct: float


@dataclass
class AnalysisResult:
    meta: AssetMeta
    earnings: EarningsSnapshot
    fundamentals: FundamentalSnapshot
    relative_valuation: RelativeValuationSnapshot
    technicals: TechnicalSnapshot
    score: ScoredSignal
    supports: List[float]
    resistances: List[float]
    patterns: List[str]
    risk: RiskLevels
    warnings: List[str]


# ============================================================
# DATOS
# ============================================================

def fetch_price_data(ticker: str, period: str = DEFAULT_PERIOD, interval: str = DEFAULT_INTERVAL) -> pd.DataFrame:
    tk = yf.Ticker(ticker)
    df = tk.history(period=period, interval=interval, auto_adjust=False, actions=False)

    if df is None or df.empty:
        raise ValueError(f"No se pudo descargar histórico para {ticker}.")

    df = df.rename(columns=str.lower).copy()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(sorted(missing))}")

    df.index = pd.to_datetime(df.index)
    df = df.loc[:, ["open", "high", "low", "close", "volume"]].dropna(how="any")

    if len(df) < MIN_ROWS_REQUIRED:
        raise ValueError(
            f"Datos insuficientes para un análisis robusto: {len(df)} filas. "
            f"Se requieren al menos {MIN_ROWS_REQUIRED}."
        )
    return df


def fetch_asset_meta(ticker: str) -> AssetMeta:
    tk = yf.Ticker(ticker)
    meta: Dict[str, object] = {}

    try:
        fast = getattr(tk, "fast_info", None)
        if fast:
            meta.update(dict(fast))
    except Exception:
        pass

    try:
        info_dict = tk.info or {}
        meta.update(info_dict)
    except Exception:
        pass

    return AssetMeta(
        ticker=ticker.upper(),
        long_name=str(meta.get("longName") or meta.get("shortName") or ticker.upper()),
        exchange=str(meta.get("exchange") or meta.get("fullExchangeName") or "N/D"),
        sector=str(meta.get("sector") or "N/D"),
        industry=str(meta.get("industry") or "N/D"),
        currency=str(meta.get("currency") or "USD"),
        quote_type=str(meta.get("quoteType") or "N/D"),
        raw_info=meta,
    )


def build_fundamental_snapshot(meta: AssetMeta) -> FundamentalSnapshot:
    info = meta.raw_info
    return FundamentalSnapshot(
        market_cap=safe_float(info.get("marketCap")),
        enterprise_value=safe_float(info.get("enterpriseValue")),
        trailing_pe=safe_float(info.get("trailingPE")),
        forward_pe=safe_float(info.get("forwardPE")),
        peg_ratio=safe_float(info.get("pegRatio")),
        price_to_book=safe_float(info.get("priceToBook")),
        price_to_sales=safe_float(info.get("priceToSalesTrailing12Months")),
        ev_to_ebitda=safe_float(info.get("enterpriseToEbitda")),
        profit_margin=safe_float(info.get("profitMargins")),
        operating_margin=safe_float(info.get("operatingMargins")),
        gross_margin=safe_float(info.get("grossMargins")),
        roe=safe_float(info.get("returnOnEquity")),
        roa=safe_float(info.get("returnOnAssets")),
        debt_to_equity=safe_float(info.get("debtToEquity")),
        current_ratio=safe_float(info.get("currentRatio")),
        quick_ratio=safe_float(info.get("quickRatio")),
        revenue_growth=safe_float(info.get("revenueGrowth")),
        earnings_growth=safe_float(info.get("earningsGrowth")),
        free_cashflow=safe_float(info.get("freeCashflow")),
        operating_cashflow=safe_float(info.get("operatingCashflow")),
        dividend_yield=safe_float(info.get("dividendYield")),
        beta=safe_float(info.get("beta")),
        analyst_target_mean=safe_float(info.get("targetMeanPrice")),
    )


def fetch_earnings_snapshot(ticker: str) -> EarningsSnapshot:
    tk = yf.Ticker(ticker)
    next_dt = None

    # Intento 1: calendar
    try:
        cal = tk.calendar
        if cal is not None:
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                for col in cal.columns:
                    if "Earnings Date" in str(col):
                        val = cal[col].dropna()
                        if not val.empty:
                            next_dt = pd.to_datetime(val.iloc[0], errors="coerce")
                            break
            elif isinstance(cal, dict):
                val = cal.get("Earnings Date") or cal.get("earningsDate")
                if isinstance(val, (list, tuple)) and len(val) > 0:
                    next_dt = pd.to_datetime(val[0], errors="coerce")
                elif val is not None:
                    next_dt = pd.to_datetime(val, errors="coerce")
    except Exception:
        pass

    # Intento 2: earnings_dates
    if next_dt is None or pd.isna(next_dt):
        try:
            ed = tk.earnings_dates
            if ed is not None and not ed.empty:
                idx = pd.to_datetime(ed.index, errors="coerce")
                idx = idx[~pd.isna(idx)]
                now = pd.Timestamp.now(tz="UTC")
                future_idx = [x for x in idx if x.tz_localize("UTC") if False]
        except Exception:
            pass

    if next_dt is None or pd.isna(next_dt):
        try:
            ed = tk.earnings_dates
            if ed is not None and not ed.empty:
                raw_dates = pd.to_datetime(ed.index, errors="coerce")
                now = pd.Timestamp.now(tz="UTC")
                cleaned = []
                for d in raw_dates:
                    if pd.isna(d):
                        continue
                    if d.tzinfo is None:
                        d = d.tz_localize("UTC")
                    else:
                        d = d.tz_convert("UTC")
                    cleaned.append(d)
                future = [d for d in cleaned if d >= now.normalize()]
                if future:
                    next_dt = min(future)
        except Exception:
            pass

    if next_dt is not None and not pd.isna(next_dt):
        if next_dt.tzinfo is None:
            next_dt = next_dt.tz_localize("UTC")
        else:
            next_dt = next_dt.tz_convert("UTC")
        days = int((next_dt.normalize() - pd.Timestamp.now(tz="UTC").normalize()).days)
        near = 0 <= days <= 14
        if days < 0:
            label = "Fecha de earnings ya pasó"
        elif days == 0:
            label = "Earnings hoy"
        elif days <= 7:
            label = f"Earnings en {days} día(s)"
        elif days <= 14:
            label = f"Earnings cerca: {days} día(s)"
        else:
            label = f"Próximo earnings en {days} día(s)"
        return EarningsSnapshot(next_earnings_date=next_dt, days_to_earnings=days, is_near=near, label=label)

    return EarningsSnapshot(next_earnings_date=None, days_to_earnings=None, is_near=False, label="Sin fecha de earnings disponible")


def classify_metric(value: Optional[float], low: float, high: float, lower_is_cheaper: bool = True) -> str:
    if value is None or pd.isna(value) or value <= 0:
        return "N/D"
    if lower_is_cheaper:
        if value < low:
            return "BARATA vs sector"
        if value > high:
            return "CARA vs sector"
        return "EN LÍNEA"
    if value > high:
        return "FAVORABLE"
    if value < low:
        return "DÉBIL"
    return "EN LÍNEA"


def build_relative_valuation(meta: AssetMeta, f: FundamentalSnapshot) -> RelativeValuationSnapshot:
    sector = meta.sector if meta.sector in SECTOR_VALUATION_BENCHMARKS else "N/D"
    bench = SECTOR_VALUATION_BENCHMARKS[sector]

    pe_view = classify_metric(f.forward_pe or f.trailing_pe, bench["pe_low"], bench["pe_high"], lower_is_cheaper=True)
    pb_view = classify_metric(f.price_to_book, bench["pb_low"], bench["pb_high"], lower_is_cheaper=True)
    ps_view = classify_metric(f.price_to_sales, bench["ps_low"], bench["ps_high"], lower_is_cheaper=True)
    ev_ebitda_view = classify_metric(f.ev_to_ebitda, bench["ev_ebitda_low"], bench["ev_ebitda_high"], lower_is_cheaper=True)

    labels = [pe_view, pb_view, ps_view, ev_ebitda_view]
    cheap = sum(x == "BARATA vs sector" for x in labels)
    expensive = sum(x == "CARA vs sector" for x in labels)

    if cheap >= 2 and expensive == 0:
        summary = "Valuación relativamente contenida para su sector."
    elif expensive >= 2 and cheap == 0:
        summary = "Valuación relativamente exigente para su sector."
    else:
        summary = "Valuación mixta o en línea con su sector."

    return RelativeValuationSnapshot(
        sector_used=sector,
        pe_view=pe_view,
        pb_view=pb_view,
        ps_view=ps_view,
        ev_ebitda_view=ev_ebitda_view,
        summary=summary,
    )


# ============================================================
# INDICADORES
# ============================================================

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss.ne(0), 100.0)
    rsi = rsi.where(avg_gain.ne(0), 0.0)
    return rsi.clip(lower=0, upper=100)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal_period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal = macd_line.ewm(span=signal_period, adjust=False, min_periods=signal_period).mean()
    hist = macd_line - signal
    return macd_line, signal, hist


def bollinger(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return rma(true_range(df), period)


def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
    low_min = df["low"].rolling(window=k_period, min_periods=k_period).min()
    high_max = df["high"].rolling(window=k_period, min_periods=k_period).max()
    denom = (high_max - low_min).replace(0, np.nan)
    k = 100 * (df["close"] - low_min) / denom
    d = k.rolling(window=d_period, min_periods=d_period).mean()
    return k.clip(0, 100), d.clip(0, 100)


def adx_wilder(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high = df["high"]
    low = df["low"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    atr = atr_wilder(df, period)
    plus_di = 100 * rma(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100 * rma(minus_dm, period) / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = rma(dx, period)
    return adx, plus_di, minus_di


def obv(df: pd.DataFrame) -> pd.Series:
    sign = np.sign(df["close"].diff().fillna(0))
    return (sign * df["volume"]).cumsum()


def local_extrema_zones(series: pd.Series, order: int = 5, merge_pct: float = 0.012) -> List[float]:
    values = series.values
    candidates: List[float] = []

    for i in range(order, len(values) - order):
        center = values[i]
        left = values[i - order:i]
        right = values[i + 1:i + order + 1]
        if np.isnan(center):
            continue
        if center >= np.nanmax(left) and center >= np.nanmax(right):
            candidates.append(float(center))
        elif center <= np.nanmin(left) and center <= np.nanmin(right):
            candidates.append(float(center))

    if not candidates:
        return []

    candidates = sorted(candidates)
    merged: List[List[float]] = [[candidates[0]]]

    for level in candidates[1:]:
        ref = float(np.mean(merged[-1]))
        if abs(level / ref - 1) <= merge_pct:
            merged[-1].append(level)
        else:
            merged.append([level])

    return [round(float(np.mean(cluster)), 2) for cluster in merged]


def detect_support_resistance(df: pd.DataFrame, current_price: float) -> Tuple[List[float], List[float]]:
    lows = local_extrema_zones(df["low"], order=5, merge_pct=0.012)
    highs = local_extrema_zones(df["high"], order=5, merge_pct=0.012)
    supports = sorted([x for x in lows if x < current_price])[-4:]
    resistances = sorted([x for x in highs if x > current_price])[:4]
    return supports, resistances


def detect_candlestick_patterns(df: pd.DataFrame) -> List[str]:
    if len(df) < 5:
        return ["Sin datos suficientes para patrones"]

    patterns: List[str] = []

    last = df.iloc[-1]
    prev = df.iloc[-2]
    prev2 = df.iloc[-3]
    recent = df["close"].iloc[-5:]

    o, h, l, c = map(float, [last["open"], last["high"], last["low"], last["close"]])
    po, pc = map(float, [prev["open"], prev["close"]])
    p2o, p2c = map(float, [prev2["open"], prev2["close"]])

    body = abs(c - o)
    rng = max(h - l, 1e-12)
    upper = h - max(o, c)
    lower = min(o, c) - l

    recent_down = recent.iloc[-1] < recent.iloc[0]
    recent_up = recent.iloc[-1] > recent.iloc[0]

    if body / rng <= 0.1:
        patterns.append("Doji (indecisión)")

    if lower >= 2 * max(body, 1e-12) and upper <= 0.35 * max(body, 1e-12) and recent_down:
        patterns.append("Martillo potencial (requiere confirmación)")
    if upper >= 2 * max(body, 1e-12) and lower <= 0.35 * max(body, 1e-12) and recent_up:
        patterns.append("Shooting star potencial (requiere confirmación)")

    prev_body = abs(pc - po)
    if c > o and pc < po and o <= pc and c >= po and body > prev_body:
        patterns.append("Envolvente alcista")
    if c < o and pc > po and o >= pc and c <= po and body > prev_body:
        patterns.append("Envolvente bajista")

    middle_small = abs(pc - po) <= 0.4 * abs(p2c - p2o)
    if p2c < p2o and middle_small and c > o and c >= (p2o + p2c) / 2:
        patterns.append("Estrella de la mañana potencial")
    if p2c > p2o and middle_small and c < o and c <= (p2o + p2c) / 2:
        patterns.append("Estrella de la tarde potencial")

    if not patterns:
        patterns.append("Sin patrón claro de alta convicción")

    return patterns


# ============================================================
# VALIDACIONES Y SNAPSHOT
# ============================================================

def validate_snapshot_dict(values: Dict[str, float]) -> List[str]:
    warnings: List[str] = []
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, (float, np.floating)) and (pd.isna(value) or not np.isfinite(value)):
            warnings.append(f"Indicador inválido o faltante: {key}")
    return warnings


def detect_volatility_regime(realized_vol_ratio: float, atr_pct: float) -> str:
    if pd.isna(realized_vol_ratio) or pd.isna(atr_pct):
        return "INDETERMINADO"
    if realized_vol_ratio >= 1.35 or atr_pct >= 5.5:
        return "ALTO"
    if realized_vol_ratio <= 0.80 and atr_pct <= 2.0:
        return "BAJO"
    return "NORMAL"


def count_consecutive_green_candles(df: pd.DataFrame) -> int:
    count = 0
    for _, row in df.iloc[::-1].iterrows():
        if row["close"] > row["open"]:
            count += 1
        else:
            break
    return count


def count_consecutive_up_closes(close: pd.Series) -> int:
    count = 0
    for i in range(len(close) - 1, 0, -1):
        if close.iloc[i] > close.iloc[i - 1]:
            count += 1
        else:
            break
    return count


def compute_extension_score(df: pd.DataFrame, price: float, ema21: float, atr14: float, rsi14: float, bb_pct: float) -> Tuple[int, str]:
    green = count_consecutive_green_candles(df.tail(10))
    up_closes = count_consecutive_up_closes(df["close"].tail(10))

    extension_points = 0
    if green >= 4:
        extension_points += 1
    if up_closes >= 4:
        extension_points += 1
    if price > ema21 + 1.5 * atr14:
        extension_points += 1
    if rsi14 >= 70:
        extension_points += 1
    if bb_pct >= 0.95:
        extension_points += 1

    if extension_points >= 4:
        return extension_points, "MUY EXTENDIDO"
    if extension_points >= 2:
        return extension_points, "EXTENDIDO"
    return extension_points, "NORMAL"


def build_technical_snapshot(df: pd.DataFrame) -> Tuple[TechnicalSnapshot, List[str]]:
    close = df["close"]

    sma20_s = sma(close, 20)
    sma50_s = sma(close, 50)
    sma200_s = sma(close, 200)
    ema9_s = ema(close, 9)
    ema21_s = ema(close, 21)
    rsi14_s = rsi_wilder(close, 14)
    macd_s, macd_signal_s, macd_hist_s = macd(close)
    bb_upper_s, bb_mid_s, bb_lower_s = bollinger(close, 20, 2.0)
    atr14_s = atr_wilder(df, 14)
    stoch_k_s, stoch_d_s = stochastic(df, 14, 3)
    adx14_s, plus_di_s, minus_di_s = adx_wilder(df, 14)
    obv_s = obv(df)

    log_returns = np.log(close / close.shift(1))
    realized_vol_20d_s = log_returns.rolling(20, min_periods=20).std(ddof=0) * np.sqrt(252) * 100
    realized_vol_126d_s = log_returns.rolling(126, min_periods=126).std(ddof=0) * np.sqrt(252) * 100

    price = float(close.iloc[-1])
    atr14 = float(atr14_s.iloc[-1])
    atr_pct = (atr14 / price) * 100 if price > 0 else np.nan
    bb_range = float(bb_upper_s.iloc[-1] - bb_lower_s.iloc[-1])
    bb_pct = 0.5 if abs(bb_range) < 1e-12 else float((price - bb_lower_s.iloc[-1]) / bb_range)

    vol_now = float(df["volume"].iloc[-1])
    vol_avg20 = float(df["volume"].tail(20).mean())
    vol_ratio = vol_now / vol_avg20 if vol_avg20 > 0 else np.nan

    dollar_vol_now = float(vol_now * price)
    dollar_vol_avg20 = float((df["close"].tail(20) * df["volume"].tail(20)).mean())
    zero_volume_days_60 = int((df["volume"].tail(60) <= 0).sum())

    realized_vol_20d = float(realized_vol_20d_s.iloc[-1])
    realized_vol_126d = float(realized_vol_126d_s.iloc[-1])
    realized_vol_ratio = realized_vol_20d / realized_vol_126d if realized_vol_126d > 0 else np.nan
    vol_regime = detect_volatility_regime(realized_vol_ratio, atr_pct)

    consecutive_green_candles = count_consecutive_green_candles(df.tail(10))
    consecutive_up_closes = count_consecutive_up_closes(close.tail(10))
    extension_score, stretch_label = compute_extension_score(
        df.tail(10),
        price,
        float(ema21_s.iloc[-1]),
        atr14,
        float(rsi14_s.iloc[-1]),
        bb_pct,
    )

    def ret(n: int) -> float:
        if len(close) <= n:
            return np.nan
        return float((close.iloc[-1] / close.iloc[-(n + 1)] - 1) * 100)

    snapshot = TechnicalSnapshot(
        price=price,
        sma20=float(sma20_s.iloc[-1]),
        sma50=float(sma50_s.iloc[-1]),
        sma200=float(sma200_s.iloc[-1]),
        ema9=float(ema9_s.iloc[-1]),
        ema21=float(ema21_s.iloc[-1]),
        rsi14=float(rsi14_s.iloc[-1]),
        macd=float(macd_s.iloc[-1]),
        macd_signal=float(macd_signal_s.iloc[-1]),
        macd_hist=float(macd_hist_s.iloc[-1]),
        bb_upper=float(bb_upper_s.iloc[-1]),
        bb_mid=float(bb_mid_s.iloc[-1]),
        bb_lower=float(bb_lower_s.iloc[-1]),
        bb_pct=float(bb_pct),
        atr14=atr14,
        atr_pct=float(atr_pct),
        stoch_k=float(stoch_k_s.iloc[-1]),
        stoch_d=float(stoch_d_s.iloc[-1]),
        adx14=float(adx14_s.iloc[-1]),
        plus_di=float(plus_di_s.iloc[-1]),
        minus_di=float(minus_di_s.iloc[-1]),
        obv=float(obv_s.iloc[-1]),
        obv_20ago=float(obv_s.iloc[-20]),
        vol_now=vol_now,
        vol_avg20=vol_avg20,
        vol_ratio=float(vol_ratio),
        dollar_vol_now=dollar_vol_now,
        dollar_vol_avg20=dollar_vol_avg20,
        zero_volume_days_60=zero_volume_days_60,
        realized_vol_20d=realized_vol_20d,
        realized_vol_126d=realized_vol_126d,
        realized_vol_ratio=float(realized_vol_ratio),
        vol_regime=vol_regime,
        high_52w=float(df["high"].tail(252).max()),
        low_52w=float(df["low"].tail(252).min()),
        ret_1d=ret(1),
        ret_1w=ret(5),
        ret_1m=ret(21),
        ret_3m=ret(63),
        ret_6m=ret(126),
        consecutive_green_candles=consecutive_green_candles,
        consecutive_up_closes=consecutive_up_closes,
        extension_score=extension_score,
        tactical_stretch_label=stretch_label,
    )

    warnings = validate_snapshot_dict(snapshot.__dict__)
    if snapshot.zero_volume_days_60 > 0:
        warnings.append(f"Hubo {snapshot.zero_volume_days_60} ruedas con volumen cero en los últimos 60 días.")
    return snapshot, warnings


# ============================================================
# SCORE
# ============================================================

def assess_liquidity_reliability(t: TechnicalSnapshot, quote_type: str) -> Tuple[str, bool, List[str]]:
    notes: List[str] = []
    strict = quote_type.lower() in {"equity", "etf"}

    if t.zero_volume_days_60 >= 3:
        notes.append("Múltiples ruedas recientes con volumen cero.")
    if t.dollar_vol_avg20 < (2_000_000 if strict else 500_000):
        notes.append("Promedio de volumen monetario bajo.")
    if t.vol_avg20 < (100_000 if strict else 10_000):
        notes.append("Promedio de volumen en unidades bajo.")
    if t.vol_ratio < 0.55:
        notes.append("La rueda actual opera bastante por debajo del promedio.")

    if len(notes) >= 3:
        return "BAJA", False, notes
    if len(notes) >= 1:
        return "MEDIA", True, notes
    return "ALTA", True, notes


def score_fundamentals(f: FundamentalSnapshot, rv: RelativeValuationSnapshot) -> Tuple[int, List[Tuple[str, str, int]]]:
    score = 0
    details: List[Tuple[str, str, int]] = []

    if f.roe is not None:
        if f.roe >= 0.15:
            score += 2
            details.append(("ROE sólido (>=15%)", "FUNDAMENTAL", +2))
        elif f.roe <= 0.05:
            score -= 1
            details.append(("ROE débil (<=5%)", "FUNDAMENTAL", -1))

    if f.profit_margin is not None:
        if f.profit_margin >= 0.10:
            score += 1
            details.append(("Margen neto saludable", "FUNDAMENTAL", +1))
        elif f.profit_margin < 0:
            score -= 2
            details.append(("Margen neto negativo", "FUNDAMENTAL", -2))

    if f.debt_to_equity is not None:
        if f.debt_to_equity > 200:
            score -= 2
            details.append(("Apalancamiento alto (D/E > 200)", "BALANCE", -2))
        elif f.debt_to_equity < 80:
            score += 1
            details.append(("Apalancamiento contenido", "BALANCE", +1))

    if f.current_ratio is not None:
        if f.current_ratio >= 1.2:
            score += 1
            details.append(("Liquidez corriente razonable", "BALANCE", +1))
        elif f.current_ratio < 1:
            score -= 1
            details.append(("Liquidez corriente ajustada", "BALANCE", -1))

    if f.revenue_growth is not None:
        if f.revenue_growth >= 0.10:
            score += 1
            details.append(("Crecimiento de ingresos saludable", "CRECIMIENTO", +1))
        elif f.revenue_growth < 0:
            score -= 1
            details.append(("Caída de ingresos", "CRECIMIENTO", -1))

    if f.earnings_growth is not None:
        if f.earnings_growth >= 0.10:
            score += 1
            details.append(("Crecimiento de ganancias saludable", "CRECIMIENTO", +1))
        elif f.earnings_growth < 0:
            score -= 1
            details.append(("Caída de ganancias", "CRECIMIENTO", -1))

    if f.free_cashflow is not None:
        if f.free_cashflow > 0:
            score += 1
            details.append(("Free cash flow positivo", "CAJA", +1))
        elif f.free_cashflow < 0:
            score -= 1
            details.append(("Free cash flow negativo", "CAJA", -1))

    # Valuación absoluta
    if f.trailing_pe is not None and f.trailing_pe > 0:
        if f.trailing_pe <= 15:
            score += 1
            details.append(("Trailing P/E moderado", "VALUACIÓN", +1))
        elif f.trailing_pe >= 35:
            score -= 1
            details.append(("Trailing P/E exigente", "VALUACIÓN", -1))

    # Valuación relativa sectorial
    for label, kind in [
        (rv.pe_view, "PE sectorial"),
        (rv.pb_view, "PB sectorial"),
        (rv.ps_view, "PS sectorial"),
        (rv.ev_ebitda_view, "EV/EBITDA sectorial"),
    ]:
        if label == "BARATA vs sector":
            score += 1
            details.append((f"{kind}: barata vs sector", "VALUACIÓN REL", +1))
        elif label == "CARA vs sector":
            score -= 1
            details.append((f"{kind}: cara vs sector", "VALUACIÓN REL", -1))

    score = max(-8, min(8, score))
    return score, details


def score_technicals(t: TechnicalSnapshot, tactical_signals_enabled: bool) -> Tuple[int, List[Tuple[str, str, int]]]:
    score = 0
    details: List[Tuple[str, str, int]] = []

    if t.price > t.sma200:
        score += 2
        details.append(("Precio por encima de SMA200", "TENDENCIA", +2))
    else:
        score -= 2
        details.append(("Precio por debajo de SMA200", "TENDENCIA", -2))

    if t.sma50 > t.sma200:
        score += 2
        details.append(("SMA50 por encima de SMA200", "ESTRUCTURA", +2))
    elif t.sma50 < t.sma200:
        score -= 2
        details.append(("SMA50 por debajo de SMA200", "ESTRUCTURA", -2))

    if t.ema9 > t.ema21 and t.price > t.ema21:
        score += 1
        details.append(("EMA9 > EMA21 con precio sobre EMA21", "TACTICAL", +1))
    elif t.ema9 < t.ema21 and t.price < t.ema21:
        score -= 1
        details.append(("EMA9 < EMA21 con precio bajo EMA21", "TACTICAL", -1))

    if 52 <= t.rsi14 <= 68:
        score += 2
        details.append((f"RSI {t.rsi14:.1f} en zona alcista saludable", "MOMENTUM", +2))
    elif 32 <= t.rsi14 < 45:
        score -= 1
        details.append((f"RSI {t.rsi14:.1f} en zona débil", "MOMENTUM", -1))
    elif t.rsi14 > 72:
        score -= 1
        details.append((f"RSI {t.rsi14:.1f} extendido al alza", "RIESGO TÁCTICO", -1))
    elif t.rsi14 < 28:
        score += 1
        details.append((f"RSI {t.rsi14:.1f} extendido a la baja", "REBOTE POSIBLE", +1))

    if t.macd > t.macd_signal and t.macd_hist > 0:
        score += 2
        details.append(("MACD confirmando momentum alcista", "MOMENTUM", +2))
    elif t.macd < t.macd_signal and t.macd_hist < 0:
        score -= 2
        details.append(("MACD confirmando momentum bajista", "MOMENTUM", -2))

    if t.adx14 >= 20:
        if t.plus_di > t.minus_di:
            score += 1
            details.append((f"ADX {t.adx14:.1f} con +DI > -DI", "FORTALEZA", +1))
        elif t.minus_di > t.plus_di:
            score -= 1
            details.append((f"ADX {t.adx14:.1f} con -DI > +DI", "FORTALEZA", -1))

    if tactical_signals_enabled:
        if t.bb_pct > 0.95:
            score -= 1
            details.append(("Precio muy cerca de banda superior", "EXTENSIÓN", -1))
        elif t.bb_pct < 0.05:
            score += 1
            details.append(("Precio muy cerca de banda inferior", "EXTENSIÓN", +1))

        if t.stoch_k < 20 and t.stoch_k > t.stoch_d:
            score += 1
            details.append(("Estocástico con giro alcista desde sobreventa", "OSCILADOR", +1))
        elif t.stoch_k > 80 and t.stoch_k < t.stoch_d:
            score -= 1
            details.append(("Estocástico con giro bajista desde sobrecompra", "OSCILADOR", -1))
    else:
        details.append(("Se excluyen señales tácticas por liquidez/volumen poco confiable", "LIQUIDEZ", 0))

    if t.vol_ratio >= 1.5 and t.ret_1d > 0:
        score += 1
        details.append((f"Volumen x{t.vol_ratio:.2f} en rueda positiva", "VOLUMEN", +1))
    elif t.vol_ratio >= 1.5 and t.ret_1d < 0:
        score -= 1
        details.append((f"Volumen x{t.vol_ratio:.2f} en rueda negativa", "VOLUMEN", -1))

    if t.obv > t.obv_20ago and t.ret_1m > 0:
        score += 1
        details.append(("OBV acompaña la suba de 1 mes", "FLUJO", +1))
    elif t.obv < t.obv_20ago and t.ret_1m < 0:
        score -= 1
        details.append(("OBV acompaña la baja de 1 mes", "FLUJO", -1))

    return score, details


def volatility_adjustment(t: TechnicalSnapshot) -> Tuple[int, List[Tuple[str, str, int]], str]:
    details: List[Tuple[str, str, int]] = []
    adj = 0

    if t.vol_regime == "ALTO":
        if t.adx14 < 20:
            adj -= 2
            details.append(("Volatilidad alta sin tendencia clara: baja convicción", "RÉGIMEN VOL", -2))
        else:
            adj -= 1
            details.append(("Volatilidad alta: exige prudencia táctica", "RÉGIMEN VOL", -1))
    elif t.vol_regime == "BAJO":
        if t.adx14 >= 20:
            adj += 1
            details.append(("Volatilidad baja con tendencia ordenada", "RÉGIMEN VOL", +1))
        else:
            details.append(("Volatilidad baja pero sin gran direccionalidad", "RÉGIMEN VOL", 0))
    else:
        details.append(("Régimen de volatilidad normal", "RÉGIMEN VOL", 0))

    return adj, details, t.vol_regime


def extension_adjustment(t: TechnicalSnapshot) -> Tuple[int, List[Tuple[str, str, int]], str]:
    details: List[Tuple[str, str, int]] = []
    adj = 0
    tactical_action = "SIN SEÑAL TÁCTICA ESPECIAL"

    if t.tactical_stretch_label == "MUY EXTENDIDO":
        adj -= 3
        details.append((f"Activo muy extendido ({t.consecutive_green_candles} velas verdes, RSI/BB/ATR exigidos)", "EXTENSIÓN TÁCTICA", -3))
        tactical_action = "ESPERAR PULLBACK / TOMAR GANANCIAS PARCIALES"
    elif t.tactical_stretch_label == "EXTENDIDO":
        adj -= 1
        details.append((f"Activo extendido ({t.consecutive_green_candles} velas verdes o distancia táctica alta)", "EXTENSIÓN TÁCTICA", -1))
        tactical_action = "NO PERSEGUIR PRECIO; MEJOR ESPERAR"
    else:
        details.append(("Sin sobreextensión táctica relevante", "EXTENSIÓN TÁCTICA", 0))

    return adj, details, tactical_action


def earnings_adjustment(e: EarningsSnapshot) -> Tuple[int, List[Tuple[str, str, int]]]:
    details: List[Tuple[str, str, int]] = []
    adj = 0

    if e.days_to_earnings is None:
        details.append(("Sin fecha de earnings confirmada", "EVENTO", 0))
    elif 0 <= e.days_to_earnings <= 7:
        adj -= 2
        details.append((f"Earnings muy cerca ({e.days_to_earnings} día/s): baja convicción táctica", "EVENTO", -2))
    elif 8 <= e.days_to_earnings <= 14:
        adj -= 1
        details.append((f"Earnings próximos ({e.days_to_earnings} día/s)", "EVENTO", -1))
    else:
        details.append(("Sin earnings cercanos", "EVENTO", 0))

    return adj, details


def build_scored_signal(meta: AssetMeta, e: EarningsSnapshot, f: FundamentalSnapshot, rv: RelativeValuationSnapshot, t: TechnicalSnapshot) -> ScoredSignal:
    liquidity_reliability, tactical_enabled, liquidity_notes = assess_liquidity_reliability(t, meta.quote_type)

    tech_score, tech_details = score_technicals(t, tactical_enabled)
    fund_score, fund_details = score_fundamentals(f, rv)
    vol_adj, vol_details, vol_regime = volatility_adjustment(t)
    ext_adj, ext_details, tactical_action = extension_adjustment(t)
    earn_adj, earn_details = earnings_adjustment(e)

    details: List[Tuple[str, str, int]] = []
    details.extend(tech_details)
    details.extend(fund_details)
    for note in liquidity_notes:
        details.append((note, "LIQUIDEZ", 0))
    details.extend(vol_details)
    details.extend(ext_details)
    details.extend(earn_details)

    total_score = tech_score + fund_score + vol_adj + ext_adj + earn_adj
    max_abs_score = 24

    confidence = "MEDIA"
    if liquidity_reliability == "BAJA" or vol_regime == "ALTO" or e.is_near:
        confidence = "BAJA"
    elif liquidity_reliability == "ALTA" and vol_regime in {"NORMAL", "BAJO"}:
        confidence = "ALTA"

    if total_score >= 9:
        bias = "ALCISTA FUERTE"
    elif total_score >= 3:
        bias = "ALCISTA"
    elif total_score <= -9:
        bias = "BAJISTA FUERTE"
    elif total_score <= -3:
        bias = "BAJISTA"
    else:
        bias = "NEUTRAL"

    # Frenos para no recomendar agresivamente algo extendido o cerca de earnings
    if t.tactical_stretch_label == "MUY EXTENDIDO" and bias == "ALCISTA FUERTE":
        bias = "ALCISTA"
    if e.is_near and bias == "ALCISTA FUERTE":
        bias = "ALCISTA"
    if liquidity_reliability == "BAJA" and bias == "ALCISTA FUERTE":
        bias = "ALCISTA"
    if liquidity_reliability == "BAJA" and bias == "BAJISTA FUERTE":
        bias = "BAJISTA"

    return ScoredSignal(
        score=int(total_score),
        max_abs_score=max_abs_score,
        bias=bias,
        confidence=confidence,
        details=details,
        tactical_signals_enabled=tactical_enabled,
        liquidity_reliability=liquidity_reliability,
        volatility_regime=vol_regime,
        tactical_action=tactical_action,
    )


# ============================================================
# RIESGO
# ============================================================

def build_risk_levels(t: TechnicalSnapshot) -> RiskLevels:
    atr = t.atr14
    price = t.price
    return RiskLevels(
        atr_stop_long=price - 2 * atr,
        atr_stop_short=price + 2 * atr,
        upside_1atr=price + atr,
        upside_2atr=price + 2 * atr,
        downside_1atr=price - atr,
        downside_2atr=price - 2 * atr,
        atr_pct=t.atr_pct,
    )


# ============================================================
# ANÁLISIS
# ============================================================

def analyze_ticker(ticker: str) -> AnalysisResult:
    ticker = ticker.upper().strip()
    if not ticker:
        raise ValueError("Ticker vacío.")

    df = fetch_price_data(ticker)
    meta = fetch_asset_meta(ticker)
    earnings = fetch_earnings_snapshot(ticker)
    fundamentals = build_fundamental_snapshot(meta)
    relative_valuation = build_relative_valuation(meta, fundamentals)
    technicals, warnings = build_technical_snapshot(df)
    score = build_scored_signal(meta, earnings, fundamentals, relative_valuation, technicals)
    supports, resistances = detect_support_resistance(df, technicals.price)
    patterns = detect_candlestick_patterns(df)
    risk = build_risk_levels(technicals)

    return AnalysisResult(
        meta=meta,
        earnings=earnings,
        fundamentals=fundamentals,
        relative_valuation=relative_valuation,
        technicals=technicals,
        score=score,
        supports=supports,
        resistances=resistances,
        patterns=patterns,
        risk=risk,
        warnings=warnings,
    )


# ============================================================
# REPORTE
# ============================================================

def print_returns(t: TechnicalSnapshot) -> None:
    section("Rendimiento")
    for label, value in [
        ("1 día", t.ret_1d),
        ("1 semana", t.ret_1w),
        ("1 mes", t.ret_1m),
        ("3 meses", t.ret_3m),
        ("6 meses", t.ret_6m),
    ]:
        color = Fore.GREEN if value >= 0 else Fore.RED
        print(f"    {label:<10} {color}{value:+.2f}%{Style.RESET_ALL}")


def print_moving_averages(t: TechnicalSnapshot) -> None:
    section("Medias y tendencia")
    for label, value in [("EMA 9", t.ema9), ("EMA 21", t.ema21), ("SMA 20", t.sma20), ("SMA 50", t.sma50), ("SMA 200", t.sma200)]:
        arrow = "↑" if t.price > value else "↓"
        color = Fore.GREEN if arrow == "↑" else Fore.RED
        print(f"    {label:<8} {Fore.CYAN}{value:>10.2f}{Style.RESET_ALL}   {color}{arrow}{Style.RESET_ALL}")


def print_oscillators(t: TechnicalSnapshot) -> None:
    section("Osciladores y momentum")
    rsi_color = Fore.GREEN if 45 <= t.rsi14 <= 70 else (Fore.RED if t.rsi14 > 70 else Fore.YELLOW)
    print(f"    RSI(14):              {rsi_color}{t.rsi14:.1f}{Style.RESET_ALL}")
    print(f"    MACD:                 Línea={t.macd:.4f}  Señal={t.macd_signal:.4f}  Hist={t.macd_hist:+.4f}")
    print(f"    Bollinger %B:         {t.bb_pct * 100:.1f}%")
    print(f"    Estocástico:          K={t.stoch_k:.1f}  D={t.stoch_d:.1f}")
    print(f"    ADX(14):              {t.adx14:.1f}   +DI={t.plus_di:.1f}   -DI={t.minus_di:.1f}")


def print_volume_volatility_extension(t: TechnicalSnapshot, score: ScoredSignal, currency: str) -> None:
    section("Volumen, liquidez, volatilidad y extensión")
    flow = "Acumulación" if t.obv > t.obv_20ago else "Distribución"
    flow_color = Fore.GREEN if flow == "Acumulación" else Fore.RED
    rel_color = Fore.GREEN if score.liquidity_reliability == "ALTA" else (Fore.YELLOW if score.liquidity_reliability == "MEDIA" else Fore.RED)
    reg_color = Fore.RED if score.volatility_regime == "ALTO" else (Fore.GREEN if score.volatility_regime == "BAJO" else Fore.CYAN)
    stretch_color = Fore.RED if t.tactical_stretch_label == "MUY EXTENDIDO" else (Fore.YELLOW if t.tactical_stretch_label == "EXTENDIDO" else Fore.GREEN)

    print(f"    Volumen actual:         {t.vol_now:,.0f}")
    print(f"    Volumen promedio20:     {t.vol_avg20:,.0f}")
    print(f"    Ratio volumen:          x{t.vol_ratio:.2f}")
    print(f"    Dollar volume prom20:   {format_large_number(t.dollar_vol_avg20, currency)}")
    print(f"    OBV:                    {flow_color}{flow}{Style.RESET_ALL}")
    print(f"    Confiabilidad liquidez: {rel_color}{score.liquidity_reliability}{Style.RESET_ALL}")
    print(f"    Señales tácticas:       {Fore.GREEN if score.tactical_signals_enabled else Fore.RED}{'ACTIVAS' if score.tactical_signals_enabled else 'EXCLUIDAS'}{Style.RESET_ALL}")
    print(f"    Volatilidad 20d:        {t.realized_vol_20d:.2f}% anualizada")
    print(f"    Volatilidad 126d:       {t.realized_vol_126d:.2f}% anualizada")
    print(f"    Ratio 20d/126d:         {t.realized_vol_ratio:.2f}")
    print(f"    Régimen vol.:           {reg_color}{score.volatility_regime}{Style.RESET_ALL}")
    print(f"    Velas verdes seguidas:  {t.consecutive_green_candles}")
    print(f"    Cierres al alza seg.:   {t.consecutive_up_closes}")
    print(f"    Extensión táctica:      {stretch_color}{t.tactical_stretch_label}{Style.RESET_ALL}")


def print_earnings(e: EarningsSnapshot) -> None:
    section("Calendario de earnings")
    color = Fore.RED if e.is_near else Fore.CYAN
    print(f"    Estado: {color}{e.label}{Style.RESET_ALL}")
    if e.next_earnings_date is not None:
        dt = e.next_earnings_date.tz_convert("UTC").strftime("%Y-%m-%d")
        print(f"    Próxima fecha estimada: {dt} UTC")


def print_fundamentals(f: FundamentalSnapshot, rv: RelativeValuationSnapshot, currency: str) -> None:
    section("Bloque fundamental")
    print(f"    Market Cap:            {format_large_number(f.market_cap, currency)}")
    print(f"    Enterprise Value:      {format_large_number(f.enterprise_value, currency)}")
    print(f"    Trailing P/E:          {f.trailing_pe:.2f}" if f.trailing_pe is not None else "    Trailing P/E:          N/D")
    print(f"    Forward P/E:           {f.forward_pe:.2f}" if f.forward_pe is not None else "    Forward P/E:           N/D")
    print(f"    PEG Ratio:             {f.peg_ratio:.2f}" if f.peg_ratio is not None else "    PEG Ratio:             N/D")
    print(f"    Price / Book:          {f.price_to_book:.2f}" if f.price_to_book is not None else "    Price / Book:          N/D")
    print(f"    Price / Sales:         {f.price_to_sales:.2f}" if f.price_to_sales is not None else "    Price / Sales:         N/D")
    print(f"    EV / EBITDA:           {f.ev_to_ebitda:.2f}" if f.ev_to_ebitda is not None else "    EV / EBITDA:           N/D")
    print(f"    Margen neto:           {format_pct(f.profit_margin)}")
    print(f"    Margen operativo:      {format_pct(f.operating_margin)}")
    print(f"    Margen bruto:          {format_pct(f.gross_margin)}")
    print(f"    ROE:                   {format_pct(f.roe)}")
    print(f"    ROA:                   {format_pct(f.roa)}")
    print(f"    Debt / Equity:         {f.debt_to_equity:.1f}" if f.debt_to_equity is not None else "    Debt / Equity:         N/D")
    print(f"    Current Ratio:         {f.current_ratio:.2f}" if f.current_ratio is not None else "    Current Ratio:         N/D")
    print(f"    Quick Ratio:           {f.quick_ratio:.2f}" if f.quick_ratio is not None else "    Quick Ratio:           N/D")
    print(f"    Revenue Growth:        {format_pct(f.revenue_growth)}")
    print(f"    Earnings Growth:       {format_pct(f.earnings_growth)}")
    print(f"    Free Cash Flow:        {format_large_number(f.free_cashflow, currency)}")
    print(f"    Operating Cash Flow:   {format_large_number(f.operating_cashflow, currency)}")
    print(f"    Dividend Yield:        {format_pct(f.dividend_yield)}")
    print(f"    Beta:                  {f.beta:.2f}" if f.beta is not None else "    Beta:                  N/D")
    print(f"    Target Mean Price:     {format_money(f.analyst_target_mean, currency)}")
    print("")
    print(f"    Valuación relativa vs {rv.sector_used}:")
    print(f"      - P/E:         {rv.pe_view}")
    print(f"      - Price/Book:  {rv.pb_view}")
    print(f"      - Price/Sales: {rv.ps_view}")
    print(f"      - EV/EBITDA:   {rv.ev_ebitda_view}")
    print(f"    Síntesis: {rv.summary}")


def print_levels(result: AnalysisResult) -> None:
    t = result.technicals
    section("Zonas técnicas")
    print(f"    Precio actual: {Fore.YELLOW}{t.price:,.2f}{Style.RESET_ALL}")

    if result.resistances:
        print("    Resistencias:")
        for level in result.resistances:
            dist = (level / t.price - 1) * 100
            print(f"      - {Fore.RED}{level:,.2f}{Style.RESET_ALL}  ({dist:+.1f}%)")
    else:
        print("    Resistencias: N/D")

    if result.supports:
        print("    Soportes:")
        for level in reversed(result.supports):
            dist = (level / t.price - 1) * 100
            print(f"      - {Fore.GREEN}{level:,.2f}{Style.RESET_ALL}  ({dist:+.1f}%)")
    else:
        print("    Soportes: N/D")


def print_patterns(patterns: List[str]) -> None:
    section("Patrones de velas")
    print("    Nota: observación contextual, no gatillo único.")
    for p in patterns:
        print(f"      • {Fore.YELLOW}{p}{Style.RESET_ALL}")


def print_score(score: ScoredSignal) -> None:
    section("Síntesis del sesgo agregado")
    print(f"    Sesgo agregado:    {signal_badge(score.bias)}")
    print(f"    Confianza:         {Fore.CYAN}{score.confidence}{Style.RESET_ALL}")
    print(f"    Score:             {Fore.CYAN}{score.score:+d}{Style.RESET_ALL} / ±{score.max_abs_score}")
    print(f"    Liquidez:          {score.liquidity_reliability}")
    print(f"    Régimen vol.:      {score.volatility_regime}")
    print(f"    Acción táctica:    {Fore.YELLOW}{score.tactical_action}{Style.RESET_ALL}")
    print("\n    Desglose:")
    for desc, kind, pts in score.details:
        if pts > 0:
            color, sign = Fore.GREEN, "▲"
        elif pts < 0:
            color, sign = Fore.RED, "▼"
        else:
            color, sign = Fore.YELLOW, "•"
        pts_txt = f"({pts:+d})" if pts != 0 else "(0)"
        print(f"      {color}{sign}{Style.RESET_ALL} {desc:<60} {color}{kind} {pts_txt}{Style.RESET_ALL}")


def print_risk(risk: RiskLevels, currency: str) -> None:
    section("Riesgo y niveles ATR")
    print("    Son referencias técnicas de invalidación/extensión, no órdenes automáticas.")
    print(f"    ATR(14):                 {risk.atr_pct:.2f}% del precio")
    print(f"    Inval. long (2x ATR):    {format_money(risk.atr_stop_long, currency)}")
    print(f"    Inval. short (2x ATR):   {format_money(risk.atr_stop_short, currency)}")
    print(f"    Objetivo +1 ATR:         {format_money(risk.upside_1atr, currency)}")
    print(f"    Objetivo +2 ATR:         {format_money(risk.upside_2atr, currency)}")
    print(f"    Objetivo -1 ATR:         {format_money(risk.downside_1atr, currency)}")
    print(f"    Objetivo -2 ATR:         {format_money(risk.downside_2atr, currency)}")


def print_warnings(warnings: List[str]) -> None:
    if not warnings:
        return
    section("Advertencias de calidad")
    for w in warnings:
        warn(w)


def print_narrative(result: AnalysisResult) -> None:
    t = result.technicals
    score = result.score
    rv = result.relative_valuation
    e = result.earnings

    section("Lectura interpretativa")
    trend = "alcista" if t.price > t.sma200 else "bajista"
    strength = "fuerte" if t.adx14 >= 25 else ("moderada" if t.adx14 >= 20 else "débil")

    print(f"    La estructura técnica principal es {trend} frente a SMA200.")
    print(f"    La fuerza de tendencia medida por ADX es {strength} ({t.adx14:.1f}).")

    if t.tactical_stretch_label == "MUY EXTENDIDO":
        print("    Aunque el sesgo de fondo pueda seguir alcista, la suba luce muy estirada en el corto plazo.")
        print("    Eso no garantiza caída inmediata, pero sí aumenta la probabilidad de pausa, pullback o toma de ganancias.")
    elif t.tactical_stretch_label == "EXTENDIDO":
        print("    El activo muestra cierta extensión táctica: conviene no perseguir precio demasiado arriba.")
    else:
        print("    No se observa una sobreextensión táctica severa.")

    if e.is_near:
        print("    Además, hay earnings cerca. Antes de resultados, la señal técnica suele perder confiabilidad táctica.")
    else:
        print("    No hay earnings muy próximos según los datos disponibles.")

    print(f"    En valuación relativa, la lectura es: {rv.summary}")
    print(f"    Con todo eso, el sesgo agregado actual es {score.bias.lower()} con confianza {score.confidence.lower()}.")


def render_report(result: AnalysisResult) -> None:
    m = result.meta
    f = result.fundamentals
    t = result.technicals

    header()
    print(f"  {Fore.WHITE}Activo:{Style.RESET_ALL}      {Fore.YELLOW}{m.long_name}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Ticker:{Style.RESET_ALL}      {Fore.CYAN}{m.ticker}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Mercado:{Style.RESET_ALL}     {m.exchange}")
    print(f"  {Fore.WHITE}Sector:{Style.RESET_ALL}      {m.sector}")
    print(f"  {Fore.WHITE}Industria:{Style.RESET_ALL}   {m.industry}")
    print(f"  {Fore.WHITE}Tipo:{Style.RESET_ALL}        {m.quote_type}")
    print(f"  {Fore.WHITE}Precio:{Style.RESET_ALL}      {Fore.GREEN}{format_money(t.price, m.currency)}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Rango 52w:{Style.RESET_ALL}   {format_money(t.low_52w, m.currency)}  —  {format_money(t.high_52w, m.currency)}")
    if f.analyst_target_mean is not None and t.price > 0:
        upside = (f.analyst_target_mean / t.price - 1) * 100
        print(f"  {Fore.WHITE}Target mean:{Style.RESET_ALL} {format_money(f.analyst_target_mean, m.currency)} ({upside:+.1f}%)")

    print_returns(t)
    print_moving_averages(t)
    print_oscillators(t)
    print_volume_volatility_extension(t, result.score, m.currency)
    print_earnings(result.earnings)
    print_fundamentals(result.fundamentals, result.relative_valuation, m.currency)
    print_levels(result)
    print_patterns(result.patterns)
    print_score(result.score)
    print_risk(result.risk, m.currency)
    print_warnings(result.warnings)
    print_narrative(result)

    print(f"\n{Fore.CYAN}{'═' * 86}{Style.RESET_ALL}")
    print("  Este reporte describe un sesgo de inversión usando técnico, fundamental, eventos y filtros tácticos.")
    print("  No reemplaza análisis de negocio, valuación profunda, calendario oficial de resultados ni gestión de riesgo.\n")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    header("ANALIZADOR TÉCNICO + FUNDAMENTAL — EVENTOS, VALUACIÓN Y EXTENSIÓN")
    print("  Dependencias requeridas: yfinance, pandas, numpy, colorama")
    print("  Recomendación: usar entorno virtual y requirements.txt\n")

    while True:
        ticker = input("Ticker (o 'salir'): ").strip()
        if ticker.lower() in {"salir", "exit", "q"}:
            print("\nHasta luego.")
            return

        try:
            result = analyze_ticker(ticker)
            render_report(result)
        except KeyboardInterrupt:
            print("\nInterrumpido por el usuario.")
            return
        except Exception as e:
            err(str(e))


if __name__ == "__main__":
    main()
