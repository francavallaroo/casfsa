from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
import importlib.util
import sys
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parent.parent
ANALYZER_PATH = ROOT / "analizador_inversion_plus_v2.py"


def _load_analyzer_module():
    module_name = "investment_analyzer"
    spec = importlib.util.spec_from_file_location(module_name, ANALYZER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar el analizador desde {ANALYZER_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


analyzer = _load_analyzer_module()


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {k: to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return value


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss.ne(0), 100.0)
    rsi = rsi.where(avg_gain.ne(0), 0.0)
    return rsi.clip(lower=0, upper=100)


class AnalyzeRequest(BaseModel):
    ticker: str


app = FastAPI(
    title="Investment Analyzer API",
    description="API para análisis técnico + fundamental de inversión",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    ticker = req.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker vacío.")

    try:
        result = analyzer.analyze_ticker(ticker)
        return to_jsonable(result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/history/{ticker}")
def history(ticker: str, period: str = "12mo", interval: str = "1d"):
    ticker = ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker vacío.")

    try:
        df = analyzer.fetch_price_data(ticker, period=period, interval=interval).copy()
        df = df.rename(columns=str.lower)
        df["rsi14"] = rsi_wilder(df["close"], 14)

        payload = []
        for idx, row in df.iterrows():
            ts = pd.Timestamp(idx)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)

            payload.append(
                {
                    "time": ts.strftime("%Y-%m-%d"),
                    "open": round(float(row["open"]), 4),
                    "high": round(float(row["high"]), 4),
                    "low": round(float(row["low"]), 4),
                    "close": round(float(row["close"]), 4),
                    "volume": round(float(row["volume"]), 0),
                    "rsi14": None if pd.isna(row["rsi14"]) else round(float(row["rsi14"]), 2),
                }
            )

        return {"ticker": ticker, "period": period, "interval": interval, "bars": payload}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
