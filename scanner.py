import json, math, time, datetime, requests
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------- CONFIG ----------------
BASE_BODY_RATIO      = 0.30
MIN_BASE, MAX_BASE   = 1, 6
SMALL_ZONE_ATR_MULT  = 1.5
ATR_LEN              = 14
RR_MIN               = 2.0
BREAKOUT_LOOKBACK    = 20
TIMEFRAMES           = ["W", "M"]
REQUEST_SLEEP        = 0.4
SYMBOLS_FILE         = Path("data/kmi_symbols.txt")
OUT_DIR              = Path("output")

# ---------------- DATA ----------------
def fetch_eod(symbol):
    import psxdata
    raw = psxdata.stocks(symbol)
    if raw is None or raw.empty:
        raise ValueError("No historical prices returned")
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex) or df.index.name == "date":
            df = df.reset_index()
            df.columns = [str(c).strip().lower() for c in df.columns]
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing historical fields: {missing}")
    df = df[required].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in required[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    valid = ((df[["open", "high", "low", "close"]] > 0).all(axis=1)
             & (df["volume"] >= 0)
             & (df["high"] >= df[["open", "close", "low"]].max(axis=1))
             & (df["low"] <= df[["open", "close", "high"]].min(axis=1)))
    df = df.loc[valid].drop_duplicates("date", keep="last").set_index("date").sort_index()
    if df.empty:
        raise ValueError("No valid OHLCV bars returned")
    return df

def resample(df, tf):
    rule = "W-FRI" if tf == "W" else "ME"
    return pd.DataFrame({
        "open":   df["open"].resample(rule).first(),
        "high":   df["high"].resample(rule).max(),
        "low":    df["low"].resample(rule).min(),
        "close":  df["close"].resample(rule).last(),
        "volume": df["volume"].resample(rule).sum(),
    }).dropna()

def atr_series(df, n=ATR_LEN):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def is_small_body(row):
    rng  = row["high"] - row["low"]
    body = abs(row["close"] - row["open"])
    return rng > 0 and (body / rng) <= BASE_BODY_RATIO

def detect_zones(df, tf, kind):
    zones, atr = [], atr_series(df)
    n, i = len(df), 5
    while i < n:
        if not is_small_body(df.iloc[i]):
            i += 1; continue
        if kind == "DZ" and df["close"].iloc[i] >= df["close"].iloc[i-5]:
            i += 1; continue
        if kind == "SZ" and df["close"].iloc[i] <= df["close"].iloc[i-5]:
            i += 1; continue
        j = i
        while j < n and (j-i) < MAX_BASE and is_small_body(df.iloc[j]):
            j += 1
        cl = df.iloc[i:j]
        avg_ratio = (np.abs(cl["close"]-cl["open"]) /
                     (cl["high"]-cl["low"]).replace(0, np.nan)).mean()
        w2w = bool(avg_ratio <= BASE_BODY_RATIO)
        if kind == "DZ":
            prox = cl["high"].max() if w2w else np.maximum(cl["open"], cl["close"]).max()
            dist = cl["low"].min()
            broken = (df["close"].iloc[j:] < dist).any()
        else:
            prox = cl["low"].min() if w2w else np.minimum(cl["open"], cl["close"]).min()
            dist = cl["high"].max()
            broken = (df["close"].iloc[j:] > dist).any()
        if not broken:
            a = atr.iloc[min(j-1, len(atr)-1)]
            height = abs(dist - prox)
            small = (not math.isnan(a)) and height <= SMALL_ZONE_ATR_MULT * a
            zones.append(dict(tf=tf, kind=kind, formed_idx=j-1, formed=str(df.index[j-1].date()),
                              prox=float(prox), dist=float(dist), height=float(height),
                              base_candles=len(cl), wick_to_wick=w2w, small=bool(small)))
        i = j
    return zones

def nearest_dz_below(zones, price):
    cand = [z for z in zones if z["prox"] <= price]
    return sorted(cand, key=lambda z: price - z["prox"])[0] if cand else None

def nearest_sz_above(zones, price):
    cand = [z for z in zones if z["prox"] >= price]
    return sorted(cand, key=lambda z: z["prox"] - price)[0] if cand else None

def near_dz(zones, price, tol=0.05):
    cand = [z for z in zones if z["dist"] <= price <= z["prox"]*(1+tol)]
    return sorted(cand, key=lambda z: abs(price - z["prox"]))[0] if cand else None

# ---------------- STRATEGIES ----------------

# L1 — DZ Direct Entry (RR >= 2)
def strat_L1(symbol, tf, df, dz, sz):
    out, price = [], float(df["close"].iloc[-1])
    d, s = nearest_dz_below(dz, price), nearest_sz_above(sz, price)
    if not d or not s: return out
    entry, stop, target = d["prox"], d["dist"], s["prox"]
    if entry <= stop: return out
    rr = (target - entry) / (entry - stop)
    if d["small"] and rr >= RR_MIN:
        out.append({"symbol": symbol, "tf": tf, "entry": entry, "stop": stop, "target": target,
                    "rr": round(rr, 2), "dz_proximal": entry, "dz_distal": stop,
                    "sz_target": target, "zone_height": round(d["height"], 4),
                    "small": d["small"], "base_candles": d["base_candles"],
                    "wick_to_wick": d["wick_to_wick"],
                    "distance_pct": round((entry - price) / price * 100, 2),
                    "formed": d["formed"], "note": "direct entry candidate"})
    return out

# L2 — DZ RR < 2 / not small / no SZ -> manual
def strat_L2(symbol, tf, df, dz, sz):
    out, price = [], float(df["close"].iloc[-1])
    d = nearest_dz_below(dz, price)
    if not d: return out
    s = nearest_sz_above(sz, price)
    entry, stop = d["prox"], d["dist"]
    if entry <= stop: return out
    target = s["prox"] if s else None
    rr = ((target - entry) / (entry - stop)) if target else None
    if d["small"] and rr is not None and rr < RR_MIN:
        note = "RR<2: manual/deeper/confirmation"
    elif not d["small"]:
        note = "zone not small: manual review"
    elif s is None:
        note = "no opposing SZ above: manual"
    else:
        return out
    out.append({"symbol": symbol, "tf": tf, "entry": entry, "stop": stop, "target": target,
                "rr": None if rr is None else round(rr, 2),
                "dz_proximal": entry, "dz_distal": stop, "sz_target": target,
                "zone_height": round(d["height"], 4), "small": d["small"],
                "base_candles": d["base_candles"], "wick_to_wick": d["wick_to_wick"],
                "distance_pct": round((entry - price) / price * 100, 2),
                "formed": d["formed"], "note": note})
    return out

# L3 — Bullish engulfing in/near DZ
def strat_L3(symbol, tf, df, dz, sz):
    out = []
    if len(df) < 2: return out
    price = float(df["close"].iloc[-1])
    d = near_dz(dz, price)
    if not d: return out
    p, c = df.iloc[-2], df.iloc[-1]
    engulf = (c["close"] > c["open"] and p["close"] < p["open"]
              and c["open"] <= p["close"] and c["close"] >= p["open"]
              and c["low"] <= d["prox"] and c["high"] >= d["dist"])
    if engulf:
        out.append({"symbol": symbol, "tf": tf, "entry": d["prox"], "stop": d["dist"],
                    "target": None, "rr": None, "dz_proximal": d["prox"], "dz_distal": d["dist"],
                    "note": "bullish engulfing in/near DZ: manual deeper entry"})
    return out

# L4 — Price touched DZ / wait confirmation
def strat_L4(symbol, tf, df, dz, sz):
    out = []
    if len(df) < 1: return out
    last = df.iloc[-1]
    price = float(last["close"])
    d = near_dz(dz, price)
    if d and last["low"] <= d["prox"] and last["close"] >= d["dist"]:
        out.append({"symbol": symbol, "tf": tf, "entry": d["prox"], "stop": d["dist"],
                    "target": None, "rr": None, "dz_proximal": d["prox"], "dz_distal": d["dist"],
                    "note": "price touched DZ: wait confirmation"})
    return out

# L5 — Trendline breakout
def strat_L5(symbol, tf, df, dz, sz):
    out = []
    if len(df) < BREAKOUT_LOOKBACK + 2: return out
    y = df["high"].iloc[-BREAKOUT_LOOKBACK-1:-1].values.astype(float)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    line_now  = slope * len(y) + intercept
    line_prev = slope * (len(y) - 1) + intercept
    c, p = df.iloc[-1], df.iloc[-2]
    if slope < 0 and c["close"] > line_now and p["close"] <= line_prev and c["volume"] > p["volume"]:
        out.append({"symbol": symbol, "tf": tf, "entry": round(float(line_now), 4),
                    "stop": None, "target": None, "rr": None,
                    "note": "trendline auto-candidate breakout; verify visually"})
    return out

# L6 — Rectangle breakout
def strat_L6(symbol, tf, df, dz, sz):
    out = []
    if len(df) < BREAKOUT_LOOKBACK + 2: return out
    level = float(df["high"].iloc[-BREAKOUT_LOOKBACK-1:-1].max())
    c, p = df.iloc[-1], df.iloc[-2]
    if c["close"] > level and p["close"] <= level and c["volume"] > p["volume"]:
        out.append({"symbol": symbol, "tf": tf, "entry": round(level, 4),
                    "stop": None, "target": None, "rr": None,
                    "breakout_level": round(level, 4),
                    "note": "rectangle breakout close + vol>prev"})
    return out

# L7 — False breakout filter
def strat_L7(symbol, tf, df, dz, sz):
    out = []
    if len(df) < BREAKOUT_LOOKBACK + 2: return out
    level = float(df["high"].iloc[-BREAKOUT_LOOKBACK-2:-2].max())
    c, p = df.iloc[-1], df.iloc[-2]
    if p["close"] > level and c["close"] < level:
        out.append({"symbol": symbol, "tf": tf, "entry": round(level, 4),
                    "stop": None, "target": None, "rr": None,
                    "note": "close back below breakout level: false breakout filter"})
    return out

STRATEGIES = {"L1": strat_L1, "L2": strat_L2, "L3": strat_L3, "L4": strat_L4,
              "L5": strat_L5, "L6": strat_L6, "L7": strat_L7}

# ---------------- MAIN ----------------
def main():
    symbols = [s.strip().upper() for s in SYMBOLS_FILE.read_text().splitlines()
               if s.strip() and not s.startswith("#")]
    OUT_DIR.mkdir(exist_ok=True)
    lists = {k: [] for k in STRATEGIES}
    errors = []
    processed = 0
    for s in symbols:
        try:
            eod = fetch_eod(s)
            for tf in TIMEFRAMES:
                df = resample(eod, tf)
                if len(df) < 30: continue
                dz = detect_zones(df, tf, "DZ")
                sz = detect_zones(df, tf, "SZ")
                for k, fn in STRATEGIES.items():
                    for row in fn(s, tf, df, dz, sz):
                        row["list"] = k
                        lists[k].append(row)
            processed += 1
        except Exception as e:
            errors.append({"symbol": s, "error": str(e)})
        finally:
            time.sleep(REQUEST_SLEEP)
    if not processed:
        print("No stocks processed successfully:", json.dumps(errors))
        raise RuntimeError("All stock histories failed; existing output retained")
    now = datetime.datetime.utcnow().isoformat() + "Z"
    counts = {}
    for k, rows in lists.items():
        counts[k] = len(rows)
        (OUT_DIR / f"{k}.json").write_text(json.dumps(
            {"generated_at": now, "list": k, "count": len(rows), "rows": rows}, indent=2))
    (OUT_DIR / "scan_meta.json").write_text(json.dumps(
        {"generated_at": now, "symbols": len(symbols), "processed": processed, "failed": len(errors), "counts": counts, "errors": errors}, indent=2))
    print("Done", counts, "errors", len(errors))

if __name__ == "__main__":
    main()
