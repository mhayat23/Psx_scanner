"""Book-based screening rules. Zones and visual patterns use documented heuristics."""
import numpy as np
import pandas as pd
from scanner import (ATR_LEN, RR_MIN, STRATEGIES, atr_series, detect_zones, resample)

PIVOT_SPAN = 2
PATTERN_LOOKBACK = 60
WICK_MAX = 0.20
ENGULF_MIN = 0.70
DEPARTURE_ATR = 1.5
TOUCH_ATR = 0.20
PRICE_BUFFER = 0.01  # Indicative only. Check the instrument's actual tick size.


def upper_wick_fraction(c):
    width = float(c["high"] - c["low"])
    return float(c["high"] - max(c["open"], c["close"])) / width if width > 0 else float("inf")


def qualified_zones(bars, tf, kind):
    if len(bars) < ATR_LEN + 6:
        return []
    atr = atr_series(bars)
    result = []
    for z in detect_zones(bars, tf, kind):
        i = z["formed_idx"]
        a = float(atr.iloc[i])
        if not np.isfinite(a) or a <= 0:
            continue
        after = bars.iloc[i+1:i+4]
        departure = ((after["close"] - z["prox"]) if kind == "DZ"
                     else (z["prox"] - after["close"]))
        exits = np.flatnonzero(departure.to_numpy() > 0)
        if not len(exits):
            continue
        exit_pos = int(exits[0])
        strength = float(departure.max()) / a
        later = bars.iloc[i+2+exit_pos:]
        lo, hi = sorted((z["prox"], z["dist"]))
        overlap = ((later["high"] >= lo) & (later["low"] <= hi))
        visits = int((overlap & ~overlap.shift(fill_value=False)).sum())
        result.append(dict(z, strong=strength >= DEPARTURE_ATR,
                           fresh=visits == 0, visits=visits,
                           departure_atr=round(strength, 2)))
    return result


def aggregate_history(daily, tf, before):
    prior = daily.loc[daily.index < before]
    if prior.empty:
        return pd.DataFrame()
    if tf == "Q":
        return prior.resample("QE").agg({"open": "first", "high": "max",
            "low": "min", "close": "last", "volume": "sum"}).dropna()
    bars = resample(prior, tf)
    return bars.loc[bars.index < before]


def zone_context(daily, tf, signal_day, kind):
    freq = "W-FRI" if tf == "W" else "M"
    start = pd.Timestamp(signal_day).to_period(freq).start_time
    month_start = pd.Timestamp(signal_day).to_period("M").start_time
    quarter_start = pd.Timestamp(signal_day).to_period("Q").start_time
    frames = {"W": start, "M": month_start, "Q": quarter_start}
    zones = []
    available = True
    for frame, cutoff in frames.items():
        hist = aggregate_history(daily, frame, cutoff)
        if len(hist) < (30 if frame == "M" else ATR_LEN + 6):
            if frame == "M":
                available = False
            continue
        zones.extend(qualified_zones(hist, frame, kind))
    return zones, available


def in_supply(price, zones, monthly_only=False):
    return any((not monthly_only or z["tf"] == "M")
               and min(z["prox"], z["dist"]) <= price <= max(z["prox"], z["dist"])
               for z in zones)


def first_supply(price, zones):
    candidates = [z for z in zones if z["strong"] and z["prox"] > price]
    return min(candidates, key=lambda z: z["prox"], default=None)


def pivots(values, high=True, span=PIVOT_SPAN):
    result = []
    for i in range(span, len(values)-span):
        left, right = values[i-span:i], values[i+1:i+span+1]
        if ((values[i] > max(left) and values[i] > max(right)) if high else
                (values[i] < min(left) and values[i] < min(right))):
            result.append(i)
    return result


def pattern_tolerance(history):
    a = atr_series(history).iloc[-1]
    return max(float(history["close"].iloc[-1]) * 0.005,
               TOUCH_ATR * float(a) if np.isfinite(a) else 0.0)


def trend_level(history):
    h = history.tail(PATTERN_LOOKBACK).reset_index(drop=True)
    if len(h) < 12:
        return None
    highs = h["high"].to_numpy(dtype=float)
    points = pivots(highs)
    tol = pattern_tolerance(history)
    choices = []
    for a in points:
        for b in points:
            if b <= a:
                continue
            slope = (highs[b]-highs[a])/(b-a)
            if slope >= 0:
                continue
            line = highs[a] + slope*(np.arange(len(h))-a)
            touches = sum(abs(highs[p]-line[p]) <= tol for p in points if p >= a)
            if touches < 3 or np.any(highs[a:] > line[a:]+tol):
                continue
            level = float(highs[a] + slope*(len(h)-a))
            if float(h["close"].iloc[-1]) <= level-slope+tol:
                choices.append((touches, b, level))
    return max(choices)[2] if choices else None


def rectangle_level(history):
    h = history.tail(PATTERN_LOOKBACK).reset_index(drop=True)
    if len(h) < 12:
        return None
    highs, lows = h["high"].to_numpy(), h["low"].to_numpy()
    hp, lp = pivots(highs), pivots(lows, False)
    tol = pattern_tolerance(history)
    choices = []
    for high_seed in hp:
        resistance = float(highs[high_seed])
        tops = [p for p in hp if abs(highs[p]-resistance) <= tol]
        if len(tops) < 2:
            continue
        for low_seed in lp:
            support = float(lows[low_seed])
            bottoms = [p for p in lp if abs(lows[p]-support) <= tol]
            if len(bottoms) < 2 or resistance-support <= 2*tol:
                continue
            start = min(tops + bottoms)
            if (highs[start:] > resistance+tol).any() or (lows[start:] < support-tol).any():
                continue
            turns = sorted([(p, "H") for p in tops] + [(p, "L") for p in bottoms])
            alternations = 1 + sum(turns[i][1] != turns[i-1][1] for i in range(1, len(turns)))
            if alternations < 4 or float(h["close"].iloc[-1]) > resistance+tol:
                continue
            choices.append((alternations, start, resistance))
    return max(choices)[2] if choices else None


def breakout_levels(bars):
    if len(bars) < 15:
        return {}
    hist, c = bars.iloc[:-1], bars.iloc[-1]
    if (c["close"] <= c["open"] or c["volume"] <= hist["volume"].iloc[-1]
            or upper_wick_fraction(c) > WICK_MAX):
        return {}
    tol = pattern_tolerance(hist)
    out = {}
    for key, fn in (("L5", trend_level), ("L6", rectangle_level)):
        level = fn(hist)
        if level is not None and hist["close"].iloc[-1] <= level+tol and c["close"] > level+tol:
            out[key] = level
    return out


def breakout_trade(symbol, tf, bars, supply, available, day):
    out = {"L5": [], "L6": []}
    if not available:
        return out
    c = bars.iloc[-1]
    close = float(c["close"])
    # Both weekly and monthly signals are excluded inside active supply.
    if in_supply(close, supply):
        return out
    target_zone = first_supply(close, supply)
    if target_zone is None:
        return out
    entry, stop = close + PRICE_BUFFER, float(c["low"]) - PRICE_BUFFER
    target = float(target_zone["prox"])
    if stop <= 0 or entry <= stop or target <= entry:
        return out
    rr = (target-entry)/(entry-stop)
    if rr < RR_MIN:
        return out
    for key, level in breakout_levels(bars).items():
        out[key].append({"symbol": symbol, "tf": tf, "entry": round(entry, 4),
            "stop": round(stop, 4), "target": round(target, 4), "rr": round(rr, 2),
            "breakout_level": round(level, 4), "candle_closed": str(day.date()),
            "monthly_supply_checked": True, "target_tf": target_zone["tf"],
            "note": "Latest closed breakout. Indicative entry above close, stop below candle low."})
    return out


def book_setups(symbol, tf, bars, daily, day):
    out = {k: [] for k in STRATEGIES}
    supply, available = zone_context(daily, tf, day, "SZ")
    demand, _ = zone_context(daily, tf, day, "DZ")
    out.update(breakout_trade(symbol, tf, bars, supply, available, day))
    c, p = bars.iloc[-1], bars.iloc[-2]
    close = float(c["close"])
    candidates = [z for z in demand if z["strong"] and z["fresh"]
                  and z["dist"] <= close <= z["prox"]*1.05]
    d = min(candidates, key=lambda z: abs(close-z["prox"]), default=None)
    s = first_supply(d["prox"] if d else close, supply)
    def add(key, entry, stop, target, note, zone=None, status="watchlist"):
        rr = ((target-entry)/(entry-stop)
              if target is not None and entry > stop else None)
        out[key].append({"symbol": symbol, "tf": tf, "entry": round(entry, 4),
            "stop": round(stop, 4), "target": round(target, 4) if target is not None else None,
            "rr": round(rr, 2) if rr is not None else None,
            "candle_closed": str(day.date()), "note": note, "status": status,
            "zone_tf": zone["tf"] if zone else None,
            "formed": zone["formed"] if zone else None})
    if d:
        entry, stop = d["prox"], d["dist"]-PRICE_BUFFER
        target = s["prox"] if s else None
        rr = (target-entry)/(entry-stop) if target is not None and entry > stop else 0
        if d["small"] and rr >= RR_MIN:
            add("L1", entry, stop, target, "Fresh strong demand, direct entry watchlist", d)
        else:
            deeper = min(entry, (target + RR_MIN*stop)/(1+RR_MIN)) if target else None
            if deeper is not None and d["dist"] < deeper < entry:
                add("L2", deeper, stop, target, "Deeper entry watchlist, wait for price", d)
            else:
                add("L2", entry, stop, target, "Manual review, no confirmed 2R entry", d, "manual")
        body = float(c["close"]-c["open"])
        prev_body = float(p["open"]-p["close"])
        overlap = max(0.0, min(c["close"], p["open"])-max(c["open"], p["close"]))
        touches = c["low"] <= d["prox"] and c["high"] >= d["dist"]
        engulf = (body > 0 and prev_body > 0 and overlap/prev_body >= ENGULF_MIN
                  and upper_wick_fraction(c) <= WICK_MAX and touches
                  and body >= 0.5*(c["high"]-c["low"])
                  and prev_body >= 0.5*(p["high"]-p["low"]))
        if engulf:
            add("L3", float(c["close"])+PRICE_BUFFER,
                min(float(c["low"]), float(p["low"]))-PRICE_BUFFER, target,
                "Engulfing watchlist, wait for a later move above the green close", d)
        elif touches and c["close"] >= d["dist"]:
            add("L4", entry, stop, target, "Demand reaction, wait for confirmation", d)
    if len(bars) >= 17:
        for key, level in breakout_levels(bars.iloc[:-1]).items():
            if close < level:
                add("L7", level, float(c["low"]), None,
                    "Prior breakout failed, warning only", status="warning")
                break
    return out
