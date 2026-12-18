import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import book_rules as book
import scanner


def candles(high, low, close=None, volume=None):
    high, low = np.asarray(high, dtype=float), np.asarray(low, dtype=float)
    close = (high+low)/2 if close is None else np.asarray(close, dtype=float)
    volume = np.full(len(high), 100.0) if volume is None else volume
    return pd.DataFrame({"open": close.copy(), "high": high.copy(), "low": low.copy(),
                         "close": close.copy(), "volume": volume},
                        index=pd.date_range("2020-01-01", periods=len(high), freq="D"))


class BookRulesTest(unittest.TestCase):
    def test_wick_and_zero_range(self):
        self.assertAlmostEqual(book.upper_wick_fraction(
            {"high": 110, "low": 100, "open": 101, "close": 108}), 0.2)
        self.assertTrue(np.isinf(book.upper_wick_fraction(
            {"high": 100, "low": 100, "open": 100, "close": 100})))

    def test_monthly_supply_boundaries_block_both_timeframes(self):
        bars = candles([110, 108], [100, 100], [105, 107])
        zone = {"tf": "M", "prox": 105, "dist": 110, "strong": True}
        with patch.object(book, "breakout_levels", return_value={"L5": 103}):
            for tf in ("W", "M"):
                for close in (105, 107, 110):
                    sample = bars.copy()
                    sample.loc[sample.index[-1], "close"] = close
                    self.assertFalse(book.breakout_trade("X", tf, sample, [zone], True, sample.index[-1])["L5"])

    def test_breakout_requires_data_and_two_r(self):
        bars = candles([110, 108], [100, 100], [105, 107])
        far = {"tf": "M", "prox": 125, "dist": 130, "strong": True}
        near = dict(far, prox=110, dist=115)
        with patch.object(book, "breakout_levels", return_value={"L5": 103, "L6": 104}):
            self.assertFalse(book.breakout_trade("X", "W", bars, [far], False, bars.index[-1])["L5"])
            self.assertFalse(book.breakout_trade("X", "W", bars, [near], True, bars.index[-1])["L6"])
            result = book.breakout_trade("X", "M", bars, [far], True, bars.index[-1])
            self.assertEqual(len(result["L5"]), 1)
            self.assertEqual(len(result["L6"]), 1)
            self.assertGreaterEqual(result["L5"][0]["rr"], 2)

    def test_trendline_requires_three_pivots_and_volume(self):
        line = 120-np.arange(24)*0.2
        highs = line-2
        highs[[3, 9, 15, 21]] = line[[3, 9, 15, 21]]
        bars = candles(highs, highs-2)
        level = book.trend_level(bars)
        self.assertIsNotNone(level)
        extra = candles([level+2.1], [level-0.3], [level+2], [200])
        extra["open"] = level
        combined = pd.concat([bars, extra], ignore_index=True)
        self.assertIn("L5", book.breakout_levels(combined))
        combined.loc[combined.index[-1], "volume"] = 100
        self.assertNotIn("L5", book.breakout_levels(combined))

    def test_rectangle_needs_alternating_reversals(self):
        high, low = np.full(34, 106.0), np.full(34, 104.0)
        high[[3, 11, 19, 27]] = 110
        low[[7, 15, 23, 31]] = 100
        bars = candles(high, low)
        self.assertAlmostEqual(book.rectangle_level(bars), 110)
        extra = candles([112.3], [105.5], [112], [200])
        extra["open"] = 106
        self.assertIn("L6", book.breakout_levels(pd.concat([bars, extra], ignore_index=True)))

    def test_demand_and_warning_lists(self):
        bars = candles(np.full(35, 102), np.full(35, 98), np.full(35, 100))
        d = {"tf": "M", "prox": 100, "dist": 95, "strong": True,
             "fresh": True, "small": True, "formed": "2020-01-01"}
        s = {"tf": "M", "prox": 130, "dist": 135, "strong": True}
        def context(daily, tf, day, kind):
            return ([d] if kind == "DZ" else [s]), True
        with patch.object(book, "zone_context", side_effect=context), patch.object(
                book, "breakout_trade", return_value={"L5": [], "L6": []}), patch.object(
                book, "breakout_levels", return_value={}):
            self.assertTrue(book.book_setups("X", "W", bars, bars, bars.index[-1])["L1"])
            d["small"], s["prox"] = False, 106
            self.assertTrue(book.book_setups("X", "W", bars, bars, bars.index[-1])["L2"])
            bars = pd.concat([bars.iloc[:-2], pd.DataFrame([
                {"open": 100, "close": 97, "high": 100.2, "low": 96, "volume": 100},
                {"open": 97, "close": 100, "high": 100.3, "low": 96.9, "volume": 100}
            ], index=bars.index[-2:])])
            self.assertTrue(book.book_setups("X", "W", bars, bars, bars.index[-1])["L3"])
            bars = pd.concat([bars.iloc[:-1], pd.DataFrame([
                {"open": 99, "close": 99.5, "high": 100, "low": 98, "volume": 100}
            ], index=bars.index[-1:])])
            self.assertTrue(book.book_setups("X", "W", bars, bars, bars.index[-1])["L4"])
        with patch.object(book, "zone_context", side_effect=context), patch.object(
                book, "breakout_trade", return_value={"L5": [], "L6": []}), patch.object(
                book, "breakout_levels", return_value={"L5": 101}):
            self.assertEqual(book.book_setups("X", "W", bars, bars, bars.index[-1])["L7"][0]["status"], "warning")

    def test_unclosed_periods_are_excluded(self):
        before = pd.Timestamp("2026-12-18 16:00", tz="Asia/Karachi")
        after = pd.Timestamp("2026-12-18 17:01", tz="Asia/Karachi")
        self.assertEqual(str(scanner.latest_closed_period("W", before)[1].date()), "2026-12-11")
        self.assertEqual(str(scanner.latest_closed_period("W", after)[1].date()), "2026-12-18")
        self.assertEqual(str(scanner.latest_closed_period("M", after)[1].date()), "2026-11-30")
        bars, _ = scanner.closed_resample(candles([101], [99]), "W", after)
        self.assertTrue(bars.empty)

    def test_same_data_pipeline_and_asof_cutoff(self):
        dates = pd.bdate_range("2018-01-01", "2026-12-18")
        x = np.arange(len(dates))
        close = 100 + 0.02*x + 8*np.sin(x/19)
        op = close + 0.6*np.sin(x/3)
        daily = pd.DataFrame({"open": op, "close": close,
            "high": np.maximum(op, close)+1, "low": np.minimum(op, close)-1,
            "volume": 1000+100*np.cos(x/5)}, index=dates)
        now = pd.Timestamp("2026-12-18 17:30", tz="Asia/Karachi")
        for tf in ("W", "M"):
            bars, day = scanner.closed_resample(daily, tf, now)
            self.assertGreaterEqual(len(bars), 30)
            old = scanner.legacy_setups("TEST", tf, bars, daily, day)
            new = book.book_setups("TEST", tf, bars, daily, day)
            self.assertEqual(set(old), set(new))
            import json
            json.dumps(new, allow_nan=False)
        cutoff = pd.Timestamp("2025-01-01")
        for tf in ("W", "M", "Q"):
            pd.testing.assert_frame_equal(book.aggregate_history(daily, tf, cutoff),
                book.aggregate_history(daily.loc[daily.index < cutoff], tf, cutoff))


if __name__ == "__main__":
    unittest.main()
