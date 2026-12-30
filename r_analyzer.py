"""
R integration — calls r_analysis.R via subprocess for each symbol.

What R adds over the existing numpy/pandas indicators:
  - RSI using true Wilder smoothing (not pandas ewm approximation)
  - MACD with correct EMA initialisation
  - Bollinger Band squeeze detection (BB inside Keltner Channel)
  - ADX with DI+/DI- directional spread
  - Hurst exponent — tells you if the pair is trending, mean-reverting, or random
  - GARCH(1,1) volatility forecast — next-period vol for stop sizing
  - Dynamic ATR stop suggestions (1x, 1.5x, 2x)
"""

import subprocess
import json
import os
import glob
import tempfile
import pandas as pd

_SCRIPT            = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r_analysis.R")
_EXHAUSTION_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exhaustion.R")
_rscript_cache     = None

# Confluence weights. Previously 1m and 5m were absent (= weight 0), so a textbook
# LTF stack like USDJPY firing on 1m/5m/15m summed to 1 and never reached WEAK (3) —
# we computed and printed those signals but they could never count. Decision: keep
# LTF in the model but weight each low (1), so 3+ LTFs must align for even a WEAK
# signal while HTF still dominates. (4h/1h/1d carry the conviction.)
_TF_WEIGHTS = {"1m": 1, "5m": 1, "15m": 1, "30m": 1, "1h": 3, "4h": 3, "1d": 2, "1wk": 1}
_TF_LABEL   = {
    "1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30",
    "1h": "H1", "4h": "H4", "1d": "Daily", "1wk": "Weekly",
}


def _find_rscript() -> str | None:
    global _rscript_cache
    if _rscript_cache:
        return _rscript_cache

    # 1. Check PATH
    import shutil
    found = shutil.which("Rscript") or shutil.which("Rscript.exe")
    if found:
        _rscript_cache = found
        return found

    # 2. Common Windows install locations
    patterns = [
        r"C:\Program Files\R\R-*\bin\Rscript.exe",
        r"C:\Program Files\R\R-*\bin\x64\Rscript.exe",
        r"C:\Program Files (x86)\R\R-*\bin\Rscript.exe",
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            _rscript_cache = sorted(matches)[-1]   # newest version
            return _rscript_cache

    return None


def r_analyze(symbol: str, daily_df: pd.DataFrame) -> dict:
    """
    Run r_analysis.R on a daily OHLCV DataFrame.
    Returns a dict of enhanced indicators, or {} if R is not available / data too short.
    """
    rscript = _find_rscript()
    if not rscript:
        return {}

    if daily_df is None or len(daily_df) < 30:
        return {}

    # Export to temp CSV
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
    try:
        daily_df[["Open", "High", "Low", "Close", "Volume"]].to_csv(tmp, index=False)
        tmp.close()

        proc = subprocess.run(
            [rscript, "--vanilla", _SCRIPT, symbol, tmp.name],
            capture_output=True,
            text=True,
            timeout=90,
        )

        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if "error" not in data:
                return data
        if proc.stderr:
            last_err = [l for l in proc.stderr.splitlines() if l.strip()]
            if last_err:
                print(f"    [R:{symbol}] {last_err[-1]}")
        return {}

    except subprocess.TimeoutExpired:
        print(f"    [R:{symbol}] timeout")
        return {}
    except Exception as e:
        print(f"    [R:{symbol}] {e}")
        return {}
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


def run_exhaustion_detection(df: pd.DataFrame, timeframe: str, asset_class: str = "") -> dict:
    """
    Run exhaustion.R on an OHLCV DataFrame for a specific timeframe.
    asset_class (e.g. "forex") is passed through so the R side can disable the
    volume-spike factor for spot FX, which has no real traded volume.
    Returns a dict with exhaustion signal fields plus {"timeframe": timeframe},
    or a minimal error dict on failure.
    """
    rscript = _find_rscript()
    if not rscript:
        return {"signal": "ERROR", "timeframe": timeframe, "explanation": "Rscript not found"}

    if df is None or len(df) < 30:
        return {"signal": "ERROR", "timeframe": timeframe, "explanation": "insufficient_data"}

    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
    try:
        df[["Open", "High", "Low", "Close", "Volume"]].to_csv(tmp, index=False)
        tmp.close()

        proc = subprocess.run(
            [rscript, "--vanilla", _EXHAUSTION_SCRIPT, tmp.name, asset_class or ""],
            capture_output=True,
            text=True,
            timeout=90,
        )

        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            data["timeframe"] = timeframe
            return data

        return {
            "signal": "ERROR",
            "timeframe": timeframe,
            "explanation": proc.stderr[:300] if proc.stderr else "empty stdout",
        }

    except subprocess.TimeoutExpired:
        return {"signal": "ERROR", "timeframe": timeframe, "explanation": "timeout"}
    except Exception as e:
        return {"signal": "ERROR", "timeframe": timeframe, "explanation": str(e)}
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


def _build_confluence_explanation(
    symbol: str,
    confluence_signal: str,
    primary_dir: str,
    bottom_tfs: list,
    top_tfs: list,
    per_timeframe: dict,
    dominant_condition: str,
    higher_tf_confirms: bool,
) -> str:
    if confluence_signal == "NONE":
        fired_any = bottom_tfs + top_tfs
        if not fired_any:
            return f"No exhaustion signals on any timeframe for {symbol}."
        dir_word = "bottom" if bottom_tfs else "top"
        tf_names = ", ".join(_TF_LABEL.get(tf, tf) for tf in fired_any)
        return (
            f"Isolated {dir_word} exhaustion on {tf_names} for {symbol}, "
            f"but weighted confluence is below threshold. "
            f"Watch for confirmation on H4 or Daily before acting."
        )

    fired_tfs = bottom_tfs if primary_dir == "bottom" else top_tfs
    dir_word  = "bottom" if primary_dir == "bottom" else "top"
    strength  = "Strong" if confluence_signal.startswith("STRONG") else "Weak"
    tf_names  = " and ".join(_TF_LABEL.get(tf, tf) for tf in fired_tfs)

    # Sentence 1: which TFs aligned + dominant condition context
    dc_ctx = {
        "RSI_OVERSOLD":   "RSI oversold across multiple timeframes",
        "RSI_OVERBOUGHT": "RSI overbought across multiple timeframes",
        "Z_SCORE_EXTREME": "z-score extreme on multiple timeframes",
        "WICK":           "large exhaustion wicks on multiple timeframes",
        "VOLUME":         "volume spike across multiple timeframes",
    }.get(dominant_condition, "")
    s1 = f"{strength} {dir_word} exhaustion confluence for {symbol}: {tf_names} aligned"
    s1 += (f" ({dc_ctx})." if dc_ctx else ".")

    # Sentence 2: notable extras (volume spike, bearish divergence)
    s2_parts = []
    vol_tfs = [_TF_LABEL.get(tf, tf) for tf in fired_tfs
               if per_timeframe.get(tf, {}).get("vol_spike")]
    div_tfs = [_TF_LABEL.get(tf, tf) for tf in fired_tfs
               if per_timeframe.get(tf, {}).get("bearish_div") and primary_dir == "top"]
    if vol_tfs:
        s2_parts.append(f"volume spike confirmed on {', '.join(vol_tfs)}")
    if div_tfs:
        s2_parts.append(f"bearish RSI divergence on {', '.join(div_tfs)}")
    s2 = ("; ".join(s2_parts).capitalize() + ".") if s2_parts else ""

    # Sentence 3: higher-TF confirmation status
    if higher_tf_confirms:
        target_sig = "BOTTOM_EXHAUSTION" if primary_dir == "bottom" else "TOP_EXHAUSTION"
        htf_fired = [
            _TF_LABEL.get(tf, tf) for tf in ("1d", "1wk")
            if per_timeframe.get(tf, {}).get("signal") == target_sig
        ]
        s3 = f"{' and '.join(htf_fired)} confirms — elevated conviction for {dir_word} reversal."
    elif any(tf in per_timeframe for tf in ("1d", "1wk")):
        s3 = ("Daily/Weekly does not confirm — treat as bounce candidate "
              "rather than confirmed reversal.")
    else:
        s3 = "Daily/Weekly data unavailable for higher-timeframe confirmation."

    return " ".join(filter(None, [s1, s2, s3]))


def get_exhaustion_confluence(symbol: str, market_data: dict) -> dict:
    """
    Run exhaustion detection across all available timeframes in market_data and
    compute a weighted confluence signal.

    market_data: dict returned by get_market_data() — keys include
                 "1m","5m","15m","1h","4h","1d","1wk" (each a pd.DataFrame).
    """
    TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d", "1wk"]
    asset_class = market_data.get("asset_class", "")

    per_timeframe: dict = {}
    for tf in TIMEFRAMES:
        df = market_data.get(tf)
        if not isinstance(df, pd.DataFrame) or len(df) < 25:
            continue
        result = run_exhaustion_detection(df, tf, asset_class)
        if result.get("signal") == "ERROR":
            print(f"  [exhaustion:{symbol}:{tf}] {result.get('explanation', 'error')}")
            continue
        per_timeframe[tf] = result

    # Separate fired timeframes by direction
    bottom_tfs = [tf for tf, r in per_timeframe.items() if r.get("signal") == "BOTTOM_EXHAUSTION"]
    top_tfs    = [tf for tf, r in per_timeframe.items() if r.get("signal") == "TOP_EXHAUSTION"]

    bottom_weight = sum(_TF_WEIGHTS.get(tf, 0) for tf in bottom_tfs)
    top_weight    = sum(_TF_WEIGHTS.get(tf, 0) for tf in top_tfs)

    # Confluence signal — higher weight wins ties; both >= STRONG collapses to NONE (conflict)
    STRONG = 5
    WEAK   = 3
    if bottom_weight >= STRONG and top_weight >= STRONG:
        confluence_signal = "NONE"
        primary_dir = "none"
    elif bottom_weight >= STRONG and bottom_weight >= top_weight:
        confluence_signal = "STRONG_BOTTOM_EXHAUSTION"
        primary_dir = "bottom"
    elif top_weight >= STRONG:
        confluence_signal = "STRONG_TOP_EXHAUSTION"
        primary_dir = "top"
    elif bottom_weight >= WEAK and bottom_weight >= top_weight:
        confluence_signal = "WEAK_BOTTOM_EXHAUSTION"
        primary_dir = "bottom"
    elif top_weight >= WEAK:
        confluence_signal = "WEAK_TOP_EXHAUSTION"
        primary_dir = "top"
    else:
        confluence_signal = "NONE"
        primary_dir = "none"

    # Dominant condition — direction-aware tally across only the relevant fired timeframes
    if confluence_signal == "NONE":
        dominant_condition = "NONE"
    else:
        is_bottom  = "BOTTOM" in confluence_signal
        active_tfs = bottom_tfs if is_bottom else top_tfs
        rsi_key    = "RSI_OVERSOLD" if is_bottom else "RSI_OVERBOUGHT"

        def _rsi_fires(r):
            rsi5 = r.get("rsi5")
            return rsi5 is not None and (
                (is_bottom and rsi5 < 28) or (not is_bottom and rsi5 > 70)
            )

        def _z_fires(r):
            z = r.get("z_score")
            return z is not None and abs(z) >= 2.2

        def _wick_fires(r):
            ratio = r.get("lower_wick_ratio" if is_bottom else "upper_wick_ratio") or 0
            return ratio > 0.55

        def _vol_fires(r):
            return bool(r.get("vol_spike"))

        if len(active_tfs) == 1:
            # Single TF: score each sub-condition by its point value (RSI/z = 2, wick/vol = 1)
            r = per_timeframe[active_tfs[0]]
            scored = [
                (2 if _rsi_fires(r)  else 0, rsi_key),
                (2 if _z_fires(r)    else 0, "Z_SCORE_EXTREME"),
                (1 if _wick_fires(r) else 0, "WICK"),
                (1 if _vol_fires(r)  else 0, "VOLUME"),
            ]
            best = max(s for s, _ in scored)
            if best == 0:
                dominant_condition = "MIXED"
            elif rsi_key in [lbl for s, lbl in scored if s == best]:
                dominant_condition = rsi_key
            else:
                dominant_condition = next(lbl for s, lbl in scored if s == best)
        else:
            rsi_count    = sum(1 for tf in active_tfs if _rsi_fires(per_timeframe[tf]))
            zscore_count = sum(1 for tf in active_tfs if _z_fires(per_timeframe[tf]))
            wick_count   = sum(1 for tf in active_tfs if _wick_fires(per_timeframe[tf]))
            volume_count = sum(1 for tf in active_tfs if _vol_fires(per_timeframe[tf]))

            ordered = [
                (rsi_count,    rsi_key),
                (zscore_count, "Z_SCORE_EXTREME"),
                (wick_count,   "WICK"),
                (volume_count, "VOLUME"),
            ]
            max_count = max(c for c, _ in ordered)
            if max_count == 0:
                dominant_condition = "MIXED"
            else:
                leading = [lbl for c, lbl in ordered if c == max_count]
                if len(leading) == 1:
                    dominant_condition = leading[0]
                elif len(leading) >= 2 and max_count >= 2:
                    # RSI takes priority when tied with Z_SCORE (both measure price extreme);
                    # MIXED is reserved for genuinely disparate condition types tying.
                    if rsi_key in leading:
                        dominant_condition = rsi_key
                    else:
                        dominant_condition = "MIXED"
                else:
                    # Tied at count == 1 — pick first by priority order
                    dominant_condition = leading[0]

    # higher_tf_confirms: True if "1d" or "1wk" fired the same direction
    if primary_dir == "bottom":
        higher_tf_confirms = any(
            per_timeframe.get(tf, {}).get("signal") == "BOTTOM_EXHAUSTION"
            for tf in ("1d", "1wk")
        )
    elif primary_dir == "top":
        higher_tf_confirms = any(
            per_timeframe.get(tf, {}).get("signal") == "TOP_EXHAUSTION"
            for tf in ("1d", "1wk")
        )
    else:
        higher_tf_confirms = False

    confluence_explanation = _build_confluence_explanation(
        symbol, confluence_signal, primary_dir,
        bottom_tfs, top_tfs, per_timeframe,
        dominant_condition, higher_tf_confirms,
    )

    return {
        "confluence_signal":      confluence_signal,
        "bottom_tfs":             bottom_tfs,
        "top_tfs":                top_tfs,
        "bottom_weight":          bottom_weight,
        "top_weight":             top_weight,
        "higher_tf_confirms":     higher_tf_confirms,
        "dominant_condition":     dominant_condition,
        "confluence_explanation": confluence_explanation,
        "per_timeframe":          per_timeframe,
    }


def r_analyze_all(symbols: list, raw_data_map: dict) -> dict:
    """
    Run R analysis for every symbol that has daily data.
    raw_data_map: {symbol: raw_data_dict from get_market_data()}
    Returns: {symbol: r_result_dict}
    """
    rscript = _find_rscript()
    if not rscript:
        print("  [R] Rscript not found — skipping R analysis")
        print("      Install R from: https://cran.r-project.org/bin/windows/base/")
        return {}

    print(f"  [R] Using: {rscript}")
    results = {}
    for sym in symbols:
        raw = raw_data_map.get(sym, {})
        daily_df = raw.get("1d")   # pandas DataFrame fetched by get_market_data()
        if daily_df is not None and not daily_df.empty:
            r_out = r_analyze(sym, daily_df)
            if r_out:
                results[sym] = r_out
                print(f"    [R] {sym}  Hurst={r_out.get('hurst','?')}  "
                      f"Regime={r_out.get('hurst_regime','?')}  "
                      f"GARCH_vol={r_out.get('garch_daily_vol_pct','?')}%/day")

    print(f"  [R] Complete — {len(results)}/{len(symbols)} symbols enriched\n")
    return results


def format_r_block(sym: str, r: dict) -> str:
    """Format R results as a prompt block for Claude."""
    if not r:
        return ""
    lines = [f"  R-Enhanced Analysis:"]

    hurst = r.get("hurst")
    if hurst is not None:
        lines.append(f"    Hurst={hurst}  Regime={r.get('hurst_regime','?')}")

    gv = r.get("garch_daily_vol_pct")
    if gv is not None:
        lines.append(
            f"    GARCH Vol: {gv}%/day  ({r.get('garch_annual_vol_pct','?')}%/yr)  "
            f"Regime={r.get('vol_regime','?')}"
        )

    adx = r.get("adx")
    if adx is not None:
        lines.append(
            f"    ADX={adx} ({r.get('adx_strength','?')})  "
            f"DI+={r.get('dip','?')} DI-={r.get('dim','?')}  "
            f"Bias={r.get('di_bias','?')}  Spread={r.get('di_spread','?')}"
        )

    sq = r.get("squeeze")
    if sq is not None:
        lines.append(f"    BB Squeeze={'YES — breakout pending' if sq else 'No'}  "
                     f"BB_Width={r.get('bb_width','?')}%")

    stops = r.get("stop_1x_atr")
    if stops is not None:
        lines.append(
            f"    ATR Stops: 1x={r.get('stop_1x_atr')}  "
            f"1.5x={r.get('stop_1_5x_atr')}  2x={r.get('stop_2x_atr')}"
        )

    rsi7 = r.get("rsi_7")
    if rsi7 is not None:
        lines.append(f"    RSI(7)={rsi7}  RSI(14)={r.get('rsi_14','?')}  "
                     f"Signal={r.get('rsi_signal','?')}")

    ema_trend = r.get("ema_trend")
    if ema_trend:
        lines.append(f"    {ema_trend}  {r.get('price_vs_200','')}")

    return "\n".join(lines)
