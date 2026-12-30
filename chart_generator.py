"""
Local chart generation.

Renders professional candlestick charts from the raw yfinance OHLCV data already
in memory, with R-computed indicators overlaid.

Output format: {symbol: {tf: bytes (PNG)}}.
"""

import io
import pandas as pd
import mplfinance as mpf
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt

from config import LOCAL_CHARTS_ENABLED, CHART_TIMEFRAMES


def _zones_by_symbol_tf(watch_zones: list) -> dict:
    """Group the flat watch_zones list (watch_zones.detect_watch_zones()) into
    {symbol: {tf: zone_dict}} for easy lookup while rendering."""
    out: dict = {}
    for z in watch_zones or []:
        out.setdefault(z["pair"], {})[z["tf"]] = z
    return out


def generate_charts(
    raw_data_map: dict,
    r_results: dict = None,
    timeframes: list = None,
    watch_zones: list = None,
) -> dict:
    """
    Generate candlestick PNG charts for each symbol × timeframe.

    Args:
        raw_data_map : {symbol: raw_data_dict}  (from get_market_data())
        r_results    : {symbol: r_result_dict}  (from r_analyze_all(), optional)
        timeframes   : list of TF strings, e.g. ["1h","4h","1d"]. Defaults to CHART_TIMEFRAMES.
        watch_zones  : list from watch_zones.detect_watch_zones(), optional — drawn as
                       dashed horizontal lines marking the level being watched.

    Returns:
        {symbol: {timeframe: bytes (PNG) | None}}
    """
    if not LOCAL_CHARTS_ENABLED:
        return {}

    if timeframes is None:
        timeframes = CHART_TIMEFRAMES

    r_results = r_results or {}
    wz_map = _zones_by_symbol_tf(watch_zones)
    results: dict = {}

    for sym, raw in raw_data_map.items():
        results[sym] = {}
        r = r_results.get(sym, {})
        print(f"  Charts  {sym} ", end="", flush=True)

        for tf in timeframes:
            df = raw.get(tf)
            if df is None or not isinstance(df, pd.DataFrame) or len(df) < 10:
                results[sym][tf] = None
                print(f"[{tf}:no data] ", end="", flush=True)
                continue

            try:
                img = _render_chart(sym, tf, df, r, wz_map.get(sym, {}).get(tf))
                results[sym][tf] = img
                print(f"{tf.upper()} ", end="", flush=True)
            except Exception as e:
                results[sym][tf] = None
                print(f"[{tf}:ERR:{e}] ", end="", flush=True)

        print()

    total = sum(1 for tf_map in results.values() for v in tf_map.values() if v)
    print(f"  {total} charts generated\n")
    return results


def _render_chart(symbol: str, tf: str, df: pd.DataFrame, r: dict, zone: dict = None) -> bytes:
    """Render a single candlestick chart and return PNG bytes."""

    # mplfinance expects columns: Open High Low Close Volume, DatetimeIndex
    plot_df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    plot_df.index = pd.to_datetime(plot_df.index)
    plot_df = plot_df.dropna()

    # Limit to last N bars for readability
    max_bars = {"1m": 120, "5m": 100, "15m": 80, "1h": 80, "4h": 60, "1d": 120, "1wk": 80}
    n = max_bars.get(tf, 80)
    plot_df = plot_df.tail(n)

    if len(plot_df) < 5:
        raise ValueError("too few bars after trim")

    # Spot FX (and some feeds) report flat/zero volume. Plotting it triggers
    # mplfinance's "identical low and high ylims" warning and shows a dead panel,
    # so only draw the volume sub-plot when volume actually varies.
    vol = plot_df["Volume"]
    show_volume = bool(vol.notna().any() and vol.max() > 0 and vol.nunique() > 1)

    close = plot_df["Close"]

    # ── Indicator overlays ────────────────────────────────────────────────────
    addplots = []

    def _ema(s, n):
        return s.ewm(span=n, adjust=False).mean()

    def _sma(s, n):
        return s.rolling(n).mean()

    # EMAs — only plot if enough bars
    ema_configs = [(9, "#f0e442", 1.0), (21, "#56b4e9", 1.0),
                   (50, "#e69f00", 1.2), (200, "#cc79a7", 1.4)]
    for period, color, lw in ema_configs:
        if len(plot_df) >= period:
            ema_vals = _ema(close, period)
            addplots.append(mpf.make_addplot(
                ema_vals, color=color, width=lw, label=f"EMA{period}"
            ))

    # Bollinger Bands
    if len(plot_df) >= 20:
        sma20 = _sma(close, 20)
        std20 = close.rolling(20).std()
        bb_up  = sma20 + 2 * std20
        bb_dn  = sma20 - 2 * std20
        addplots.append(mpf.make_addplot(bb_up, color="#aaaaaa", width=0.8, linestyle="--"))
        addplots.append(mpf.make_addplot(bb_dn, color="#aaaaaa", width=0.8, linestyle="--"))

    # ── Chart title with R context ────────────────────────────────────────────
    title_parts = [f"{symbol}  |  {tf.upper()}"]
    if r.get("hurst"):
        title_parts.append(f"Hurst={r['hurst']} ({r.get('hurst_regime','?')})")
    if r.get("garch_daily_vol_pct"):
        title_parts.append(f"GARCH vol={r['garch_daily_vol_pct']}%/day ({r.get('vol_regime','?')})")
    if r.get("squeeze"):
        title_parts.append("⚡ BB SQUEEZE")
    if zone:
        title_parts.append(f"[{zone['status']} {zone['dir'].upper()} @ {zone['level']:.6g}]")
    title = "   ".join(title_parts)

    # ── Watch-zone level (from watch_zones.detect_watch_zones) ────────────────
    hlines_cfg = None
    if zone:
        zone_color = "#22c55e" if zone["dir"] == "long" else "#ef4444"
        levels = [zone["level"]]
        colors = [zone_color]
        widths = [1.6 if zone["status"] == "ARMED" else 1.1]
        styles = ["-" if zone["status"] == "ARMED" else "--"]
        if zone.get("illustrative_stop") is not None:
            levels.append(zone["illustrative_stop"])
            colors.append("#f59e0b")
            widths.append(0.9)
            styles.append(":")
        hlines_cfg = dict(hlines=levels, colors=colors, linewidths=widths, linestyle=styles)

    # ── Dark style ────────────────────────────────────────────────────────────
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        gridstyle=":",
        gridcolor="#333333",
        facecolor="#131722",
        edgecolor="#131722",
        figcolor="#131722",
        rc={
            "axes.labelcolor": "#d1d4dc",
            "xtick.color":     "#d1d4dc",
            "ytick.color":     "#d1d4dc",
            "axes.titlecolor": "#d1d4dc",
            "figure.facecolor": "#131722",
        },
    )

    # ── Render to bytes ───────────────────────────────────────────────────────
    buf = io.BytesIO()
    plot_kwargs = dict(
        type="candle",
        style=style,
        title=title,
        volume=show_volume,
        figsize=(14, 8),
        tight_layout=True,
        savefig=dict(fname=buf, format="png", bbox_inches="tight", dpi=120),
    )
    # mplfinance's validators reject None for these, so only pass them when set.
    if addplots:
        plot_kwargs["addplot"] = addplots
    if hlines_cfg:
        plot_kwargs["hlines"] = hlines_cfg
    mpf.plot(plot_df, **plot_kwargs)
    buf.seek(0)
    img_bytes = buf.read()
    buf.close()
    plt.close("all")
    return img_bytes
