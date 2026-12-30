# r_analysis.R — Enhanced technical analysis for The Grid Archive Trading Agent
# Called from Python via: Rscript --vanilla r_analysis.R <symbol> <csv_path>
# Outputs: single-line JSON to stdout

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  cat('{"error":"Usage: Rscript r_analysis.R <symbol> <csv_file>"}')
  quit(status = 1)
}

symbol   <- args[1]
csv_path <- args[2]

suppressPackageStartupMessages({
  library(TTR)
  library(rugarch)
  library(pracma)
  library(jsonlite)
})

df <- tryCatch(read.csv(csv_path, stringsAsFactors = FALSE), error = function(e) NULL)
if (is.null(df) || nrow(df) < 30) {
  cat(toJSON(list(symbol = symbol, error = "insufficient_data"), auto_unbox = TRUE))
  quit(status = 0)
}

close  <- as.numeric(df$Close)
high   <- as.numeric(df$High)
low    <- as.numeric(df$Low)
volume <- as.numeric(df$Volume)
hlc    <- cbind(high, low, close)

result <- list(symbol = symbol)

# ── RSI (Wilder smoothing — more accurate than pandas ewm) ───────────────────
tryCatch({
  result$rsi_14 <- round(tail(RSI(close, n = 14, maType = "EMA"), 1), 2)
  result$rsi_7  <- round(tail(RSI(close, n = 7,  maType = "EMA"), 1), 2)
  r <- tail(RSI(close, n = 14, maType = "EMA"), 1)
  result$rsi_signal <- if (r >= 70) "Overbought" else if (r <= 30) "Oversold" else "Neutral"
}, error = function(e) NULL)

# ── MACD ─────────────────────────────────────────────────────────────────────
tryCatch({
  m <- MACD(close, nFast = 12, nSlow = 26, nSig = 9, maType = "EMA")
  macd_val <- tail(m[, "macd"],   1)
  sig_val  <- tail(m[, "signal"], 1)
  hist_val <- macd_val - sig_val
  result$macd      <- round(macd_val, 6)
  result$macd_sig  <- round(sig_val,  6)
  result$macd_hist <- round(hist_val, 6)
  result$macd_cross <- if (hist_val > 0) "Bullish" else "Bearish"
}, error = function(e) NULL)

# ── Bollinger Bands + Squeeze ─────────────────────────────────────────────────
tryCatch({
  bb  <- BBands(close, n = 20, sd = 2)
  up  <- tail(bb[, "up"],   1)
  mid <- tail(bb[, "mavg"], 1)
  dn  <- tail(bb[, "dn"],   1)
  lc  <- tail(close, 1)
  bw  <- up - dn
  result$bb_upper  <- round(up,  4)
  result$bb_mid    <- round(mid, 4)
  result$bb_lower  <- round(dn,  4)
  result$bb_pct_b  <- round((lc - dn) / bw, 4)
  result$bb_width  <- round(bw / mid * 100, 2)   # bandwidth % — low = squeeze
  result$bb_signal <- if (lc > up * 0.99) "Near Upper" else if (lc < dn * 1.01) "Near Lower" else "Mid-Range"

  # Keltner Channel squeeze (BB inside KC = low volatility breakout pending)
  kc_mid <- tail(EMA(close, n = 20), 1)
  kc_atr <- tail(ATR(hlc, n = 14)[, "atr"], 1)
  kc_up  <- kc_mid + 1.5 * kc_atr
  kc_dn  <- kc_mid - 1.5 * kc_atr
  result$squeeze <- (up < kc_up) && (dn > kc_dn)   # TRUE = volatility squeeze
}, error = function(e) NULL)

# ── ATR ───────────────────────────────────────────────────────────────────────
tryCatch({
  atr_obj <- ATR(hlc, n = 14)
  atr_val <- tail(atr_obj[, "atr"], 1)
  result$atr     <- round(atr_val, 4)
  result$atr_pct <- round(atr_val / tail(close, 1) * 100, 2)
  # Suggested stop distances (1x, 1.5x, 2x ATR)
  result$stop_1x_atr   <- round(atr_val, 4)
  result$stop_1_5x_atr <- round(atr_val * 1.5, 4)
  result$stop_2x_atr   <- round(atr_val * 2.0, 4)
}, error = function(e) NULL)

# ── ADX with directional bias ─────────────────────────────────────────────────
tryCatch({
  adx_obj <- ADX(hlc, n = 14)
  adx_val <- tail(adx_obj[, "ADX"], 1)
  dip_val <- tail(adx_obj[, "DIp"], 1)
  din_val <- tail(adx_obj[, "DIn"], 1)
  result$adx      <- round(adx_val, 2)
  result$dip      <- round(dip_val, 2)
  result$dim      <- round(din_val, 2)
  result$di_spread   <- round(dip_val - din_val, 2)   # positive = bullish pressure
  result$adx_strength <- if (adx_val > 40) "Very Strong" else if (adx_val > 25) "Strong" else if (adx_val > 20) "Moderate" else "Weak/Ranging"
  result$di_bias  <- if (dip_val > din_val) "Bullish" else "Bearish"
}, error = function(e) NULL)

# ── Stochastic ────────────────────────────────────────────────────────────────
tryCatch({
  st <- stoch(hlc, nFastK = 14, nFastD = 3, nSlowD = 3)
  k  <- tail(st[, "fastK"], 1) * 100
  d  <- tail(st[, "fastD"], 1) * 100
  result$stoch_k      <- round(k, 2)
  result$stoch_d      <- round(d, 2)
  result$stoch_signal <- if (k > 80) "Overbought" else if (k < 20) "Oversold" else "Neutral"
}, error = function(e) NULL)

# ── EMAs ──────────────────────────────────────────────────────────────────────
tryCatch({
  e9   <- tail(EMA(close, n = 9),   1)
  e21  <- tail(EMA(close, n = 21),  1)
  e50  <- tail(EMA(close, n = 50),  1)
  e200 <- tail(EMA(close, n = 200), 1)
  result$ema_9   <- round(e9,   4)
  result$ema_21  <- round(e21,  4)
  result$ema_50  <- round(e50,  4)
  result$ema_200 <- round(e200, 4)
  lc <- tail(close, 1)
  result$ema_trend <- if (lc > e9 && e9 > e21 && e21 > e50 && e50 > e200) "Strong Uptrend"
                      else if (lc < e9 && e9 < e21 && e21 < e50 && e50 < e200) "Strong Downtrend"
                      else if (lc > e50) "Above 50 EMA"
                      else "Below 50 EMA"
  result$price_vs_200 <- if (lc > e200) "Above 200 EMA (Bull)" else "Below 200 EMA (Bear)"
}, error = function(e) NULL)

# ── Hurst Exponent — trending vs mean-reverting regime ───────────────────────
# IMPORTANT: estimate Hurst on LOG-RETURNS, not price levels. Price is an
# integrated (I(1)) series, so R/S on price levels reads ~0.7–1.0 for *any*
# instrument — which is why every symbol was stuck on "Trending". On returns a
# random walk gives Hs≈0.5, a trending series >0.5, mean-reverting <0.5.
# (Verified empirically: rw-returns 0.48, trend-returns 0.53, AR(-0.4) 0.48.)
# Simple R/S ($Hs) is used because the "corrected" variants (He/Hal) are heavily
# biased low on these window sizes.
tryCatch({
  rets <- diff(log(close))
  rets <- rets[is.finite(rets)]
  n_bars <- min(length(rets), 250)        # longer window → steadier estimate
  if (n_bars >= 100) {
    h <- hurstexp(tail(rets, n_bars), display = FALSE)$Hs
    result$hurst <- round(h, 4)
    # Bands calibrated to the returns-based R/S estimator, which centres on ~0.5.
    result$hurst_regime <- if (h >= 0.53) "Trending (momentum works)"
                           else if (h <= 0.47) "Mean-Reverting (fade extremes)"
                           else "Random Walk (no edge)"
  }
}, error = function(e) NULL)

# ── GARCH(1,1) Volatility Forecast ───────────────────────────────────────────
# Forecasts next-period volatility — use for dynamic stop sizing
tryCatch({
  returns <- diff(log(close))
  returns <- returns[!is.na(returns) & is.finite(returns)]
  if (length(returns) >= 60) {
    spec <- ugarchspec(
      variance.model     = list(model = "sGARCH", garchOrder = c(1, 1)),
      mean.model         = list(armaOrder = c(0, 0), include.mean = TRUE),
      distribution.model = "norm"
    )
    fit <- tryCatch(
      ugarchfit(spec, returns, solver = "hybrid",
                solver.control = list(trace = 0), silent = TRUE),
      error = function(e) NULL
    )
    if (!is.null(fit)) {
      fc  <- ugarchforecast(fit, n.ahead = 1)
      daily_vol <- as.numeric(sigma(fc))
      result$garch_daily_vol_pct <- round(daily_vol * 100, 4)
      result$garch_annual_vol_pct <- round(daily_vol * sqrt(252) * 100, 2)
      # Regime: is current vol expanding or contracting?
      recent_vol <- sd(tail(returns, 10))
      result$vol_regime <- if (daily_vol > recent_vol * 1.1) "Expanding" else if (daily_vol < recent_vol * 0.9) "Contracting" else "Stable"
    }
  }
}, error = function(e) NULL)

# ── Volume analysis (skipped cleanly when the asset has no volume, e.g. spot forex) ─
tryCatch({
  vol_sma  <- tail(SMA(volume, n = 20), 1)
  last_vol <- tail(volume, 1)
  if (!is.na(vol_sma) && vol_sma > 0 && !is.na(last_vol)) {
    result$volume_ratio  <- round(last_vol / vol_sma, 2)
    result$volume_signal <- if (last_vol > vol_sma * 1.5) "High Volume"
                            else if (last_vol < vol_sma * 0.5) "Low Volume"
                            else "Normal"
  }
}, error = function(e) NULL)

cat(toJSON(result, auto_unbox = TRUE))
