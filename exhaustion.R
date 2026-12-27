# exhaustion.R — Exhaustion candle detector for The Grid Archive Trading Agent
# Called from Python via: Rscript --vanilla exhaustion.R <csv_path>
# Outputs: single-line JSON to stdout

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  cat('{"error":"Usage: Rscript exhaustion.R <csv_file> [asset_class]"}')
  quit(status = 1)
}

csv_path    <- args[1]
asset_class <- if (length(args) >= 2) tolower(args[2]) else ""   # e.g. "forex" = spot FX (no real volume)

# ── Tunable constants ─────────────────────────────────────────────────────────
RSI_PERIOD <- 14L   # exhaustion RSI period. Was 5 — RSI(5) whipsawed to 0.6/96 on a
                    # single sparse premarket candle and fed false extremes into the score.
MIN_BARS   <- 50L   # refuse to score a timeframe with fewer bars: too thin for a
                    # reliable read, and the indicators (RSI/z/SMA) sit on noise.

suppressPackageStartupMessages({
  library(TTR)
  library(jsonlite)
})

df <- tryCatch(read.csv(csv_path, stringsAsFactors = FALSE), error = function(e) NULL)
if (is.null(df)) {
  cat(toJSON(list(error = "insufficient_data"), auto_unbox = TRUE))
  quit(status = 0)
}
# Too few bars → emit a clean NONE (not an extreme) so thin series can't fire a signal.
if (nrow(df) < MIN_BARS) {
  cat(toJSON(list(
    signal       = "NONE",
    bottom_score = 0L,
    top_score    = 0L,
    explanation  = "insufficient_bars"
  ), auto_unbox = TRUE))
  quit(status = 0)
}

detect_exhaustion <- function(df, is_spot_fx) {
  close  <- as.numeric(df$Close)
  high   <- as.numeric(df$High)
  low    <- as.numeric(df$Low)
  open   <- as.numeric(df$Open)
  volume <- as.numeric(df$Volume)
  n      <- length(close)

  # Volume is only a meaningful exhaustion factor when the instrument has real
  # traded volume. Spot FX reports 0/NA volume, so vol_spike would be noise — and
  # any series whose volume is entirely 0/NA is treated the same way.
  has_volume <- !is_spot_fx && any(!is.na(volume) & volume > 0)

  result <- list()

  tryCatch({

    # ── RSI(RSI_PERIOD) — see note at top of file (was RSI(5), too whippy) ──────
    rsi5 <- RSI(close, n = RSI_PERIOD, maType = "EMA")

    # ── Z-score: (Close - runMean(Close,20)) / runSD(Close,20) ───────────────
    z_scores <- (close - runMean(close, 20)) / runSD(close, 20)

    # ── Wick ratios (vectorized) ──────────────────────────────────────────────
    body_bottom <- pmin(open, close)
    body_top    <- pmax(open, close)
    range_hl    <- high - low
    range_hl[range_hl == 0] <- NA          # guard against zero-range bars
    lower_wick  <- (body_bottom - low)  / range_hl
    upper_wick  <- (high - body_top)    / range_hl

    # ── Volume spike: Volume > 1.8 * runMean(Volume, 20) ─────────────────────
    vol_sma20   <- runMean(volume, 20)
    vol_spike_v <- volume > 1.8 * vol_sma20

    # ── Bearish divergence (evaluated on last row only) ───────────────────────
    # Price making higher high: close[n] > close[n-5] AND close[n] > close[n-10]
    # RSI5 making lower high:   rsi5[n]  < rsi5[n-5]
    price_hh <- (n > 10) &&
                !is.na(close[n - 5])  && !is.na(close[n - 10]) &&
                close[n] > close[n - 5] && close[n] > close[n - 10]
    rsi_lh   <- (n > 5) &&
                !is.na(rsi5[n]) && !is.na(rsi5[n - 5]) &&
                rsi5[n] < rsi5[n - 5]
    bearish_div <- isTRUE(price_hh) && isTRUE(rsi_lh)

    # ── Extract last-row values ───────────────────────────────────────────────
    rsi5_last   <- as.numeric(tail(rsi5,       1))
    z_last      <- as.numeric(tail(z_scores,   1))
    lwr_last    <- as.numeric(tail(lower_wick, 1))
    uwr_last    <- as.numeric(tail(upper_wick, 1))
    vol_sp_last <- has_volume && isTRUE(tail(vol_spike_v, 1))   # forced off for spot FX / volume-less series
    vol_ratio   <- as.numeric(tail(volume, 1)) / as.numeric(tail(vol_sma20, 1))

    # ── Scoring ───────────────────────────────────────────────────────────────
    bottom_score <- 0L
    top_score    <- 0L
    btm_conds    <- character(0)
    top_conds    <- character(0)

    # bottom_score: rsi5 < 28 = 2pts
    if (!is.na(rsi5_last) && rsi5_last < 28) {
      bottom_score <- bottom_score + 2L
      btm_conds <- c(btm_conds, sprintf("RSI=%.1f (oversold)", rsi5_last))
    }
    # bottom_score: z_score < -2.2 = 2pts
    if (!is.na(z_last) && z_last < -2.2) {
      bottom_score <- bottom_score + 2L
      btm_conds <- c(btm_conds, sprintf("z=%.2f (extreme low)", z_last))
    }
    # bottom_score: lower_wick_ratio > 0.55 = 1pt
    if (!is.na(lwr_last) && lwr_last > 0.55) {
      bottom_score <- bottom_score + 1L
      btm_conds <- c(btm_conds, sprintf("lower wick %.0f%% of range", lwr_last * 100))
    }
    # bottom_score: vol_spike = 1pt
    if (vol_sp_last) {
      bottom_score <- bottom_score + 1L
      btm_conds <- c(btm_conds, sprintf("volume %.1fx average", vol_ratio))
    }

    # top_score: rsi5 > 70 = 2pts
    if (!is.na(rsi5_last) && rsi5_last > 70) {
      top_score <- top_score + 2L
      top_conds <- c(top_conds, sprintf("RSI=%.1f (overbought)", rsi5_last))
    }
    # top_score: z_score > 1.8 = 2pts
    if (!is.na(z_last) && z_last > 1.8) {
      top_score <- top_score + 2L
      top_conds <- c(top_conds, sprintf("z=%.2f (extreme high)", z_last))
    }
    # top_score: upper_wick_ratio > 0.55 = 1pt
    if (!is.na(uwr_last) && uwr_last > 0.55) {
      top_score <- top_score + 1L
      top_conds <- c(top_conds, sprintf("upper wick %.0f%% of range", uwr_last * 100))
    }
    # top_score: bearish_div = 1pt
    if (bearish_div) {
      top_score <- top_score + 1L
      top_conds <- c(top_conds, "bearish RSI divergence")
    }
    # top_score: vol_spike = 1pt
    if (vol_sp_last) {
      top_score <- top_score + 1L
      top_conds <- c(top_conds, sprintf("volume %.1fx average", vol_ratio))
    }

    # ── Signal ────────────────────────────────────────────────────────────────
    signal <- if (bottom_score >= 4) "BOTTOM_EXHAUSTION" else if (top_score >= 4) "TOP_EXHAUSTION" else "NONE"

    # ── Explanation ───────────────────────────────────────────────────────────
    active_conds <- if (signal == "BOTTOM_EXHAUSTION") btm_conds
                    else if (signal == "TOP_EXHAUSTION") top_conds
                    else if (bottom_score >= top_score) btm_conds
                    else top_conds
    explanation <- if (length(active_conds) > 0) paste(active_conds, collapse = ", ")
                   else "No exhaustion conditions met"

    # ── Build result ──────────────────────────────────────────────────────────
    result$bottom_score     <- bottom_score
    result$top_score        <- top_score
    result$rsi5             <- if (!is.na(rsi5_last)) round(rsi5_last, 2) else NULL  # now RSI(RSI_PERIOD); key kept for back-compat
    result$z_score          <- if (!is.na(z_last))    round(z_last,    4) else NULL
    result$lower_wick_ratio <- if (!is.na(lwr_last))  round(lwr_last,  4) else NULL
    result$upper_wick_ratio <- if (!is.na(uwr_last))  round(uwr_last,  4) else NULL
    result$vol_spike        <- vol_sp_last
    result$bearish_div      <- bearish_div
    result$signal           <- signal
    result$explanation      <- explanation

  }, error = function(e) {
    result$error <<- as.character(e$message)
  })

  return(result)
}

# Spot FX (and any volume-less feed) must not score the volume factor.
is_spot_fx <- asset_class %in% c("forex", "fx", "spot_fx")
result <- detect_exhaustion(df, is_spot_fx)
cat(toJSON(result, auto_unbox = TRUE))
