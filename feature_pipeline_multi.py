"""
feature_pipeline_multi.py
==========================
Computes daily factors for every coin in the universe panel,
then applies cross-sectional rank normalisation so that factor
values are comparable across coins at the same point in time.

Two-step process
----------------
1. Time-series features  : compute each factor independently per coin
                           using only that coin's own price history.
2. Cross-sectional rank  : at each date, rank each factor across all
                           available coins and normalise to [0, 1].
                           This makes factor values comparable across
                           coins regardless of scale differences.

Why cross-sectional rank?
-------------------------
BTC's ret_30d = +20% and SOL's ret_30d = +80% are not directly
comparable in a model — SOL is always more volatile. After ranking,
both become percentile scores within the day's cross-section,
capturing their *relative* momentum, which is what matters for
portfolio construction.

Input
-----
    universe_daily.csv   (from universe_builder.py)

Output
------
    features_multi.csv   - panel with raw + rank-normalised factors
                           and forward return targets
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

INPUT_CSV   = "./merged_data/universe_daily.csv"
OUTPUT_CSV  = "./merged_data/features_multi.csv"
OUTPUT_IC   = "./merged_data/ic_report_multi.txt"

# Target horizons (days)
TARGET_HORIZONS = [7, 14]

# Minimum number of coins required in a cross-section to compute ranks
MIN_CROSS_SECTION = 5

# Warmup period per coin before features are usable
# Set to 400 days to cover 365d lookback features + buffer
WARMUP_DAYS = 400

RAW_COLS = ["open", "high", "low", "close", "volume", "quote_volume"]


# ------------------------------------------------------------------
# Time-series feature computation (per coin)
# ------------------------------------------------------------------

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _log_ret(s: pd.Series) -> pd.Series:
    return np.log(s / s.shift(1))


def compute_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute time-series features for a single coin.

    Factor modules (14 total, ~70 features)
    -----------------------------------------
    1.  Momentum            - multi-horizon log returns, 12-1 & 6-1 mom
    2.  MA regime           - price vs MA20/50/100/200, alignment score
    3.  Volatility          - realised vol, Garman-Klass, ATR, vol-of-vol
    4.  Volume & flow       - OBV, dollar vol trend, vol-price confirm
    5.  Candle structure    - wick ratios, close position, body ratio, streak
    6.  Oscillators         - RSI(7/14), MACD, Stochastic %K, BB position/width
    7.  Reversal            - short-term reversal, drawdown, z-scores
    8.  Liquidity           - Amihud illiquidity, turnover ratio, size proxy
    9.  Risk factors        - MAX/MIN return, skewness, downside vol, upside capture
    10. Price levels        - ATH/ATL distance, 52-week high/low, price percentile
    11. Risk-adj momentum   - Sharpe/Sortino/Calmar momentum (vol-normalised)
    12. Trend quality       - consistency, higher-highs, trend efficiency
    13. Microstructure      - VWAP deviation, wick imbalance, overnight/intraday ret
    14. Volume flow         - CMF, Force Index, Accumulation/Distribution ratio

    Research references
    -------------------
    - Jegadeesh & Titman (1993): momentum 12-1
    - Amihud (2002): illiquidity premium
    - Daniel & Moskowitz (2016): volatility-scaled momentum
    - Liu & Zhang (2008): trend consistency
    - Elder (1993): Force Index
    - Chaikin: CMF, Accumulation/Distribution
    - Granville: OBV
    """
    out   = pd.DataFrame(index=df.index)
    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    open_ = df["open"]
    vol   = df["volume"]
    qvol  = df["quote_volume"]

    log_ret = _log_ret(close)
    ann     = np.sqrt(252)

    # ── 1. Momentum ───────────────────────────────────────────────
    out["ret_7d"]   = np.log(close / close.shift(7))
    out["ret_14d"]  = np.log(close / close.shift(14))
    out["ret_30d"]  = np.log(close / close.shift(30))
    out["ret_90d"]  = np.log(close / close.shift(90))
    out["ret_180d"] = np.log(close / close.shift(180))
    out["ret_365d"] = np.log(close / close.shift(365))

    # 12-1 momentum: 12-month return minus most recent month
    # Skips last month to avoid short-term reversal contamination
    out["mom_12_1"] = (np.log(close / close.shift(252))
                       - np.log(close / close.shift(21)))

    # 6-1 momentum (medium-term)
    out["mom_6_1"]  = (np.log(close / close.shift(126))
                       - np.log(close / close.shift(21)))

    # Price acceleration: change in 30d momentum over last 14 days
    ret_30d         = np.log(close / close.shift(30))
    out["price_accel"] = ret_30d - ret_30d.shift(14)

    # ── 2. Moving average regime ──────────────────────────────────
    ma20  = close.rolling(20,  min_periods=10).mean()
    ma50  = close.rolling(50,  min_periods=25).mean()
    ma100 = close.rolling(100, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=100).mean()

    out["price_vs_ma50"]  = (close / ma50.replace(0, np.nan))  - 1
    out["price_vs_ma100"] = (close / ma100.replace(0, np.nan)) - 1
    out["price_vs_ma200"] = (close / ma200.replace(0, np.nan)) - 1
    out["ma50_vs_ma200"]  = (ma50  / ma200.replace(0, np.nan)) - 1
    out["ma20_vs_ma50"]   = (ma20  / ma50.replace(0, np.nan))  - 1

    # MA alignment score: +1 = fully bullish, -1 = fully bearish
    c1 = (close > ma20).astype(float)
    c2 = (ma20  > ma50).astype(float)
    c3 = (ma50  > ma200).astype(float)
    out["ma_alignment"] = (c1 + c2 + c3) / 3.0 * 2 - 1

    # ── 3. Volatility ─────────────────────────────────────────────
    out["vol_7d"]  = log_ret.rolling(7,  min_periods=4).std()  * ann
    out["vol_30d"] = log_ret.rolling(30, min_periods=15).std() * ann
    out["vol_90d"] = log_ret.rolling(90, min_periods=45).std() * ann
    out["vol_regime"] = (out["vol_30d"]
                         / out["vol_90d"].replace(0, np.nan))

    # Garman-Klass volatility (more efficient OHLC estimator)
    ln_hl = np.log(high / low.replace(0, np.nan))
    ln_co = np.log(close / open_.replace(0, np.nan))
    gk    = 0.5 * ln_hl**2 - (2 * np.log(2) - 1) * ln_co**2
    out["gk_vol_21"] = (gk.rolling(21, min_periods=10)
                         .mean()
                         .apply(lambda x: np.sqrt(max(x, 0)) * ann))

    # ATR(14) normalised by close
    prev_c = close.shift(1)
    tr     = pd.concat([high - low,
                        (high - prev_c).abs(),
                        (low  - prev_c).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.rolling(14, min_periods=7).mean() / close

    # Volatility of volatility (vol regime uncertainty)
    out["vol_of_vol"] = (out["vol_30d"]
                         .rolling(30, min_periods=15)
                         .std())

    # ── 4. Volume & flow ──────────────────────────────────────────
    vol_ma20 = vol.rolling(20, min_periods=10).mean()
    vol_ma60 = vol.rolling(60, min_periods=30).mean()
    out["vol_ratio_20"] = vol / vol_ma20.replace(0, np.nan)
    out["vol_ratio_60"] = vol / vol_ma60.replace(0, np.nan)

    # OBV trend (z-score over 20d)
    direction = np.sign(log_ret)
    obv       = (vol * direction).cumsum()
    obv_ma    = obv.rolling(20, min_periods=10).mean()
    obv_std   = obv.rolling(20, min_periods=10).std().replace(0, np.nan)
    out["obv_zscore"] = (obv - obv_ma) / obv_std

    # Dollar volume trend: short MA vs long MA
    dvol_ma14 = qvol.rolling(14, min_periods=7).mean()
    dvol_ma60 = qvol.rolling(60, min_periods=30).mean()
    out["dvol_trend"] = (dvol_ma14
                         / dvol_ma60.replace(0, np.nan)) - 1

    # Volume-price divergence: price up but volume down = bearish
    price_up  = (log_ret > 0).astype(float)
    vol_up    = (vol > vol_ma20).astype(float)
    out["vol_price_confirm"] = (
        price_up.rolling(7, min_periods=4).mean()
        - vol_up.rolling(7, min_periods=4).mean()
    )

    # ── 5. Candle structure ───────────────────────────────────────
    hl = (high - low).replace(0, np.nan)
    body        = pd.concat([open_, close], axis=1)
    upper_body  = body.max(axis=1)
    lower_body  = body.min(axis=1)

    out["close_position"] = (close - low) / hl
    out["upper_wick"]     = (high - upper_body) / hl
    out["lower_wick"]     = (lower_body - low)  / hl
    out["body_ratio"]     = (upper_body - lower_body) / hl   # body / total range
    out["daily_range"]    = hl / close

    # Consecutive up/down days (streak)
    streak_vals = np.zeros(len(close))
    direction_d = np.sign(close.diff().fillna(0))
    for i in range(1, len(close)):
        d = direction_d.iloc[i]
        p = streak_vals[i - 1]
        if d == 0:
            streak_vals[i] = 0
        elif (p > 0 and d > 0) or (p < 0 and d < 0):
            streak_vals[i] = p + d
        else:
            streak_vals[i] = d
    out["streak"] = pd.Series(streak_vals, index=df.index)

    # ── 6. Oscillators ────────────────────────────────────────────
    # RSI(14) normalised to [-1, +1]
    delta    = close.diff()
    gain     = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    loss     = (-delta).clip(lower=0).ewm(com=13, adjust=False).mean()
    rs       = gain / loss.replace(0, np.nan)
    rsi      = 100 - (100 / (1 + rs))
    out["rsi_14"] = (rsi - 50) / 50

    # RSI(7) for shorter-term signals
    gain7    = delta.clip(lower=0).ewm(com=6, adjust=False).mean()
    loss7    = (-delta).clip(lower=0).ewm(com=6, adjust=False).mean()
    rs7      = gain7 / loss7.replace(0, np.nan)
    rsi7     = 100 - (100 / (1 + rs7))
    out["rsi_7"] = (rsi7 - 50) / 50

    # MACD signal gap (normalised by price)
    ema12       = _ema(close, 12)
    ema26       = _ema(close, 26)
    macd_line   = ema12 - ema26
    signal_line = _ema(macd_line, 9)
    out["macd_gap"] = (macd_line - signal_line) / close

    # Stochastic %K normalised to [-1, +1]
    low14  = low.rolling(14,  min_periods=7).min()
    high14 = high.rolling(14, min_periods=7).max()
    stoch  = (close - low14) / (high14 - low14).replace(0, np.nan)
    out["stoch_k"] = stoch * 2 - 1   # scale [0,1] to [-1,+1]

    # Bollinger Band position [0, 1]
    ma20_bb  = close.rolling(20, min_periods=10).mean()
    std20    = close.rolling(20, min_periods=10).std().replace(0, np.nan)
    out["bb_pct"]   = (close - (ma20_bb - 2 * std20)) / (4 * std20)
    out["bb_width"] = (4 * std20) / ma20_bb.replace(0, np.nan)

    # ── 7. Reversal & mean reversion ─────────────────────────────
    # Short-term reversal: last week's return (negative predicts future)
    out["reversal_7d"] = -out["ret_7d"]   # explicit reversal signal

    # Drawdown from rolling 90-day high
    high90 = close.rolling(90, min_periods=30).max()
    out["drawdown_90d"] = (close - high90) / high90

    # Distance from 52-week high (strong momentum / mean reversion signal)
    high252 = close.rolling(252, min_periods=126).max()
    out["dist_52w_high"] = (close - high252) / high252   # always <= 0

    # Runup from rolling 90-day low
    low90 = close.rolling(90, min_periods=30).min()
    out["runup_90d"] = (close - low90) / low90.replace(0, np.nan)

    # Z-score of price relative to 30d and 90d rolling mean
    for w, label in [(30, "30d"), (90, "90d")]:
        mu  = close.rolling(w, min_periods=w // 2).mean()
        sig = close.rolling(w, min_periods=w // 2).std().replace(0, np.nan)
        out[f"zscore_{label}"] = (close - mu) / sig

    # ── 8. Liquidity (Amihud illiquidity & turnover) ──────────────
    # Amihud illiquidity ratio: |return| / dollar_volume
    # Higher = more illiquid; illiquid coins have higher expected returns
    # (liquidity premium), but also higher risk
    amihud = (log_ret.abs() / qvol.replace(0, np.nan)) * 1e6
    out["amihud_21d"] = amihud.rolling(21, min_periods=10).mean()

    # Turnover ratio: volume / rolling mean volume (normalised activity)
    out["turnover_ratio"] = vol / vol.rolling(30, min_periods=15).mean().replace(0, np.nan)

    # Dollar volume percentile (proxy for size / liquidity tier)
    dvol_ma30 = qvol.rolling(30, min_periods=15).mean()
    dvol_ma252 = qvol.rolling(252, min_periods=126).mean()
    out["size_proxy"] = np.log(dvol_ma30.replace(0, np.nan))  # log dollar vol
    out["dvol_vs_history"] = (dvol_ma30 / dvol_ma252.replace(0, np.nan)) - 1

    # ── 9. Risk factors ───────────────────────────────────────────
    # MAX factor: maximum single-day return over past 30 days
    # High MAX predicts underperformance (lottery-ticket premium)
    out["max_ret_30d"] = log_ret.rolling(30, min_periods=15).max()
    out["min_ret_30d"] = log_ret.rolling(30, min_periods=15).min()

    # Return skewness over 30 days
    # Positive skew (lottery) predicts underperformance
    out["skew_30d"] = log_ret.rolling(30, min_periods=15).skew()

    # Downside deviation (semi-deviation): std of negative returns only
    neg_ret = log_ret.clip(upper=0)
    out["downside_vol_30d"] = (neg_ret.rolling(30, min_periods=15).std() * ann)

    # Upside capture: mean positive return / mean negative return magnitude
    def _upside_capture(x):
        pos = x[x > 0].mean() if (x > 0).any() else 0.0
        neg = abs(x[x < 0].mean()) if (x < 0).any() else 1e-8
        return pos / neg if neg > 0 else 1.0

    out["upside_capture_30d"] = log_ret.rolling(30, min_periods=15).apply(
        _upside_capture, raw=True
    )

    # ── 10. Price levels ──────────────────────────────────────────
    # All-time-high distance (expanding max)
    ath = close.expanding().max()
    out["dist_ath"] = (close - ath) / ath   # always <= 0

    # All-time-low distance
    atl = close.expanding().min()
    out["dist_atl"] = (close - atl) / atl.replace(0, np.nan)   # always >= 0

    # 52-week low distance
    low252 = close.rolling(252, min_periods=126).min()
    out["dist_52w_low"] = (close - low252) / low252.replace(0, np.nan)

    # ── 11. Risk-adjusted momentum (Sharpe-style) ─────────────────
    # Sharpe momentum: risk-adjusted return over multiple horizons
    # Better than raw momentum because it accounts for volatility
    # Proven effective: Sharpe (1994), Daniel & Moskowitz (2016)
    for w in [30, 90]:
        mu_w  = log_ret.rolling(w, min_periods=w // 2).mean()
        std_w = log_ret.rolling(w, min_periods=w // 2).std().replace(0, np.nan)
        out[f"sharpe_mom_{w}d"] = mu_w / std_w * np.sqrt(252)

    # Sortino momentum: penalise only downside volatility
    neg_ret_s = log_ret.clip(upper=0)
    sortino_vol = neg_ret_s.rolling(30, min_periods=15).std().replace(0, np.nan)
    out["sortino_mom_30d"] = (log_ret.rolling(30, min_periods=15).mean()
                              / sortino_vol * np.sqrt(252))

    # Calmar proxy: 90d return / 90d max drawdown magnitude
    ret_90   = np.log(close / close.shift(90))
    high90_c = close.rolling(90, min_periods=30).max()
    dd90     = ((close - high90_c) / high90_c).replace(0, np.nan)
    out["calmar_proxy_90d"] = ret_90 / dd90.abs()

    # ── 12. Trend quality & consistency ───────────────────────────
    # Fraction of up days over various windows
    # High consistency = trending coin, not just spike-and-crash
    # Liu & Zhang (2008): consistent winners outperform
    for w in [14, 30]:
        out[f"trend_consistency_{w}d"] = (
            (log_ret > 0).rolling(w, min_periods=w // 2).mean()
        )

    # Higher highs: fraction of days where close > close 5 days ago
    # Captures trend persistence beyond simple return
    out["higher_highs_14d"] = (
        (close > close.shift(5)).rolling(14, min_periods=7).mean()
    )

    # Trend efficiency: net move / total path length
    # 1.0 = perfectly straight trend, lower = choppy
    net_move  = (close - close.shift(14)).abs()
    total_path = log_ret.abs().rolling(14, min_periods=7).sum() * close.shift(14)
    out["trend_efficiency_14d"] = (net_move
                                   / total_path.replace(0, np.nan))

    # ── 13. VWAP deviation & market microstructure ────────────────
    # VWAP is the "fair value" reference for institutional traders
    # Large deviation from VWAP signals mean-reversion opportunity
    typical = (high + low + close) / 3
    vwap7   = ((typical * vol).rolling(7,  min_periods=3).sum()
               / vol.rolling(7,  min_periods=3).sum().replace(0, np.nan))
    vwap21  = ((typical * vol).rolling(21, min_periods=10).sum()
               / vol.rolling(21, min_periods=10).sum().replace(0, np.nan))
    out["vwap_dev_7d"]  = (close - vwap7)  / vwap7.replace(0, np.nan)
    out["vwap_dev_21d"] = (close - vwap21) / vwap21.replace(0, np.nan)

    # Wick imbalance: asymmetry between upper and lower wicks
    # Positive = more upper wick = selling pressure = bearish
    out["wick_imbalance"] = (out["upper_wick"] - out["lower_wick"])

    # Close-to-open return: overnight sentiment
    out["close_to_open"] = np.log(open_ / close.shift(1))

    # Intraday return: open-to-close
    out["intraday_ret"] = np.log(close / open_)

    # ── 14. Volume flow indicators ────────────────────────────────
    # Chaikin Money Flow (CMF): measures buying/selling pressure
    # Positive = net buying, negative = net selling
    mfm  = ((close - low) - (high - close)) / hl   # money flow multiplier
    mfv  = mfm * vol                                 # money flow volume
    out["cmf_20"] = (mfv.rolling(20, min_periods=10).sum()
                     / vol.rolling(20, min_periods=10).sum().replace(0, np.nan))

    # Force Index: price change × volume (Elder 1993)
    # Captures both direction and conviction of moves
    force = log_ret * vol
    out["force_index_13d"] = _ema(force, 13) / vol.rolling(13).mean().replace(0, np.nan)

    # Accumulation/Distribution: tracks whether price closes in upper
    # or lower part of range, weighted by volume
    ad_flow = mfm * vol
    out["ad_ratio_20d"] = (ad_flow.rolling(20, min_periods=10).sum()
                           / (vol.rolling(20, min_periods=10).sum()
                              .replace(0, np.nan)))

    return out


# ------------------------------------------------------------------
# Forward return targets (per coin)
# ------------------------------------------------------------------

def compute_targets(df: pd.DataFrame,
                    horizons: list = TARGET_HORIZONS) -> pd.DataFrame:
    out   = pd.DataFrame(index=df.index)
    close = df["close"]
    for h in horizons:
        fwd = np.log(close.shift(-h) / close)
        out[f"fwd_ret_{h}d"]  = fwd
        out[f"fwd_sign_{h}d"] = (fwd > 0).astype(float)
    return out


# ------------------------------------------------------------------
# Process all coins
# ------------------------------------------------------------------

def build_ts_panel(universe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute time-series features and targets for every coin.
    Returns the full panel with raw + feature + target columns.
    """
    print("\n[TS FEATURES] Computing per-coin features...")
    results = []

    for symbol, grp in universe.groupby("symbol"):
        grp = grp.sort_values("date").copy()
        grp = grp.set_index("date")

        feat    = compute_ts_features(grp)
        targets = compute_targets(grp)

        coin_df = pd.concat([grp[RAW_COLS], feat, targets], axis=1)
        coin_df["symbol"] = symbol
        coin_df = coin_df.reset_index().rename(columns={"index": "date"})

        # Drop warmup rows
        coin_df = coin_df.iloc[WARMUP_DAYS:].copy()
        results.append(coin_df)

        print(f"  {symbol:<12} {len(coin_df):>5} rows  "
              f"({coin_df['date'].min().date()} -> "
              f"{coin_df['date'].max().date()})")

    panel = pd.concat(results, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    print(f"\n[TS FEATURES] Panel: {len(panel):,} rows  "
          f"| {panel['symbol'].nunique()} coins")
    return panel


# ------------------------------------------------------------------
# Cross-sectional rank normalisation
# ------------------------------------------------------------------

def cross_sectional_rank(panel: pd.DataFrame,
                         feature_cols: list) -> pd.DataFrame:
    """
    At each date, rank each feature across all available coins.
    Normalise ranks to [0, 1].

    Only dates with >= MIN_CROSS_SECTION coins are processed.
    Coins with fewer than MIN_CROSS_SECTION peers on a given date
    get NaN ranks (they won't be traded that day).

    New columns: {feature}_rank for each feature.
    """
    print(f"\n[CS RANK] Normalising {len(feature_cols)} features "
          f"cross-sectionally...")

    rank_cols = {}
    for feat in feature_cols:
        rank_cols[f"{feat}_rank"] = np.nan

    panel = panel.copy()
    for col in rank_cols:
        panel[col] = np.nan

    dates_with_enough = (panel.groupby("date")["symbol"]
                         .count() >= MIN_CROSS_SECTION)
    valid_dates = dates_with_enough[dates_with_enough].index

    for date in valid_dates:
        mask = panel["date"] == date
        for feat in feature_cols:
            vals = panel.loc[mask, feat]
            if vals.notna().sum() < MIN_CROSS_SECTION:
                continue
            # Rank normalised to [0, 1]
            panel.loc[mask, f"{feat}_rank"] = (
                vals.rank(pct=True, na_option="keep")
            )

    n_rank_cols = len(feature_cols)
    print(f"[CS RANK] Added {n_rank_cols} rank columns  "
          f"(suffix: _rank)")
    return panel


# ------------------------------------------------------------------
# IC report
# ------------------------------------------------------------------

def ic_report(panel: pd.DataFrame,
              feature_cols: list,
              target: str = "fwd_ret_7d",
              output_path: str = OUTPUT_IC) -> None:
    """
    Compute Spearman IC for each feature vs target,
    both raw and cross-sectionally ranked.
    """
    records = []
    rank_cols = [f"{f}_rank" for f in feature_cols
                 if f"{f}_rank" in panel.columns]

    for col in feature_cols + rank_cols:
        if col not in panel.columns:
            continue
        overlap = panel[[col, target]].dropna()
        if len(overlap) < 100:
            continue
        ic = overlap[col].corr(overlap[target], method="spearman")
        records.append({"feature": col, "IC": round(ic, 4),
                        "n": len(overlap)})

    ic_df = (pd.DataFrame(records)
             .set_index("feature")
             .sort_values("IC", key=abs, ascending=False))

    lines = [
        "=" * 60,
        f"IC REPORT  |  target: {target}",
        f"Panel rows: {len(panel):,}  |  Coins: {panel['symbol'].nunique()}",
        "=" * 60,
        ic_df.to_string(),
    ]
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\n[IC] Report written -> {output_path}")
    print("\nTop 10 features by |IC|:")
    print(ic_df.head(10).to_string())


# ------------------------------------------------------------------
# Market-wide regime features (cross-sectional, computed after TS)
# ------------------------------------------------------------------

def add_market_regime_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Add cross-sectional market regime features that are the same for
    all coins on a given date. These help the model distinguish between
    normal market conditions and systemic crashes (e.g. LUNA, FTX).

    Features added:
        market_ret_7d      - equal-weight mean 7d return across all coins
                             (negative = broad market selloff)
        market_ret_30d     - equal-weight mean 30d return
        market_vol_30d     - equal-weight mean 30d realised vol
                             (high = risk-off / panic regime)
        cross_sect_std_7d  - std of 7d returns across coins
                             (high = dispersion, coins moving differently)
                             (low  = all coins crashing together)
        market_breadth     - fraction of coins with ret_7d > 0
                             (< 0.3 = broad selloff, > 0.7 = broad rally)
        market_momentum    - market_ret_30d / market_vol_30d
                             (Sharpe-like market regime indicator)

    All features are computed from the cross-section and then broadcast
    back to every coin row for that date — they are the same value for
    all coins on a given day, acting as a market context signal.
    """
    print("\n[REGIME] Adding market-wide regime features...")

    # Compute cross-sectional aggregates per date
    cs = panel.groupby("date").agg(
        market_ret_7d     = ("ret_7d",   "mean"),
        market_ret_30d    = ("ret_30d",  "mean"),
        market_vol_30d    = ("vol_30d",  "mean"),
        cross_sect_std_7d = ("ret_7d",   "std"),
        market_breadth    = ("ret_7d",   lambda x: (x > 0).mean()),
    ).reset_index()

    # Market momentum: risk-adjusted market return
    cs["market_momentum"] = (
        cs["market_ret_30d"]
        / cs["market_vol_30d"].replace(0, np.nan)
    )

    # Smooth market_breadth over 14 days to reduce noise
    cs = cs.sort_values("date")
    cs["market_breadth_ma14"] = (cs["market_breadth"]
                                  .rolling(14, min_periods=7)
                                  .mean())

    # Merge back to panel (same value for all coins on a given date)
    regime_cols = [
        "market_ret_7d", "market_ret_30d", "market_vol_30d",
        "cross_sect_std_7d", "market_breadth", "market_momentum",
        "market_breadth_ma14",
    ]
    panel = panel.merge(cs[["date"] + regime_cols],
                        on="date", how="left")

    print(f"[REGIME] Added {len(regime_cols)} market regime features")
    return panel, regime_cols


# ------------------------------------------------------------------
# Feature screening: IC filter + Lasso
# ------------------------------------------------------------------

def screen_features(panel: pd.DataFrame,
                    feat_cols: list,
                    target: str = "fwd_ret_7d") -> list:
    """
    Two-step feature screening.

    Step 1 — IC Filter (Spearman, |IC| > IC_MIN_ABS)
        Remove factors with no meaningful monotonic relationship
        with the target. Hard cutoff.

    Step 2 — Ridge importance ranking
        Fit RidgeCV on IC-surviving features. Ridge keeps all
        coefficients non-zero (unlike Lasso which over-zeroes in
        low signal-to-noise settings like crypto).
        Drop the bottom RIDGE_DROP_PCT of features by |coefficient|
        — these are factors that Ridge considers marginally useful
        even after seeing the others.

    Why Ridge instead of Lasso?
        Lasso drives correlated features to exactly zero, which is
        aggressive when signal is weak. With only IC ~0.03, Lasso
        tends to zero out almost everything. Ridge shrinks all
        coefficients proportionally, preserving more features while
        still ranking them by importance.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit

    IC_MIN_ABS    = 0.02    # step 1 hard cutoff
    RIDGE_DROP_PCT = 0.30   # drop bottom 30% by Ridge |coef| in step 2
    RIDGE_ALPHAS  = np.logspace(-2, 4, 60)
    RIDGE_FOLDS   = 5

    print(f"\n[SCREEN] Starting with {len(feat_cols)} features...")

    # ── Step 1: IC filter ────────────────────────────────────────
    passed_ic = []
    ic_map    = {}
    for col in feat_cols:
        overlap = panel[[col, target]].dropna()
        if len(overlap) < 500:
            continue
        ic = overlap[col].corr(overlap[target], method="spearman")
        ic_map[col] = ic
        if abs(ic) >= IC_MIN_ABS:
            passed_ic.append(col)

    print(f"[SCREEN] Step 1 IC (|IC|>={IC_MIN_ABS}): "
          f"{len(feat_cols)} -> {len(passed_ic)} features")

    if len(passed_ic) == 0:
        print("[SCREEN] No features passed IC filter, keeping all")
        return feat_cols

    if len(passed_ic) <= 5:
        # Too few to run Ridge meaningfully
        print("[SCREEN] Too few IC-passing features, skipping Ridge")
        return passed_ic

    # ── Step 2: Ridge importance ranking ─────────────────────────
    data = panel[passed_ic + [target]].dropna()
    if len(data) < 1000:
        print("[SCREEN] Too few samples for Ridge, using IC-only result")
        return passed_ic

    X = data[passed_ic].values
    y = data[target].values

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)

    tscv  = TimeSeriesSplit(n_splits=RIDGE_FOLDS)
    ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=tscv)
    ridge.fit(X_s, y)

    # Rank features by absolute Ridge coefficient
    coef_series = pd.Series(np.abs(ridge.coef_), index=passed_ic)
    coef_series = coef_series.sort_values(ascending=False)

    # Drop bottom RIDGE_DROP_PCT
    n_keep = max(5, int(np.ceil(len(coef_series) * (1 - RIDGE_DROP_PCT))))
    selected = coef_series.head(n_keep).index.tolist()

    # Always keep price_vs_ma200 if it passed IC — needed for regime filter
    if "price_vs_ma200" in passed_ic and "price_vs_ma200" not in selected:
        selected.append("price_vs_ma200")
        print("[SCREEN] price_vs_ma200 force-kept (needed for regime filter)")

    print(f"[SCREEN] Step 2 Ridge (alpha={ridge.alpha_:.2e}, "
          f"drop bottom {RIDGE_DROP_PCT:.0%}): "
          f"{len(passed_ic)} -> {len(selected)} features")

    # Show final selected features with IC and Ridge coef
    print(f"[SCREEN] Final selected: {len(selected)} features")
    for col in sorted(selected,
                      key=lambda c: abs(ic_map.get(c, 0)),
                      reverse=True)[:20]:
        ic  = ic_map.get(col, 0)
        rc  = coef_series.get(col, 0)
        print(f"  {col:<38} IC={ic:>+.4f}  Ridge={rc:.4f}")

    return selected


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    print("=" * 55)
    print("Multi-coin Feature Pipeline")
    print("=" * 55)

    Path("./merged_data").mkdir(parents=True, exist_ok=True)

    # Load universe
    universe = pd.read_csv(INPUT_CSV, parse_dates=["date"])
    print(f"[DATA] {len(universe):,} rows  "
          f"| {universe['symbol'].nunique()} coins  "
          f"| {universe['date'].min().date()} -> "
          f"{universe['date'].max().date()}")

    # Build time-series features
    panel = build_ts_panel(universe)

    # Add market-wide regime features
    panel, regime_cols = add_market_regime_features(panel)

    # Identify feature columns
    target_cols = [c for c in panel.columns if c.startswith("fwd_")]
    feat_cols   = [c for c in panel.columns
                   if c not in RAW_COLS + target_cols + ["date", "symbol"]]

    # Cross-sectional rank normalisation (coin-level features only)
    rank_these = [c for c in feat_cols if c not in regime_cols]
    panel = cross_sectional_rank(panel, rank_these)

    # All feature columns including rank columns
    rank_cols   = [f"{c}_rank" for c in rank_these
                   if f"{c}_rank" in panel.columns]
    all_feat    = feat_cols + rank_cols

    # Clean up inf / NaN
    panel[rank_cols] = (panel[rank_cols]
                        .replace([np.inf, -np.inf], np.nan)
                        .fillna(0.5))
    panel[feat_cols] = panel[feat_cols].replace([np.inf, -np.inf], np.nan)

    # ── Feature screening: IC + Lasso ────────────────────────────
    selected_features = screen_features(panel, all_feat, target="fwd_ret_7d")

    # Keep only: date, symbol, raw OHLCV, selected features, targets
    keep_cols = (["date", "symbol"]
                 + [c for c in RAW_COLS if c in panel.columns]
                 + selected_features
                 + target_cols)
    panel_out = panel[[c for c in keep_cols if c in panel.columns]]

    print(f"\n[OUTPUT] Saving {len(selected_features)} selected features "
          f"(from {len(all_feat)} total)")

    # Save selected feature list for reference
    feat_list_path = OUTPUT_CSV.replace(".csv", "_selected_features.txt")
    with open(feat_list_path, "w") as f:
        f.write("\n".join(selected_features))
    print(f"[OUTPUT] Feature list -> {feat_list_path}")

    panel_out.to_csv(OUTPUT_CSV, index=False)
    print(f"[OUTPUT] -> {OUTPUT_CSV}  {panel_out.shape}")

    # IC report on selected features only
    ic_report(panel_out, selected_features, target="fwd_ret_7d")

    print("\nAll done.")


if __name__ == "__main__":
    main()
