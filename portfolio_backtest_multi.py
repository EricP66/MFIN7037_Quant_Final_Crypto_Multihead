"""
portfolio_backtest_multi.py
===========================
Cross-sectional long-only portfolio backtest for 15-coin universe.

Strategy
--------
At each weekly rebalance date:
    1. Rank all available coins by pred_ret (model output)
    2. Select top TOP_PCT of coins -> long portfolio
    3. Weight: equal weight within the long basket
    4. Regime filter: only hold coins where price > MA200
    5. Apply turnover limit and transaction costs

Rebalancing: every 7 days (matches fwd_ret_7d horizon)
Direction:   Long-only
Benchmark:   Equal-weight buy & hold of all available coins

Inputs
------
    oos_predictions_multi.csv    (from train_model_multi.py)
    features_multi.csv           (for MA200 regime filter)

Outputs
-------
    portfolio_report_multi.txt
    portfolio_plots_multi.png
    portfolio_positions_multi.csv
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

OOS_CSV       = "./merged_data/oos_predictions_multi.csv"
FEATURES_CSV  = "./merged_data/features_multi.csv"
OUTPUT_REPORT = "./merged_data/portfolio_report_multi.txt"
OUTPUT_PLOT   = "./merged_data/portfolio_plots_multi.png"
OUTPUT_POS    = "./merged_data/portfolio_positions_multi.csv"

# --- Portfolio construction ---
TOP_PCT            = 0.30    # top 30% of coins -> long (≈ 4-5 coins)
REBAL_EVERY_N_DAYS = 7       # rebalance every 7 days
WEIGHTING          = "signal" # "equal" | "signal" (weight by pred_ret strength)

# --- Bear market full cash filter ---
# When the ENTIRE market is in a deep bear, go to 100% cash.
# This overrides the per-coin regime filter and individual signals.
# Conditions (both must be true to trigger cash):
#   1. market_breadth_ma14 < BEAR_BREADTH_THRESH
#      (fewer than 40% of coins in uptrend over past 14 days)
#   2. Average price_vs_ma200 across all coins < BEAR_MA200_THRESH
#      (market as a whole is below the 200-day MA)
USE_BEAR_CASH_FILTER  = True
BEAR_BREADTH_THRESH   = 0.40   # < 40% coins above their own MA → bear
BEAR_MA200_THRESH     = -0.05  # avg price_vs_ma200 < -5% → bear

# --- Regime filter (per-coin) ---
USE_REGIME_FILTER   = True
REGIME_THRESHOLD    = -0.15
MIN_HOLDINGS        = 3

# --- Risk limits ---
MAX_WEIGHT_PER_COIN = 0.40   # max single coin weight (40%)

# --- Cost model ---
TAKER_FEE     = 0.0004
SLIPPAGE      = 0.0002
COST_PER_SIDE = TAKER_FEE + SLIPPAGE

# --- Capital ---
INITIAL_CAPITAL = 10_000.0

# --- Holdout ---
HOLDOUT_START = "2024-01-01"

# --- Annualisation ---
DAYS_PER_YEAR = 365


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------

def load_data() -> tuple:
    print("[LOAD] Reading OOS predictions...")
    oos = pd.read_csv(OOS_CSV, parse_dates=["date"])
    oos = oos.sort_values(["date", "symbol"]).reset_index(drop=True)
    print(f"  OOS: {len(oos):,} rows  "
          f"| {oos['symbol'].nunique()} coins  "
          f"| {oos['date'].min().date()} -> {oos['date'].max().date()}")

    print("[LOAD] Reading features for regime filter...")
    feat = pd.read_csv(FEATURES_CSV, parse_dates=["date"])

    # ── Per-coin MA200 regime ─────────────────────────────────────
    # Always recompute from close so it works regardless of screening
    close_df = feat[["date", "symbol", "close"]].drop_duplicates()
    close_df = close_df.sort_values(["symbol", "date"])
    close_df["ma200"] = (close_df.groupby("symbol")["close"]
                         .transform(lambda x:
                             x.rolling(200, min_periods=100).mean()))
    close_df["price_vs_ma200"] = (
        close_df["close"] / close_df["ma200"].replace(0, np.nan) - 1
    )
    coin_regime = close_df[["date", "symbol", "price_vs_ma200"]]

    oos = oos.merge(coin_regime, on=["date", "symbol"], how="left")
    oos["price_vs_ma200"] = oos["price_vs_ma200"].fillna(0)

    # ── Average MA200 across all coins per date ───────────────────
    avg_ma200 = (coin_regime.groupby("date")["price_vs_ma200"]
                 .mean()
                 .reset_index()
                 .rename(columns={"price_vs_ma200": "avg_price_vs_ma200"}))
    oos = oos.merge(avg_ma200, on="date", how="left")
    oos["avg_price_vs_ma200"] = oos["avg_price_vs_ma200"].fillna(0)

    # ── Market-wide breadth / vol signals ────────────────────────
    # These come from features_multi.csv if available,
    # otherwise compute from OOS actual returns as fallback
    market_cols = ["date", "market_breadth_ma14", "market_ret_7d",
                   "market_ret_30d", "market_vol_30d"]
    available   = [c for c in market_cols if c in feat.columns]

    if len(available) > 1:   # at least one market col besides date
        market_feat = (feat[available]
                       .drop_duplicates(subset=["date"])
                       .sort_values("date"))
        oos = oos.merge(market_feat, on="date", how="left")
    else:
        # Fallback: compute market_breadth_ma14 from OOS actual_ret_1d
        print("[LOAD] Market regime cols not in features — computing fallback...")
        daily_breadth = (oos.groupby("date")["actual_ret_1d"]
                         .apply(lambda x: (x > 0).mean())
                         .reset_index()
                         .rename(columns={"actual_ret_1d": "market_breadth"}))
        daily_breadth = daily_breadth.sort_values("date")
        daily_breadth["market_breadth_ma14"] = (
            daily_breadth["market_breadth"]
            .rolling(14, min_periods=7).mean()
        )
        oos = oos.merge(
            daily_breadth[["date", "market_breadth_ma14"]],
            on="date", how="left"
        )

    # Fill any remaining NaN with neutral values
    for col in ["market_breadth_ma14", "market_ret_7d",
                "market_ret_30d", "market_vol_30d"]:
        if col in oos.columns:
            oos[col] = oos[col].fillna(0.5 if "breadth" in col else 0)
        else:
            oos[col] = 0.5 if "breadth" in col else 0

    return oos


# ------------------------------------------------------------------
# Build rebalance calendar
# ------------------------------------------------------------------

def get_rebal_dates(dates: pd.Series) -> list:
    """Every REBAL_EVERY_N_DAYS-th unique date in the OOS period."""
    unique_dates = sorted(dates.unique())
    return [d for i, d in enumerate(unique_dates)
            if i % REBAL_EVERY_N_DAYS == 0]


# ------------------------------------------------------------------
# Portfolio construction at a single rebalance date
# ------------------------------------------------------------------

def is_bear_market(day_df: pd.DataFrame) -> bool:
    """
    Returns True if the overall market is in a deep bear regime.
    When True, the portfolio goes to 100% cash regardless of signals.

    Conditions (both must hold):
        1. market_breadth_ma14 < BEAR_BREADTH_THRESH
           Fewer than 40% of coins have been in uptrend over past 14 days
        2. avg_price_vs_ma200 < BEAR_MA200_THRESH
           The average coin is more than 5% below its 200-day MA
    """
    if not USE_BEAR_CASH_FILTER:
        return False

    row = day_df.iloc[0]

    breadth  = row.get("market_breadth_ma14", 1.0)
    avg_ma200 = row.get("avg_price_vs_ma200", 0.0)

    in_bear = (breadth  < BEAR_BREADTH_THRESH and
               avg_ma200 < BEAR_MA200_THRESH)
    return bool(in_bear)


def build_portfolio(day_df: pd.DataFrame) -> pd.Series:
    """
    Build target weights for a single rebalance date.

    Step 0: Check bear market filter — if triggered, return empty (cash).
    Step 1: Per-coin regime filter (exclude deep bear coins).
    Step 2: Select top TOP_PCT by pred_ret.
    Step 3: Signal-weighted (proportional to pred_ret strength).
    Step 4: Cap at MAX_WEIGHT_PER_COIN and renormalise.
    """
    # Step 0: Full cash in absolute bear market
    if is_bear_market(day_df):
        return pd.Series(dtype=float)   # empty = 100% cash

    df = day_df.copy().sort_values("pred_ret", ascending=False)

    # Step 1: Per-coin regime filter
    if USE_REGIME_FILTER:
        threshold = REGIME_THRESHOLD
        filtered  = df[df["price_vs_ma200"] > threshold]
        while len(filtered) < MIN_HOLDINGS and threshold > -1.0:
            threshold -= 0.10
            filtered   = df[df["price_vs_ma200"] > threshold]
        df = filtered if len(filtered) >= 1 else df

    if len(df) == 0:
        return pd.Series(dtype=float)

    # Step 2: Select top TOP_PCT
    n_long   = max(MIN_HOLDINGS, int(np.ceil(len(df) * TOP_PCT)))
    selected = df.head(n_long).copy()

    if len(selected) == 0:
        return pd.Series(dtype=float)

    # Step 3: Signal-weighted
    vals = selected["pred_ret"].values
    vals = vals - vals.min() + 1e-8
    w    = pd.Series(vals, index=selected.index)
    w    = w / w.sum()

    # Step 4: Cap and renormalise
    w = w.clip(upper=MAX_WEIGHT_PER_COIN)
    w = w / w.sum()
    return w


# ------------------------------------------------------------------
# Main simulation
# ------------------------------------------------------------------

def run_simulation(oos: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[SIM] Rebalancing every {REBAL_EVERY_N_DAYS} days  "
          f"| Top {TOP_PCT:.0%} long  "
          f"| Bear cash filter: {USE_BEAR_CASH_FILTER}")

    all_dates   = sorted(oos["date"].unique())
    rebal_dates = set(get_rebal_dates(pd.Series(all_dates)))

    nav          = INITIAL_CAPITAL
    current_w    = pd.Series(dtype=float)
    records      = []
    bear_days    = 0

    for date in all_dates:
        day_df = oos[oos["date"] == date].set_index("symbol")

        if date in rebal_dates:
            target_w  = build_portfolio(day_df)
            in_bear   = is_bear_market(day_df)
        else:
            target_w  = current_w.copy()
            in_bear   = is_bear_market(day_df)
            # If market just entered bear, liquidate immediately
            if in_bear and len(current_w) > 0:
                target_w = pd.Series(dtype=float)

        if in_bear:
            bear_days += 1

        all_symbols = target_w.index.tolist()
        prev_w      = current_w.reindex(all_symbols).fillna(0.0)

        # Also account for cost of closing positions when going to cash
        if len(target_w) == 0 and len(current_w) > 0:
            close_cost = (current_w * COST_PER_SIDE).sum()
        else:
            tgt_w     = target_w.reindex(all_symbols).fillna(0.0)
            delta_w   = (tgt_w - prev_w).abs()
            close_cost = (delta_w * COST_PER_SIDE).sum()

        nav_after_cost = nav * (1.0 - close_cost)

        # Apply daily returns
        pnl = 0.0
        tgt_w = target_w.reindex(all_symbols).fillna(0.0) if all_symbols else pd.Series(dtype=float)
        for sym, w in tgt_w.items():
            if w == 0:
                continue
            if sym in day_df.index and not pd.isna(
                    day_df.loc[sym, "actual_ret_1d"]):
                pnl += w * day_df.loc[sym, "actual_ret_1d"]

        nav_new = nav_after_cost * (1.0 + pnl)
        net_ret = (nav_new - nav) / nav if nav > 0 else 0.0

        records.append({
            "date":        date,
            "nav":         round(nav_new, 4),
            "net_ret":     round(net_ret, 6),
            "cost_frac":   round(close_cost, 6),
            "n_holdings":  (tgt_w > 0).sum() if len(tgt_w) > 0 else 0,
            "is_rebal":    date in rebal_dates,
            "in_bear":     in_bear,
            "holdings":    ",".join(tgt_w[tgt_w > 0].index.tolist())
                           if len(tgt_w) > 0 else "CASH",
        })

        nav       = nav_new
        current_w = target_w.copy()

    result = pd.DataFrame(records).set_index("date")
    pct_bear = bear_days / len(all_dates) * 100
    print(f"[SIM] Done.  Final NAV: ${nav:>10,.2f}  |  "
          f"Bear/cash days: {bear_days} ({pct_bear:.1f}%)")
    return result


# ------------------------------------------------------------------
# Equal-weight buy & hold benchmark
# ------------------------------------------------------------------

def compute_bh_benchmark(oos: pd.DataFrame) -> pd.Series:
    """
    Equal-weight buy & hold of all coins available each day.
    Rebalanced daily (no cost) — pure benchmark.
    """
    daily_ret = (oos.groupby("date")
                 .apply(lambda g: g["actual_ret_1d"].mean())
                 .rename("bh_ret"))
    return daily_ret


# ------------------------------------------------------------------
# Performance metrics
# ------------------------------------------------------------------

def calc_metrics(ret: pd.Series, label: str = "") -> dict:
    r = ret.dropna()
    if len(r) < 5:
        return {"label": label}
    total    = (1 + r).prod() - 1
    n        = len(r)
    ann_ret  = (1 + total) ** (DAYS_PER_YEAR / n) - 1
    ann_vol  = r.std() * np.sqrt(DAYS_PER_YEAR)
    sharpe   = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum      = (1 + r).cumprod()
    max_dd   = ((cum / cum.cummax()) - 1).min()
    calmar   = ann_ret / abs(max_dd) if max_dd != 0 else np.nan
    down_std = r[r < 0].std() * np.sqrt(DAYS_PER_YEAR)
    sortino  = ann_ret / down_std if down_std > 0 else np.nan
    wins     = r[r > 0].sum()
    losses   = r[r < 0].sum()
    pf       = wins / abs(losses) if losses != 0 else np.nan
    return {
        "label":    label,
        "total":    round(total,   4),
        "ann_ret":  round(ann_ret, 4),
        "ann_vol":  round(ann_vol, 4),
        "sharpe":   round(sharpe,  4),
        "sortino":  round(sortino, 4),
        "max_dd":   round(max_dd,  4),
        "calmar":   round(calmar,  4),
        "hit_rate": round((r > 0).mean(), 4),
        "pf":       round(pf,      4),
    }


# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------

def make_plots(result: pd.DataFrame, bh_ret: pd.Series,
               output_path: str) -> None:
    holdout_ts = pd.Timestamp(HOLDOUT_START)
    fig = plt.figure(figsize=(18, 18))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    blue  = "#2563eb"
    gray  = "#6b7280"
    red   = "#ef4444"
    amber = "#f59e0b"
    green = "#16a34a"

    # Panel A: NAV vs B&H (full width)
    ax1 = fig.add_subplot(gs[0, :])
    nav_norm = result["nav"] / INITIAL_CAPITAL

    # B&H cumulative return
    bh_aligned = bh_ret.reindex(result.index).fillna(0)
    bh_cum      = (1 + bh_aligned).cumprod()
    bh_norm     = bh_cum / bh_cum.iloc[0]

    ax1.axvspan(holdout_ts, result.index[-1],
                alpha=0.08, color=amber, label="Holdout")
    ax1.plot(bh_norm.index,  bh_norm.values,
             color=gray, linewidth=1.2, alpha=0.85,
             label="Equal-weight Buy & Hold (all coins)")
    ax1.plot(nav_norm.index, nav_norm.values,
             color=blue, linewidth=1.8,
             label=f"Portfolio (top {TOP_PCT:.0%} long, net of costs)")
    ax1.axhline(1.0, color="black", linewidth=0.5, linestyle="--")

    # Annotate final values
    ax1.annotate(f"{nav_norm.iloc[-1]:.1f}x",
                 xy=(result.index[-1], nav_norm.iloc[-1]),
                 xytext=(-55, 6), textcoords="offset points",
                 fontsize=9, color=blue, fontweight="500")
    ax1.annotate(f"{bh_norm.iloc[-1]:.1f}x",
                 xy=(result.index[-1], bh_norm.iloc[-1]),
                 xytext=(-55, -16), textcoords="offset points",
                 fontsize=9, color=gray, fontweight="500")

    ax1.set_title("Portfolio NAV vs Equal-weight Buy & Hold",
                  fontsize=12, fontweight="bold")
    ax1.set_ylabel("Normalised value (1.0 = start)")
    ax1.legend(fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", rotation=20)

    # Panel B: Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    cum_s  = (1 + result["net_ret"]).cumprod()
    dd_s   = (cum_s / cum_s.cummax()) - 1
    dd_bh  = bh_norm / bh_norm.cummax() - 1
    ax2.fill_between(dd_s.index, dd_s.values, 0,
                     color=red, alpha=0.45, label="Portfolio")
    ax2.plot(dd_bh.index, dd_bh.values,
             color=gray, linewidth=0.8, alpha=0.6, label="B&H")
    ax2.axvspan(holdout_ts, result.index[-1], alpha=0.06, color=amber)
    ax2.set_title("Drawdown comparison", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Drawdown")
    ax2.legend(fontsize=8)
    ax2.tick_params(axis="x", rotation=20)

    # Panel C: Rolling 30-day Sharpe
    ax3 = fig.add_subplot(gs[1, 1])
    rm   = result["net_ret"].rolling(30, min_periods=15)
    rs   = (rm.mean() / rm.std().replace(0, np.nan)) * np.sqrt(DAYS_PER_YEAR)
    ax3.plot(rs.index, rs.values, color=blue, linewidth=1.2)
    ax3.axhline( 0, color="black",  linewidth=0.8)
    ax3.axhline( 1, color=green,    linewidth=0.8, linestyle="--",
                alpha=0.7, label="Sharpe = 1")
    ax3.axhline(-1, color=red,      linewidth=0.8, linestyle="--", alpha=0.7)
    ax3.axvspan(holdout_ts, result.index[-1], alpha=0.06, color=amber)
    ax3.set_title("Rolling 30-day Sharpe", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.tick_params(axis="x", rotation=20)

    # Panel D: Number of holdings over time
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.fill_between(result.index, result["n_holdings"].values, 0,
                     color=blue, alpha=0.4)
    ax4.axhline(max(1, int(15 * TOP_PCT)), color=red, linewidth=0.8,
                linestyle="--", label=f"Target: {int(15*TOP_PCT)} coins")
    ax4.axvspan(holdout_ts, result.index[-1], alpha=0.06, color=amber)
    ax4.set_title("Number of holdings per day",
                  fontsize=11, fontweight="bold")
    ax4.set_ylabel("# coins held")
    ax4.legend(fontsize=8)
    ax4.tick_params(axis="x", rotation=20)

    # Panel E: Monthly returns heatmap proxy (bar chart)
    ax5 = fig.add_subplot(gs[2, 1])
    monthly = result["net_ret"].resample("ME").apply(
        lambda x: (1 + x).prod() - 1
    )
    colors_m = [green if v > 0 else red for v in monthly.values]
    ax5.bar(range(len(monthly)), monthly.values * 100,
            color=colors_m, width=0.7, alpha=0.8)
    ax5.axhline(0, color="black", linewidth=0.8)
    ax5.set_xticks(range(len(monthly)))
    ax5.set_xticklabels(
        [d.strftime("%b %y") for d in monthly.index],
        rotation=45, fontsize=6
    )
    ax5.set_title("Monthly net return (%)",
                  fontsize=11, fontweight="bold")
    ax5.set_ylabel("Return (%)")

    fig.suptitle(
        f"Multi-coin Portfolio  |  Top {TOP_PCT:.0%} Long  |  "
        f"Signal-weighted  |  Rebal every {REBAL_EVERY_N_DAYS}d  |  "
        f"Regime filter: {USE_REGIME_FILTER}  |  "
        f"Cost: {COST_PER_SIDE*100:.2f}%/side",
        fontsize=12, fontweight="bold", y=1.01
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved -> {output_path}")


# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------

def write_report(result: pd.DataFrame, bh_ret: pd.Series,
                 m_full: dict, m_wf: dict,
                 m_ho: dict, m_bh: dict,
                 output_path: str) -> None:

    n_rebal    = result["is_rebal"].sum()
    total_cost = result["cost_frac"].sum()
    avg_hold   = result["n_holdings"].mean()
    bear_pct   = result["in_bear"].mean() * 100 if "in_bear" in result.columns else 0

    def _block(m):
        return [
            f"  Total return   : {m.get('total',   0)*100:>8.2f}%",
            f"  Ann return     : {m.get('ann_ret',  0)*100:>8.2f}%",
            f"  Ann vol        : {m.get('ann_vol',  0)*100:>8.2f}%",
            f"  Sharpe         : {m.get('sharpe',  'n/a'):>8}",
            f"  Sortino        : {m.get('sortino', 'n/a'):>8}",
            f"  Max drawdown   : {m.get('max_dd',   0)*100:>8.2f}%",
            f"  Calmar         : {m.get('calmar',  'n/a'):>8}",
            f"  Hit rate       : {m.get('hit_rate', 0)*100:>8.2f}%",
            f"  Profit factor  : {m.get('pf',      'n/a'):>8}",
        ]

    lines = [
        "=" * 72,
        "MULTI-COIN CROSS-SECTIONAL PORTFOLIO  BACKTEST REPORT",
        "=" * 72,
        "",
        "STRATEGY",
        "-" * 72,
        f"  Universe        : 15 coins",
        f"  Direction       : Long-only",
        f"  Selection       : Top {TOP_PCT:.0%} by pred_ret "
        f"(≈ {int(15*TOP_PCT)} coins)",
        f"  Weighting       : Signal-weighted (softmax of pred_ret)",
        f"  Rebal frequency : every {REBAL_EVERY_N_DAYS} days",
        f"  Bear cash filter: "
        f"{'ON  breadth<' + str(BEAR_BREADTH_THRESH) + ' AND avg_ma200<' + str(BEAR_MA200_THRESH) if USE_BEAR_CASH_FILTER else 'OFF'}",
        f"  Days in cash    : {bear_pct:.1f}% of trading days",
        f"  Min holdings    : {MIN_HOLDINGS} coins per rebal",
        f"  Max coin weight : {MAX_WEIGHT_PER_COIN:.0%}",
        "",
        "COST MODEL",
        "-" * 72,
        f"  Taker fee/side  : {TAKER_FEE*100:.3f}%",
        f"  Slippage/side   : {SLIPPAGE*100:.3f}%",
        f"  Cost/side       : {COST_PER_SIDE*100:.3f}%",
        f"  Rebalances      : {n_rebal:,}",
        f"  Total cost paid : {total_cost*100:.3f}%",
        f"  Avg holdings    : {avg_hold:.1f} coins",
        "",
        "=" * 72,
        "PERFORMANCE — FULL OOS",
        "-" * 72,
    ] + _block(m_full) + [
        "",
        "=" * 72,
        "PERFORMANCE — WALK-FORWARD (excl. holdout)",
        "-" * 72,
    ] + _block(m_wf) + [
        "",
        "=" * 72,
        f"PERFORMANCE — HOLDOUT ({HOLDOUT_START} ->)",
        "-" * 72,
    ] + _block(m_ho) + [
        "",
        "=" * 72,
        "BENCHMARK — EQUAL-WEIGHT BUY & HOLD (all coins)",
        "-" * 72,
    ] + _block(m_bh) + [""]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[REPORT] Written -> {output_path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Multi-coin Cross-sectional Portfolio Backtest")
    print("=" * 60)

    oos    = load_data()
    result = run_simulation(oos)

    # Save positions
    result.to_csv(OUTPUT_POS)
    print(f"[OUTPUT] Positions -> {OUTPUT_POS}")

    # Benchmark
    bh_ret = compute_bh_benchmark(oos)

    # Split
    holdout_ts = pd.Timestamp(HOLDOUT_START)
    res_wf = result[result.index <  holdout_ts]
    res_ho = result[result.index >= holdout_ts]
    bh_wf  = bh_ret[bh_ret.index <  holdout_ts]
    bh_ho  = bh_ret[bh_ret.index >= holdout_ts]

    # Metrics
    m_full = calc_metrics(result["net_ret"],    "Portfolio (full OOS)")
    m_wf   = calc_metrics(res_wf["net_ret"],    "Portfolio (walk-forward)")
    m_ho   = calc_metrics(res_ho["net_ret"],    "Portfolio (holdout)")
    m_bh   = calc_metrics(
        bh_ret.reindex(result.index).fillna(0), "EW Buy & Hold"
    )

    # Report + plots
    write_report(result, bh_ret, m_full, m_wf, m_ho, m_bh, OUTPUT_REPORT)
    make_plots(result, bh_ret, OUTPUT_PLOT)

    # Console summary
    print("\n" + "=" * 60)
    print("PORTFOLIO SUMMARY")
    print("=" * 60)
    for m in [m_full, m_wf, m_ho, m_bh]:
        print(f"\n  [{m['label']}]")
        print(f"    Total ret  : {m.get('total',  0)*100:>7.2f}%")
        print(f"    Ann ret    : {m.get('ann_ret', 0)*100:>7.2f}%")
        print(f"    Sharpe     : {m.get('sharpe', 'n/a'):>7}")
        print(f"    Max DD     : {m.get('max_dd',  0)*100:>7.2f}%")
        print(f"    Calmar     : {m.get('calmar', 'n/a'):>7}")

    print(f"\n  Final NAV   : ${result['nav'].iloc[-1]:>10,.2f}")
    print(f"  Total cost  : {result['cost_frac'].sum()*100:.3f}%")
    print(f"  Rebalances  : {result['is_rebal'].sum():,}")
    print("\nAll done.")


if __name__ == "__main__":
    main()
