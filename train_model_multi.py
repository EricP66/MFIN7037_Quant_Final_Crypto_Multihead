"""
train_model_multi.py
====================
Walk-forward LightGBM training on the multi-coin daily panel.

Key differences from single-coin model
---------------------------------------
- Training data is a PANEL: (date, symbol) observations
- Features include cross-sectional rank columns (_rank suffix)
  which capture relative strength within the universe
- A SINGLE model is trained on all coins jointly —
  this gives ~15x more training data and forces the model to
  learn what makes a coin outperform its peers, not just
  predict direction in absolute terms
- TimeGroupedSplit: train/val/test splits respect time ordering
  across all coins simultaneously

Target: fwd_ret_7d (7-day forward log return)

Walk-forward split
------------------
    Train  : 2 years  (rolling)
    Gap    : 30 days
    Val    : 90 days  (early stopping)
    Gap    : 30 days
    Test   : 90 days
    Step   : 90 days

Outputs
-------
    oos_predictions_multi.csv  - OOS predictions for all folds
    training_report_multi.txt  - per-fold IC and metrics
    training_plots_multi.png   - diagnostic plots
    model_results_multi.pkl    - serialised models
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

import lightgbm as lgb
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

FEATURES_CSV  = "./merged_data/features_multi.csv"
OUTPUT_OOS    = "./merged_data/oos_predictions_multi.csv"
OUTPUT_REPORT = "./merged_data/training_report_multi.txt"
OUTPUT_PLOT   = "./merged_data/training_plots_multi.png"
OUTPUT_PKL    = "./merged_data/model_results_multi.pkl"

TARGET = "fwd_ret_7d"

# Walk-forward split (in calendar days)
TRAIN_DAYS = 1095    # 3 years rolling
GAP_DAYS   = 30
VAL_DAYS   = 90
TEST_DAYS  = 90
STEP_DAYS  = 90     # non-overlapping test windows

# Columns to exclude from features
RAW_COLS = ["open", "high", "low", "close", "volume", "quote_volume"]

DAYS_PER_YEAR = 365


# ------------------------------------------------------------------
# LightGBM hyperparameters
# ------------------------------------------------------------------

LGB_PARAMS = dict(
    n_estimators      = 2000,
    learning_rate     = 0.02,
    num_leaves        = 63,
    min_child_samples = 50,
    lambda_l2         = 0.1,
    max_depth         = 6,
    subsample         = 0.8,
    colsample_bytree  = 0.7,
    random_state      = 42,
    n_jobs            = -1,
    verbose           = -1,
)


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

def load_data() -> tuple:
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)

    target_cols = [c for c in df.columns if c.startswith("fwd_")]
    excl        = RAW_COLS + target_cols + ["date", "symbol"]
    features    = [c for c in df.columns if c not in excl]

    df = df.dropna(subset=[TARGET])

    print(f"[DATA] {len(df):,} rows  "
          f"| {df['symbol'].nunique()} coins  "
          f"| {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"[DATA] {len(features)} features  |  target: {TARGET}")
    return df, features


# ------------------------------------------------------------------
# Walk-forward split (date-based, applied to full panel)
# ------------------------------------------------------------------

def generate_date_folds(df: pd.DataFrame) -> list:
    """
    Generate walk-forward folds based on calendar dates.
    All coins in the same date window are treated together.
    """
    dates  = sorted(df["date"].unique())
    n      = len(dates)
    folds  = []
    fold_id = 0
    pos    = 0

    while True:
        train_end_idx  = pos + TRAIN_DAYS - 1
        val_start_idx  = train_end_idx + GAP_DAYS + 1
        val_end_idx    = val_start_idx + VAL_DAYS - 1
        test_start_idx = val_end_idx + GAP_DAYS + 1
        test_end_idx   = test_start_idx + TEST_DAYS - 1

        if test_end_idx >= n:
            break

        folds.append({
            "fold_id":    fold_id,
            "train_start": dates[pos],
            "train_end":   dates[train_end_idx],
            "val_start":   dates[val_start_idx],
            "val_end":     dates[val_end_idx],
            "test_start":  dates[test_start_idx],
            "test_end":    dates[test_end_idx],
        })
        fold_id += 1
        pos += STEP_DAYS

    return folds


# ------------------------------------------------------------------
# Single fold training
# ------------------------------------------------------------------

def train_fold(df: pd.DataFrame, features: list, fold: dict) -> dict:
    def _mask(start, end):
        return (df["date"] >= start) & (df["date"] <= end)

    train_df = df[_mask(fold["train_start"], fold["train_end"])]
    val_df   = df[_mask(fold["val_start"],   fold["val_end"])]
    test_df  = df[_mask(fold["test_start"],  fold["test_end"])]

    X_train = train_df[features].values
    y_train = train_df[TARGET].values
    X_val   = val_df[features].values
    y_val   = val_df[TARGET].values
    X_test  = test_df[features].values
    y_test  = test_df[TARGET].values

    # Scale (fit on train only)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    model = LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )

    pred_test = model.predict(X_test)
    pred_val  = model.predict(X_val)

    # Spearman IC computed within each date's cross-section, then averaged
    # This is the standard "mean IC" metric used in factor research
    test_df  = test_df.copy()
    test_df["pred_ret"] = pred_test

    daily_ic = (test_df
                .groupby("date")
                .apply(lambda g: g["pred_ret"].corr(g[TARGET],
                                                     method="spearman"))
                .dropna())

    mean_ic  = daily_ic.mean()
    ic_ir    = mean_ic / daily_ic.std() if daily_ic.std() > 0 else np.nan

    # Hit rate: within each day, does top half outperform bottom half?
    def _hit(g):
        if len(g) < 4:
            return np.nan
        med   = g["pred_ret"].median()
        top   = g[g["pred_ret"] >= med][TARGET].mean()
        bot   = g[g["pred_ret"] <  med][TARGET].mean()
        return float(top > bot)

    hit_rate = test_df.groupby("date").apply(_hit).mean()

    metrics = {
        "mean_ic":   round(mean_ic,  4),
        "ic_ir":     round(ic_ir,    4),
        "hit_rate":  round(hit_rate, 4),
        "val_mse":   round(mean_squared_error(y_val,  pred_val),  8),
        "test_mse":  round(mean_squared_error(y_test, pred_test), 8),
        "n_trees":   model.best_iteration_,
    }

    oos = test_df[["date", "symbol", TARGET, "pred_ret"]].copy()
    oos["actual_ret_1d"] = np.nan   # filled after merging with universe
    oos = oos.rename(columns={TARGET: "actual_ret_7d"})

    return {
        "fold_id":    fold["fold_id"],
        "model":      model,
        "scaler":     scaler,
        "metrics":    metrics,
        "oos":        oos,
        "n_train":    len(train_df),
        "n_test":     len(test_df),
        "test_start": fold["test_start"],
        "test_end":   fold["test_end"],
    }


# ------------------------------------------------------------------
# Walk-forward loop
# ------------------------------------------------------------------

def run_walk_forward(df: pd.DataFrame, features: list) -> list:
    folds = generate_date_folds(df)
    print(f"\n[WF] {len(folds)} folds  |  "
          f"train={TRAIN_DAYS}d  val={VAL_DAYS}d  "
          f"test={TEST_DAYS}d  step={STEP_DAYS}d")
    print("-" * 75)

    results = []
    for fold in folds:
        tag = "  [HOLDOUT]" if fold["fold_id"] == len(folds) - 1 else ""
        res = train_fold(df, features, fold)
        results.append(res)
        m = res["metrics"]
        print(
            f"  Fold {fold['fold_id']:>2}{tag:<11} | "
            f"test {fold['test_start'].date()} -> {fold['test_end'].date()} | "
            f"mean_IC={m['mean_ic']:>7.4f}  "
            f"ICIR={m['ic_ir']:>6.3f}  "
            f"hit={m['hit_rate']:.3f}  "
            f"trees={m['n_trees']}"
        )
    return results


# ------------------------------------------------------------------
# Feature importance
# ------------------------------------------------------------------

def avg_feature_importance(results: list, features: list) -> pd.Series:
    non_ho = results[:-1]
    imp    = np.array([r["model"].feature_importances_ for r in non_ho])
    return pd.Series(imp.mean(axis=0), index=features).sort_values(ascending=False)


# ------------------------------------------------------------------
# Aggregate metrics
# ------------------------------------------------------------------

def aggregate_metrics(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {"fold_id":    r["fold_id"],
               "test_start": r["test_start"],
               "test_end":   r["test_end"],
               "n_train":    r["n_train"],
               "n_test":     r["n_test"]}
        row.update(r["metrics"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold_id")


# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------

def make_plots(results: list, features: list, output_path: str) -> None:
    metrics_df = aggregate_metrics(results)
    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    blue  = "#2563eb"
    gray  = "#9ca3af"
    red   = "#ef4444"
    amber = "#f59e0b"
    green = "#16a34a"

    # Panel A: Mean IC per fold
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [blue if v >= 0 else red for v in metrics_df["mean_ic"]]
    ax1.bar(metrics_df.index, metrics_df["mean_ic"],
            color=colors, width=0.7, alpha=0.85)
    holdout_id = metrics_df.index[-1]
    ax1.bar(holdout_id, metrics_df.loc[holdout_id, "mean_ic"],
            color=amber, width=0.7, alpha=0.9, label="Holdout")
    mean_ic = metrics_df["mean_ic"].iloc[:-1].mean()
    ax1.axhline(mean_ic, color=blue, linewidth=1.0, linestyle="--",
                label=f"Mean = {mean_ic:.4f}")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_title("Mean daily cross-sectional IC per fold",
                  fontsize=11, fontweight="bold")
    ax1.set_xlabel("Fold")
    ax1.legend(fontsize=8)

    # Panel B: IC IR per fold
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(metrics_df.index[:-1], metrics_df["ic_ir"].iloc[:-1],
             "o-", color=blue, linewidth=1.4, markersize=4)
    ax2.plot(holdout_id, metrics_df.loc[holdout_id, "ic_ir"],
             "D", color=amber, markersize=8, zorder=5, label="Holdout")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.axhline(0.5, color=green, linewidth=0.8, linestyle="--",
                alpha=0.7, label="ICIR = 0.5")
    mean_icir = metrics_df["ic_ir"].iloc[:-1].mean()
    ax2.axhline(mean_icir, color=blue, linewidth=0.9, linestyle=":",
                label=f"Mean = {mean_icir:.3f}")
    ax2.set_title("IC Information Ratio per fold",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)

    # Panel C: Hit rate per fold
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(metrics_df.index[:-1], metrics_df["hit_rate"].iloc[:-1],
             "o-", color=blue, linewidth=1.4, markersize=4)
    ax3.plot(holdout_id, metrics_df.loc[holdout_id, "hit_rate"],
             "D", color=amber, markersize=8, zorder=5, label="Holdout")
    ax3.axhline(0.5, color=red, linewidth=0.8, linestyle="--",
                label="Random = 0.50")
    mean_hr = metrics_df["hit_rate"].iloc[:-1].mean()
    ax3.axhline(mean_hr, color=blue, linewidth=0.9, linestyle=":",
                label=f"Mean = {mean_hr:.3f}")
    ax3.set_ylim(0.3, 0.8)
    ax3.set_title("Daily top-half vs bottom-half hit rate",
                  fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8)

    # Panel D: Feature importance (top 20)
    ax4 = fig.add_subplot(gs[1, 1])
    imp   = avg_feature_importance(results, features)
    top20 = imp.head(20)
    colors4 = [blue if i < 5 else gray for i in range(len(top20))]
    ax4.barh(top20.index[::-1], top20.values[::-1],
             color=colors4[::-1], height=0.65)
    ax4.set_title("Top 20 feature importance (avg gain)",
                  fontsize=11, fontweight="bold")
    ax4.set_xlabel("Importance (gain)")
    ax4.tick_params(axis="y", labelsize=8)

    fig.suptitle(
        f"Multi-coin LightGBM  |  target={TARGET}  |  "
        f"{df['symbol'].nunique() if 'df' in dir() else '?'} coins  |  "
        f"train={TRAIN_DAYS}d  step={STEP_DAYS}d",
        fontsize=12, fontweight="bold", y=1.01
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved -> {output_path}")


# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------

def write_report(results: list, features: list,
                 df: pd.DataFrame, output_path: str) -> None:
    metrics_df = aggregate_metrics(results)
    non_ho     = metrics_df.iloc[:-1]
    holdout    = metrics_df.iloc[-1]
    imp        = avg_feature_importance(results, features)

    lines = [
        "=" * 72,
        "MULTI-COIN LIGHTGBM  WALK-FORWARD REPORT",
        "=" * 72,
        "",
        "UNIVERSE",
        "-" * 72,
        f"  Coins    : {df['symbol'].nunique()}  "
        f"({', '.join(sorted(df['symbol'].unique()))})",
        f"  Rows     : {len(df):,}",
        f"  Dates    : {df['date'].min().date()} -> {df['date'].max().date()}",
        f"  Features : {len(features)}  (incl. cross-sectional ranks)",
        "",
        "SPLIT DESIGN",
        "-" * 72,
        f"  Train    : {TRAIN_DAYS} days  (rolling)",
        f"  Gap      : {GAP_DAYS} days",
        f"  Val      : {VAL_DAYS} days  (early stopping)",
        f"  Test     : {TEST_DAYS} days",
        f"  Step     : {STEP_DAYS} days  (non-overlapping)",
        f"  Folds    : {len(results)}",
        "",
        "=" * 72,
        "PER-FOLD RESULTS",
        "-" * 72,
        metrics_df[["test_start","test_end","n_train","n_test",
                    "mean_ic","ic_ir","hit_rate","n_trees"]].to_string(),
        "",
        "=" * 72,
        "AGGREGATE  (excl. holdout)",
        "-" * 72,
        f"  Mean daily IC  : {non_ho['mean_ic'].mean():.4f}",
        f"  Std  daily IC  : {non_ho['mean_ic'].std():.4f}",
        f"  Mean ICIR      : {non_ho['ic_ir'].mean():.4f}",
        f"  Mean hit rate  : {non_ho['hit_rate'].mean():.4f}",
        f"  Folds IC > 0   : "
        f"{(non_ho['mean_ic'] > 0).sum()} / {len(non_ho)}",
        "",
        "HOLDOUT",
        "-" * 72,
        f"  Period   : {holdout['test_start'].date()} -> "
        f"{holdout['test_end'].date()}",
        f"  Mean IC  : {holdout['mean_ic']:.4f}",
        f"  ICIR     : {holdout['ic_ir']:.4f}",
        f"  Hit rate : {holdout['hit_rate']:.4f}",
        "",
        "=" * 72,
        "TOP 20 FEATURE IMPORTANCE",
        "-" * 72,
        imp.head(20).round(2).to_string(),
        "",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[REPORT] Written -> {output_path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Multi-coin LightGBM Walk-forward Training")
    print("=" * 60)

    global df
    df, features = load_data()
    results      = run_walk_forward(df, features)

    # Concatenate OOS predictions (non-overlapping, no duplicates)
    oos_all = pd.concat([r["oos"] for r in results]).sort_values(
        ["date", "symbol"]
    ).reset_index(drop=True)

    # Merge actual_ret_1d from features panel
    daily_ret = df[["date","symbol","close"]].copy()
    daily_ret["actual_ret_1d"] = (
        daily_ret.groupby("symbol")["close"]
        .transform(lambda x: np.log(x / x.shift(1)))
    )
    oos_all = oos_all.drop(columns=["actual_ret_1d"], errors="ignore")
    oos_all = oos_all.merge(
        daily_ret[["date","symbol","actual_ret_1d"]],
        on=["date","symbol"], how="left"
    )

    oos_all.to_csv(OUTPUT_OOS, index=False)
    print(f"\n[OUTPUT] OOS -> {OUTPUT_OOS}  {oos_all.shape}")

    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump({"results": results, "features": features}, f)
    print(f"[OUTPUT] Models -> {OUTPUT_PKL}")

    write_report(results, features, df, OUTPUT_REPORT)
    make_plots(results, features, OUTPUT_PLOT)

    metrics_df = aggregate_metrics(results)
    non_ho     = metrics_df.iloc[:-1]
    holdout    = metrics_df.iloc[-1]

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Mean daily IC  : {non_ho['mean_ic'].mean():.4f}  "
          f"(std {non_ho['mean_ic'].std():.4f})")
    print(f"  Folds IC > 0   : "
          f"{(non_ho['mean_ic'] > 0).sum()} / {len(non_ho)}")
    print(f"  Mean hit rate  : {non_ho['hit_rate'].mean():.4f}")
    print(f"\n  HOLDOUT  {holdout['test_start'].date()} -> "
          f"{holdout['test_end'].date()}")
    print(f"    IC={holdout['mean_ic']:.4f}   "
          f"ICIR={holdout['ic_ir']:.4f}   "
          f"hit={holdout['hit_rate']:.4f}")
    print("\nAll done.")


if __name__ == "__main__":
    main()
