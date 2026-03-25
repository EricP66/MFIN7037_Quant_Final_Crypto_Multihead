"""
universe_builder.py
===================
Reads the merged daily_panel.csv produced by merge_daily.py and
prepares a clean panel DataFrame for factor computation.

Key responsibilities
--------------------
1. Load and validate the merged panel
2. Handle coins with different listing dates (dynamic universe)
3. Apply minimum history filter: a coin must have at least
   MIN_HISTORY_DAYS of data before it enters the tradeable universe
4. Forward-fill gaps (weekends / exchange halts) up to MAX_GAP_DAYS
5. Output a clean panel ready for feature_pipeline_multi.py

Output
------
    universe_daily.csv   - clean panel (date, symbol, ohlcv columns)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

INPUT_CSV        = "./merged_data/daily_panel.csv"
OUTPUT_CSV       = "./merged_data/universe_daily.csv"

# A coin must have this many days of history before entering universe
MIN_HISTORY_DAYS = 200       # needs 200d MA to be meaningful

# Forward-fill gaps up to this many days (e.g. exchange maintenance)
MAX_GAP_DAYS     = 3

# Minimum daily dollar volume to be included (filter illiquid coins)
MIN_DOLLAR_VOL   = 1_000_000   # $1M USDT daily volume minimum

# Required columns from merge_daily.py output
REQUIRED_COLS = ["date", "symbol", "open", "high", "low", "close", "volume"]


# ------------------------------------------------------------------
# Load panel
# ------------------------------------------------------------------

def load_panel(path: str) -> pd.DataFrame:
    print(f"[LOAD] Reading {path}...")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # Rename quote_volume / trades if present
    if "quote_volume" not in df.columns and "volume" in df.columns:
        df["quote_volume"] = df["volume"] * df["close"]
    if "quote_volume" in df.columns:
        df["quote_volume"] = pd.to_numeric(df["quote_volume"], errors="coerce")

    # Validate required columns
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in panel: {missing}")

    # Numeric conversion
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    df = df[~df.index.duplicated()]

    print(f"[LOAD] {len(df):,} rows  |  "
          f"{df['symbol'].nunique()} symbols  |  "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    return df


# ------------------------------------------------------------------
# Clean and filter
# ------------------------------------------------------------------

def clean_panel(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[CLEAN] Applying filters...")

    # 1. Remove rows with missing OHLCV
    before = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    print(f"  Dropped {before - len(df):,} rows with missing OHLCV")

    # 2. Remove rows where high < low or close <= 0
    bad = (df["high"] < df["low"]) | (df["close"] <= 0)
    df  = df[~bad]
    print(f"  Dropped {bad.sum():,} rows with invalid prices")

    # 3. Minimum dollar volume filter
    if "quote_volume" in df.columns:
        df["quote_volume"] = df["quote_volume"].fillna(
            df["close"] * df["volume"]
        )
        low_vol = df["quote_volume"] < MIN_DOLLAR_VOL
        df = df[~low_vol]
        print(f"  Dropped {low_vol.sum():,} rows below ${MIN_DOLLAR_VOL:,.0f} vol")
    else:
        df["quote_volume"] = df["close"] * df["volume"]

    # 4. Minimum history filter per symbol
    # A symbol only enters the universe after MIN_HISTORY_DAYS of data
    df = df.sort_values(["symbol", "date"])
    df["days_since_listing"] = df.groupby("symbol").cumcount()
    eligible = df["days_since_listing"] >= MIN_HISTORY_DAYS
    print(f"  Removed {(~eligible).sum():,} rows below min history "
          f"({MIN_HISTORY_DAYS}d)")
    df = df[eligible].drop(columns=["days_since_listing"])

    print(f"\n[CLEAN] After filters: {len(df):,} rows  |  "
          f"{df['symbol'].nunique()} symbols")
    return df.reset_index(drop=True)


# ------------------------------------------------------------------
# Forward-fill small gaps per symbol
# ------------------------------------------------------------------

def fill_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each symbol, reindex to the full date range of the panel
    and forward-fill gaps up to MAX_GAP_DAYS.
    This handles exchange maintenance windows and minor data gaps.
    """
    print(f"\n[GAPS] Forward-filling gaps up to {MAX_GAP_DAYS} days...")

    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    filled    = []

    for symbol, grp in df.groupby("symbol"):
        grp = grp.set_index("date").reindex(all_dates)
        grp["symbol"] = symbol
        # Forward-fill numeric columns up to MAX_GAP_DAYS
        price_cols = ["open", "high", "low", "close", "volume", "quote_volume"]
        existing   = [c for c in price_cols if c in grp.columns]
        grp[existing] = grp[existing].ffill(limit=MAX_GAP_DAYS)
        # Drop rows that are still NaN (coin not yet listed or delisted)
        grp = grp.dropna(subset=["close"])
        filled.append(grp.reset_index().rename(columns={"index": "date"}))

    result = pd.concat(filled, ignore_index=True)
    result = result.sort_values(["date", "symbol"]).reset_index(drop=True)
    print(f"[GAPS] Final panel: {len(result):,} rows")
    return result


# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 55)
    print("UNIVERSE SUMMARY")
    print("=" * 55)
    print(f"  Total rows    : {len(df):,}")
    print(f"  Date range    : {df['date'].min().date()} -> "
          f"{df['date'].max().date()}")
    print(f"  Total symbols : {df['symbol'].nunique()}")
    print(f"\n  Rows per symbol:")
    counts = df.groupby("symbol").size().sort_values(ascending=False)
    for sym, n in counts.items():
        first = df[df["symbol"] == sym]["date"].min().date()
        print(f"    {sym:<12} {n:>5} days  (from {first})")

    # Show how many coins are available per date
    daily_counts = df.groupby("date")["symbol"].count()
    print(f"\n  Coins available per day:")
    print(f"    Min : {daily_counts.min()}")
    print(f"    Mean: {daily_counts.mean():.1f}")
    print(f"    Max : {daily_counts.max()}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    print("=" * 55)
    print("Universe Builder")
    print("=" * 55)

    Path("./merged_data").mkdir(parents=True, exist_ok=True)

    df      = load_panel(INPUT_CSV)
    df      = clean_panel(df)
    df      = fill_gaps(df)

    print_summary(df)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[OUTPUT] -> {OUTPUT_CSV}  {df.shape}")
    print("All done.")


if __name__ == "__main__":
    main()
