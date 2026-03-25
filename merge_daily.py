"""
Daily Panel Merger - Time Series Only
======================================
将15个币种的1小时线CSV聚合为日线，再合并为长表
每行 = 一天 + 一个币种，保留原始 OHLCV 字段

修改说明：
    原始数据为1h频率，本脚本在读入后先 resample 到日频
    再做纵向合并，保证每个（date, symbol）只有一条记录
"""

import pandas as pd
import os
import logging
from pathlib import Path

# ─────────────────────────────────────────
#  配置区
# ─────────────────────────────────────────

DATA_DIR   = "./binance_data"    # 原始 CSV 目录
OUTPUT_DIR = "./merged_data"     # 输出目录
INTERVAL   = "1h"                # 原始数据频率（用于文件名匹配）

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "MATICUSDT",
    "LTCUSDT", "LINKUSDT", "UNIUSDT", "ATOMUSDT", "ETCUSDT",
]

# ─────────────────────────────────────────
#  日志
# ─────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
#  读取、聚合到日频、合并
# ─────────────────────────────────────────

def load_symbol(symbol: str) -> pd.DataFrame:
    folder = Path(DATA_DIR)

    # 先尝试匹配 1h 文件名格式，找不到再宽松匹配
    matches = list(folder.glob(f"{symbol}_{INTERVAL}_*.csv"))
    if not matches:
        matches = list(folder.glob(f"{symbol}*.csv"))
    if not matches:
        logger.warning(f"  [{symbol}] 未找到文件，跳过")
        return pd.DataFrame()

    # 如果匹配到多个文件（例如分段下载），全部读入后合并
    frames = []
    for path in matches:
        try:
            chunk = pd.read_csv(path)
            frames.append(chunk)
        except Exception as e:
            logger.warning(f"  [{symbol}] 读取 {path.name} 失败: {e}")
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # 解析时间戳列（兼容 open_time / Open time / date 等命名）
    time_col = None
    for candidate in ["open_time", "Open time", "timestamp", "date", "time"]:
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        logger.warning(f"  [{symbol}] 找不到时间列，跳过")
        return pd.DataFrame()

    df = df.rename(columns={time_col: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # 标准化列名（兼容大写 Binance 格式）
    col_map = {
        "Open":                         "open",
        "High":                         "high",
        "Low":                          "low",
        "Close":                        "close",
        "Volume":                       "volume",
        "Quote asset volume":           "quote_volume",
        "Quote Volume":                 "quote_volume",
        "quote_asset_volume":           "quote_volume",
        "Number of trades":             "trades",
        "Number Of Trades":             "trades",
        "Taker buy base asset volume":  "taker_buy_base",
        "Taker buy quote asset volume": "taker_buy_quote",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # 转数值类型
    numeric_cols = ["open", "high", "low", "close", "volume",
                    "quote_volume", "trades"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 去掉上市前的零成交量数据
    if "volume" in df.columns:
        df = df[df["volume"] > 0]

    # 去重（防止分段文件有重叠的小时）
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")

    # ── 聚合 1h → 1D ──────────────────────────────────────────────
    agg_dict = {}
    if "open"         in df.columns: agg_dict["open"]         = "first"
    if "high"         in df.columns: agg_dict["high"]         = "max"
    if "low"          in df.columns: agg_dict["low"]          = "min"
    if "close"        in df.columns: agg_dict["close"]        = "last"
    if "volume"       in df.columns: agg_dict["volume"]       = "sum"
    if "quote_volume" in df.columns: agg_dict["quote_volume"] = "sum"
    if "trades"       in df.columns: agg_dict["trades"]       = "sum"

    daily = df.resample("1D").agg(agg_dict)
    daily = daily.dropna(subset=["close"])   # drop days with no data
    daily = daily.reset_index()              # date back as column

    daily["symbol"] = symbol
    daily = daily.sort_values("date").reset_index(drop=True)

    logger.info(f"  [{symbol}] {len(daily):5d} 日  "
                f"[{daily['date'].min().date()} ~ {daily['date'].max().date()}]  "
                f"(from {len(df):,} hourly bars)")
    return daily


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info("  日线数据合并（1h → 1D 聚合）")
    logger.info(f"  数据目录: {DATA_DIR}")
    logger.info(f"  输出目录: {OUTPUT_DIR}")
    logger.info("=" * 55)

    frames = []
    for symbol in SYMBOLS:
        df = load_symbol(symbol)
        if not df.empty:
            frames.append(df)

    if not frames:
        logger.error("未读取到任何数据，请检查 DATA_DIR 路径和文件名格式")
        return

    # 纵向合并
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    # 调整列顺序：symbol 放前面
    cols  = ["date", "symbol"] + [
        c for c in panel.columns if c not in ("date", "symbol")
    ]
    panel = panel[cols]

    # 最终验证：不应该有重复的 (date, symbol)
    n_dup = panel.duplicated(subset=["date", "symbol"]).sum()
    if n_dup > 0:
        logger.warning(f"  发现 {n_dup} 条重复 (date, symbol)，保留最后一条")
        panel = panel.drop_duplicates(subset=["date", "symbol"], keep="last")

    out_path = os.path.join(OUTPUT_DIR, "daily_panel.csv")
    panel.to_csv(out_path, index=False)

    logger.info(f"""
{'─'*45}
 合并完成
 总行数  : {len(panel):,}
 币种数  : {panel['symbol'].nunique()}
 日期范围: {panel['date'].min().date()} ~ {panel['date'].max().date()}
 字段    : {list(panel.columns)}
 输出    : {os.path.abspath(out_path)}
{'─'*45}
    """)


if __name__ == "__main__":
    main()
