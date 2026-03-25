"""
Binance Historical Data Collector
==================================
收集主流币种历史K线数据，用于多因子策略回测
支持从2017年至今的数据下载
"""

import requests
import pandas as pd
import time
import os
import logging
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────
#  配置区（根据需要修改）
# ─────────────────────────────────────────

SYMBOLS = [
    "BTCUSDT",   # 比特币
    "ETHUSDT",   # 以太坊
    "BNBUSDT",   # 币安币
    "SOLUSDT",   # Solana
    "XRPUSDT",   # 瑞波币
    "ADAUSDT",   # 卡尔达诺
    "DOGEUSDT",  # 狗狗币
    "AVAXUSDT",  # Avalanche
    "DOTUSDT",   # Polkadot
    "MATICUSDT", # Polygon
    "LTCUSDT",   # 莱特币
    "LINKUSDT",  # Chainlink
    "UNIUSDT",   # Uniswap
    "ATOMUSDT",  # Cosmos
    "ETCUSDT",   # 以太坊经典
]

INTERVAL   = "1h"            # K线周期: 1m 5m 15m 1h 4h 1d 1w
START_DATE = "2017-01-01"    # 开始日期
END_DATE   = None            # 结束日期，None 表示到今天
OUTPUT_DIR = "./binance_data" # 数据保存目录
REQUEST_DELAY = 0.2          # 每次请求间隔（秒），避免触发频率限制

# ─────────────────────────────────────────
#  日志配置
# ─────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
#  Binance API 核心函数
# ─────────────────────────────────────────

BASE_URL = "https://api.binance.com"

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
]


def fetch_klines(symbol: str, interval: str, start_ts: int, end_ts=None) -> list:
    """
    从 Binance API 拉取单批 K 线（最多1000条）
    """
    url = f"{BASE_URL}/api/v3/klines"
    params = {
        "symbol":    symbol,
        "interval":  interval,
        "startTime": start_ts,
        "limit":     1000,
    }
    if end_ts:
        params["endTime"] = end_ts

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def get_all_klines(symbol: str, interval: str, start_date: str, end_date=None) -> pd.DataFrame:
    """
    循环分批拉取，返回完整历史 DataFrame
    """
    start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
    end_ts   = int(pd.Timestamp(end_date).timestamp() * 1000) if end_date else None

    all_rows = []
    batch    = 0

    while True:
        batch += 1
        try:
            rows = fetch_klines(symbol, interval, start_ts, end_ts)
        except requests.RequestException as e:
            logger.error(f"  请求失败 (batch {batch}): {e}，等待5秒后重试...")
            time.sleep(5)
            continue

        if not rows:
            break

        all_rows.extend(rows)
        last_open_ts = rows[-1][0]

        logger.debug(f"  [{symbol}] batch {batch}: 获取 {len(rows)} 条，"
                     f"最新时间 {pd.to_datetime(last_open_ts, unit='ms').date()}")

        # 不足1000条说明已经到末尾
        if len(rows) < 1000:
            break

        # 下一批从最后一条的下一毫秒开始
        start_ts = last_open_ts + 1

        # 如果已超过 end_ts，停止
        if end_ts and start_ts >= end_ts:
            break

        time.sleep(REQUEST_DELAY)

    if not all_rows:
        logger.warning(f"  [{symbol}] 未获取到任何数据")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=KLINE_COLUMNS)

    # 类型转换
    df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

    numeric_cols = ["open", "high", "low", "close", "volume",
                    "quote_volume", "trades",
                    "taker_buy_base_volume", "taker_buy_quote_volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric)

    df = df.drop(columns=["ignore"])
    df = df.sort_values("open_time").reset_index(drop=True)

    # 去重（防止边界重叠）
    df = df.drop_duplicates(subset="open_time").reset_index(drop=True)

    return df


# ─────────────────────────────────────────
#  批量下载 & 保存
# ─────────────────────────────────────────

def download_all(symbols: list, interval: str, start_date: str,
                 end_date, output_dir: str) -> dict:
    """
    批量下载所有币种数据，保存为 CSV，并返回合并字典
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = {}
    total   = len(symbols)

    for idx, symbol in enumerate(symbols, 1):
        logger.info(f"[{idx}/{total}] 开始下载 {symbol} ({interval}) ...")

        df = get_all_klines(symbol, interval, start_date, end_date)

        if df.empty:
            logger.warning(f"  [{symbol}] 跳过，数据为空")
            continue

        # 保存单个文件
        filename = f"{symbol}_{interval}_{start_date[:4]}_to_{end_date or 'now'}.csv"
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)

        results[symbol] = df
        logger.info(f"  [{symbol}] ✓ {len(df)} 条记录  →  {filepath}")

    return results


# ─────────────────────────────────────────
#  合并为宽表（可选，方便多因子计算）
# ─────────────────────────────────────────

def merge_close_prices(data: dict) -> pd.DataFrame:
    """
    将所有币种的收盘价合并为一张宽表，索引为日期
    """
    frames = {}
    for symbol, df in data.items():
        frames[symbol] = df.set_index("open_time")["close"]

    merged = pd.DataFrame(frames)
    merged.index.name = "date"
    return merged


def merge_full_ohlcv(data: dict) -> pd.DataFrame:
    """
    将所有币种的完整 OHLCV 合并，使用 MultiIndex 列
    """
    frames = []
    for symbol, df in data.items():
        sub = df.set_index("open_time")[
            ["open", "high", "low", "close", "volume", "quote_volume", "trades"]
        ].copy()
        sub.columns = pd.MultiIndex.from_tuples(
            [(symbol, col) for col in sub.columns]
        )
        frames.append(sub)

    merged = pd.concat(frames, axis=1).sort_index()
    merged.index.name = "date"
    return merged


# ─────────────────────────────────────────
#  主程序入口
# ─────────────────────────────────────────

def main():
    logger.info("=" * 55)
    logger.info("  Binance 历史数据下载器")
    logger.info(f"  币种数量 : {len(SYMBOLS)}")
    logger.info(f"  K线周期  : {INTERVAL}")
    logger.info(f"  时间范围 : {START_DATE} → {END_DATE or '今天'}")
    logger.info(f"  保存目录 : {OUTPUT_DIR}")
    logger.info("=" * 55)

    start_time = time.time()

    # 1. 批量下载
    data = download_all(
        symbols    = SYMBOLS,
        interval   = INTERVAL,
        start_date = START_DATE,
        end_date   = END_DATE,
        output_dir = OUTPUT_DIR,
    )

    if not data:
        logger.error("未下载到任何数据，请检查网络连接或 API 限制。")
        return

    # 2. 保存收盘价宽表
    close_df = merge_close_prices(data)
    close_path = os.path.join(OUTPUT_DIR, f"all_close_{INTERVAL}.csv")
    close_df.to_csv(close_path)
    logger.info(f"\n✓ 收盘价宽表已保存 → {close_path}")
    logger.info(f"  形状: {close_df.shape}  (行=日期, 列=币种)")

    # 3. 保存完整 OHLCV 宽表
    ohlcv_df = merge_full_ohlcv(data)
    ohlcv_path = os.path.join(OUTPUT_DIR, f"all_ohlcv_{INTERVAL}.csv")
    ohlcv_df.to_csv(ohlcv_path)
    logger.info(f"✓ OHLCV 宽表已保存  → {ohlcv_path}")

    elapsed = time.time() - start_time
    logger.info(f"\n全部完成！耗时 {elapsed:.1f} 秒")
    logger.info(f"文件保存在: {os.path.abspath(OUTPUT_DIR)}/")

    # 4. 简单统计
    logger.info("\n─── 数据概览 ───")
    for symbol, df in data.items():
        start = df["open_time"].min().date()
        end   = df["open_time"].max().date()
        logger.info(f"  {symbol:12s}: {len(df):5d} 条  [{start} ~ {end}]")


if __name__ == "__main__":
    main()
