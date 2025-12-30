#!/usr/bin/env python3
from pathlib import Path
import yfinance as yf
import argparse
import pandas as pd


def download_and_save(tickers, start, end, out_dir="data/raw"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # df = yf.download(tickers, start=start, end=end, progress=True)["Adj Close"]
    df = yf.download(tickers, start=start, end=end, progress=True, auto_adjust=False)["Adj Close"]
    if df.empty:
        raise RuntimeError("No data downloaded. Check tickers/date range.")
    if isinstance(df, pd.Series):
        df = df.to_frame()
    # save parquet for loader
    df.to_parquet(out / "adj_close.parquet")
    print(f"Saved adjusted close to {out / 'adj_close.parquet'}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=["SPY"])
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--out", default="data/raw")
    args = p.parse_args()
    download_and_save(args.tickers, args.start, args.end, args.out)
