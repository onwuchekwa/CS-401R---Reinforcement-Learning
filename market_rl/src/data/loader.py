from pathlib import Path
import pandas as pd


def load_price_matrix(parquet_path="data/raw/adj_close.parquet"):
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"{parquet_path} not found. Run data/download_data.py")
    df = pd.read_parquet(path)
    df = df.sort_index().dropna(how="any")
    return df


def build_env_dataframe(price_df):
    return price_df.copy()
