import torch
import yaml
import argparse
from pathlib import Path
import mlflow
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# --- PATH FIX START ---
# Get the absolute path of the current script (train.py)
current_script = os.path.abspath(__file__)
# Get the 'scripts' folder
script_dir = os.path.dirname(current_script)
# Get the 'market_rl' folder (one level up)
project_root = os.path.dirname(script_dir)
# Add market_rl to the search path
sys.path.append(project_root)
# --- PATH FIX END ---

from src.data.loader import load_price_matrix, build_env_dataframe
from src.envs.trading_env_multi import MultiAssetTradingEnv
from src.agents.dqn_agent import DQNAgent
from src.utils.metrics import (
    portfolio_returns_from_values,
    sharpe_ratio,
    volatility,
    max_drawdown,
)
from src.utils.cpu_settings import force_cpu
from src.utils.plotting import plot_equity


def evaluate(cfg_path, model_path, out_plot="backtest.png"):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = force_cpu()
    mlflow.set_tracking_uri(cfg["logging"].get("mlflow_tracking_uri", "file:./mlruns"))
    mlflow.set_experiment(cfg["logging"].get("mlflow_experiment", "market_rl_dqn"))

    price_df = load_price_matrix("data/raw/adj_close.parquet")
    price_df = build_env_dataframe(price_df)
    tickers = list(price_df.columns)
    window = int(cfg["env"]["window"])

    env = MultiAssetTradingEnv(
        price_df,
        tickers=tickers,
        window=window,
        initial_cash=cfg["env"]["initial_cash"],
        tx_cost_pct=cfg["env"]["tx_cost_pct"],
    )
    obs, _ = env.reset()

    agent = DQNAgent(
        env.observation_space.shape, env.action_space.n, cfg, device=device
    )
    agent.load(model_path)

    done = False
    equity = [env.initial_cash]
    while not done:
        a = agent.act(obs, epsilon=0.0)
        obs, r, done, _, info = env.step(a)
        equity.append(info.get("portfolio_value", equity[-1]))

    rets = portfolio_returns_from_values(equity)
    sh = sharpe_ratio(rets)
    vol = volatility(rets)
    mdd = max_drawdown(equity)

    # Save plot
    out_plot = Path(out_plot)
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    plot_equity(equity, out_path=str(out_plot))

    # Log to MLflow
    with mlflow.start_run(run_name=f"eval_{Path(model_path).stem}"):
        mlflow.log_param("model", model_path)
        mlflow.log_metric("sharpe", float(sh))
        mlflow.log_metric("volatility", float(vol))
        mlflow.log_metric("max_drawdown", float(mdd))
        mlflow.log_artifact(str(out_plot), artifact_path="plots")

    print(
        f"Evaluation complete. Sharpe: {sh:.4f}, Volatility: {vol:.4f}, MaxDrawdown: {mdd:.4f}"
    )
    print(f"Saved plot to {out_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="models/dqn_final.pt")
    parser.add_argument("--out", default="backtest.png")
    args = parser.parse_args()
    evaluate(args.config, args.model, args.out)
