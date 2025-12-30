import torch
import yaml
import argparse
import random
import numpy as np
import os
import sys
from pathlib import Path
from tqdm import trange
import mlflow
from mlflow import log_metric, log_param, log_artifact
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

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
from src.agents.replay_buffer import ReplayBuffer
from src.agents.dqn_agent import DQNAgent
from src.utils.metrics import (
    portfolio_returns_from_values,
    sharpe_ratio,
    volatility,
    max_drawdown,
)
from src.utils.cpu_settings import force_cpu
from src.utils.plotting import plot_equity


def linear_epsilon(step, start, end, decay_steps):
    if step >= decay_steps:
        return end
    frac = step / float(decay_steps)
    return start + frac * (end - start)


def main(cfg_path):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # --- FIX: Create the models directory IMMEDIATELY ---
    save_dir = Path(cfg["logging"].get("save_models_dir", "models"))
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model directory ensured at: {save_dir.resolve()}")
    # ----------------------------------------------------

    # set up CPU device
    device = force_cpu()

    # reproducibility
    seed = int(cfg["train"].get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # prepare logging dirs
    tb_root = Path(cfg["logging"].get("tensorboard_dir", "runs"))
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_dir = tb_root / run_name
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    # MLflow setup
    mlflow.set_tracking_uri(cfg["logging"].get("mlflow_tracking_uri", "file:./mlruns"))
    mlflow.set_experiment(cfg["logging"].get("mlflow_experiment", "market_rl_dqn"))

    # load data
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

    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    agent = DQNAgent(
        obs_shape,
        n_actions,
        cfg,
        device=str(device),
        dueling=cfg["agent"].get("dueling", False),
    )
    buffer = ReplayBuffer(cfg["agent"]["buffer_size"], obs_shape)

    total_steps = int(cfg["train"]["total_steps"])
    warmup = int(cfg["train"]["warmup_steps"])
    batch_size = int(cfg["agent"]["batch_size"])
    target_update = int(cfg["train"]["target_update_freq"])

    # record parameters to MLflow
    with mlflow.start_run(run_name=run_name):
        # log params
        log_param("tickers", ",".join(tickers))
        log_param("window", window)
        log_param("initial_cash", cfg["env"]["initial_cash"])
        # agent params
        for k, v in cfg["agent"].items():
            log_param(f"agent_{k}", str(v))
        for k, v in cfg["train"].items():
            log_param(f"train_{k}", str(v))

        # training loop
        obs, _ = env.reset()
        portfolio_values = []
        losses = []
        step = 0

        pbar = trange(total_steps, desc="Training")
        for step in pbar:
            eps = linear_epsilon(
                step,
                cfg["train"]["epsilon_start"],
                cfg["train"]["epsilon_end"],
                cfg["train"]["epsilon_decay_steps"],
            )
            action = agent.act(obs, epsilon=eps)
            next_obs, reward, done, _, info = env.step(action)
            buffer.add(obs, action, reward, next_obs, done)
            obs = next_obs

            # track reported portfolio value (info)
            portfolio_values.append(info.get("portfolio_value", env.initial_cash))

            if len(buffer) >= warmup:
                batch = buffer.sample(batch_size)
                loss = agent.train_step(batch)
                losses.append(loss)
                # TensorBoard log loss per training step
                writer.add_scalar("train/loss", loss, step)
                # MLflow log loss (sampled, not every step to save overhead)
                if step % 100 == 0:
                    log_metric("loss", float(loss), step)

            # update target
            if (step + 1) % target_update == 0:
                agent.update_target()

            # periodic evaluation: compute quick metrics on current portfolio_values
            if (step + 1) % cfg["train"]["eval_interval"] == 0:
                if len(portfolio_values) >= 2:
                    rets = portfolio_returns_from_values(portfolio_values)
                    sh = sharpe_ratio(rets)
                    vol = volatility(rets)
                    mdd = max_drawdown(portfolio_values)
                else:
                    sh = 0.0
                    vol = 0.0
                    mdd = 0.0
                # write to TensorBoard
                writer.add_scalar("eval/sharpe", sh, step)
                writer.add_scalar("eval/volatility", vol, step)
                writer.add_scalar("eval/max_drawdown", mdd, step)
                writer.add_scalar("train/epsilon", eps, step)
                # MLflow log metrics
                log_metric("sharpe", float(sh), step)
                log_metric("volatility", float(vol), step)
                log_metric("max_drawdown", float(mdd), step)
                log_metric("epsilon", float(eps), step)
                pbar.set_postfix(
                    {
                        "loss": f"{np.mean(losses[-100:]) if losses else 0.0:.4f}",
                        "sh": f"{sh:.3f}",
                        "mdd": f"{mdd:.3f}",
                    }
                )

            # save checkpoints and artifacts
            if (step + 1) % cfg["train"]["save_interval"] == 0:
                save_dir = Path(cfg["logging"].get("save_models_dir", "models"))
                save_dir.mkdir(parents=True, exist_ok=True)
                model_path = save_dir / f"dqn_step_{step+1}.pt"
                agent.save(str(model_path))
                # log model to MLflow
                mlflow.log_artifact(str(model_path), artifact_path="models")
                print(f"Saved model at step {step+1}")

            if done:
                obs, _ = env.reset()

        # final save and final metrics
        save_dir = Path(cfg["logging"].get("save_models_dir", "models"))
        save_dir.mkdir(parents=True, exist_ok=True)
        final_model = save_dir / "dqn_final.pt"
        agent.save(str(final_model))
        mlflow.log_artifact(str(final_model), artifact_path="models")
        print("Saved final model =>", final_model)

        # final metrics
        rv = portfolio_returns_from_values(portfolio_values)
        final_sh = sharpe_ratio(rv)
        final_vol = volatility(rv)
        final_mdd = max_drawdown(portfolio_values)
        print("Final Sharpe:", final_sh)
        print("Final Volatility:", final_vol)
        print("Final Max drawdown:", final_mdd)

        # record final metrics to MLflow & TensorBoard
        log_metric("final_sharpe", float(final_sh))
        log_metric("final_volatility", float(final_vol))
        log_metric("final_max_drawdown", float(final_mdd))
        writer.add_scalar("final/sharpe", final_sh, step)
        writer.add_scalar("final/volatility", final_vol, step)
        writer.add_scalar("final/max_drawdown", final_mdd, step)

        # Save equity plot artifact and log
        equity_plot = save_dir / "equity_final.png"
        plot_equity(portfolio_values, out_path=str(equity_plot))
        mlflow.log_artifact(str(equity_plot), artifact_path="plots")
        (
            writer.add_image(
                "equity/final", np.array(open(equity_plot, "rb").read()), step
            )
            if False
            else None
        )

    writer.close()
    print("Training run complete. MLflow run saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Note: We set the default to point to where you said the file is
    parser.add_argument(
        "--config", type=str, default="config/config.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    # Check if config exists before starting, to avoid silent path errors
    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found at: {os.path.abspath(args.config)}")
        print("Please check if your folder is named 'config' or 'configs'.")
        sys.exit(1)

    main(args.config)
