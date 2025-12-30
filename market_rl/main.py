import subprocess

# Activate virtual environment is already handled outside (or in terminal)

# Step 1: Download data
subprocess.run(
    [
        ".\\market_venv\\Scripts\\python.exe",
        "data/download_data.py",
        "--tickers",
        "SPY",
        "QQQ",
        "IWM",
        "--start",
        "2015-01-01",
        "--end",
        "2024-01-01",
    ]
)

# Step 2: Train agent
subprocess.run(
    [
        ".\\market_venv\\Scripts\\python.exe",
        "scripts/train.py",
        "--config",
        "configs/config.yaml",
    ]
)

# Step 3: Evaluate agent
subprocess.run(
    [
        ".\\market_venv\\Scripts\\python.exe",
        "scripts/evaluate.py",
        "--config",
        "configs/config.yaml",
        "--model",
        "models/dqn_final.pt",
        "--out",
        "backtest.png",
    ]
)
