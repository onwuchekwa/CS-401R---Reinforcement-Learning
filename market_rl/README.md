# Market RL — Multi-Asset DQN (CPU-only)

Quick start:

1. Create & activate virtualenv (python 3.10+)
   cd .\market_rl
   python -m venv venv
   venv/Scripts/activate

2. Install dependencies:
   pip install -r requirements.txt
   # Then CPU-only torch:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

3. Download data:
   .\market_venv\Scripts\python.exe data/download_data.py --tickers SPY QQQ IWM --start 2015-01-01 --end 2024-01-01

4. Train:
   .\market_venv\Scripts\python.exe scripts/train.py --config configs/config.yaml

5. View TensorBoard (in another terminal)
   tensorboard --logdir runs
   # open http://localhost:6006

6. View MLflow UI (in another terminal)
   mlflow ui --backend-store-uri ./mlruns --port 5000
   # open http://127.0.0.1:5000

7. Evaluate:
   .\market_venv\Scripts\python.exe scripts/evaluate.py --config configs/config.yaml --model models/dqn_final.pt --out backtest.png

# To use the main.py file
8. .\market_venv\Scripts\python.exe main.py
