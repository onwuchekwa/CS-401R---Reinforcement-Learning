# main.py
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from itertools import product
from pathlib import Path


class PortfolioEnv:
    def __init__(self, prices, lookback=1):
        self.prices = prices.values
        self.lookback = lookback
        self.n_assets = prices.shape[1]
        self.n_steps = len(prices) - lookback
        self.reset()

    def reset(self):
        self.t = 0
        self.portfolio = np.array([1.0 / self.n_assets] * self.n_assets)
        self.done = False
        return self._get_state()

    def _get_state(self):
        returns = (
            self.prices[self.t + self.lookback - 1]
            / self.prices[self.t + self.lookback - 2]
            - 1
        )
        return tuple(np.round(self.portfolio, 2)) + tuple(np.round(returns, 4))

    def step(self, action):
        self.portfolio = action
        returns = (
            self.prices[self.t + self.lookback]
            / self.prices[self.t + self.lookback - 1]
            - 1
        )
        reward = np.dot(self.portfolio, returns)
        self.t += 1
        self.done = self.t >= self.n_steps
        return self._get_state(), reward, self.done


class SARSAAgent:
    def __init__(
        self, n_assets, alloc_levels=[0.0, 0.5, 1.0], alpha=0.1, gamma=0.99, epsilon=0.1
    ):
        self.n_assets = n_assets
        self.alloc_levels = alloc_levels
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = [
            a for a in product(alloc_levels, repeat=n_assets) if np.isclose(sum(a), 1.0)
        ]
        self.q_table = {}

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return self.actions[np.random.randint(len(self.actions))]
        q_values = [self.q_table.get((state, a), 0.0) for a in self.actions]
        return self.actions[np.argmax(q_values)]

    def update(self, state, action, reward, next_state, next_action):
        sa = (state, action)
        q_sa = self.q_table.get(sa, 0.0)
        next_q = self.q_table.get((next_state, next_action), 0.0)
        self.q_table[sa] = q_sa + self.alpha * (reward + self.gamma * next_q - q_sa)


# Load prices
tickers = ["SPY", "QQQ", "IWM"]
data = yf.download(tickers, start="2007-01-01", auto_adjust=False)

# Guard against failed download or empty DataFrame
if data is None or (hasattr(data, "empty") and data.empty):
    raise ValueError(f"Downloaded no data for tickers: {tickers}. Check network or ticker symbols.")

# Select adjusted close
adj_close = None
if isinstance(getattr(data, "columns", None), pd.MultiIndex):
    top_levels = list(data.columns.get_level_values(0))
    if "Adj Close" in top_levels:
        adj_close = data["Adj Close"]
    elif "Close" in top_levels:
        adj_close = data["Close"]
    else:
        flat = data.copy()
        flat.columns = ["_".join(map(str, c)).strip() for c in flat.columns.values]
        adj_close = flat
else:
    if "Adj Close" in data.columns:
        adj_close = data["Adj Close"]
    elif "Close" in data.columns:
        adj_close = data["Close"]
    else:
        adj_close = data

adj_close = pd.DataFrame(adj_close).ffill().bfill()

# Initialize environment and agent
env = PortfolioEnv(adj_close)
agent = SARSAAgent(n_assets=adj_close.shape[1])

# Training
n_episodes = 500
for ep in range(n_episodes):
    state = env.reset()
    action = agent.choose_action(state)
    total_reward = 0
    while True:
        next_state, reward, done = env.step(action)
        next_action = agent.choose_action(next_state)
        agent.update(state, action, reward, next_state, next_action)
        state = next_state
        action = next_action
        total_reward += reward
        if done:
            break
    print(f"Episode {ep+1}: Total Reward = {total_reward:.4f}")

# Evaluation
state = env.reset()
done = False
portfolio_values = [1.0]
while not done:
    action = agent.choose_action(state)
    state, reward, done = env.step(action)
    portfolio_values.append(portfolio_values[-1] * (1 + reward))

plt.plot(portfolio_values)
plt.title("Portfolio Value over Time (SARSA)")
plt.xlabel("Time Steps")
plt.ylabel("Portfolio Value")
plt.show()
