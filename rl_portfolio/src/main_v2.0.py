# enhanced_portfolio_commented.py
import numpy as np
import pandas as pd
import yfinance as yf
import time
import matplotlib.pyplot as plt
from itertools import product


# -----------------------------
# Environment class simulating the market for RL agent
class PortfolioEnv:
    def __init__(self, prices, lookback=5, transaction_cost=0.001):
        """
        prices: pd.DataFrame of adjusted close prices for each asset
        lookback: number of previous days to include in the state
        transaction_cost: cost incurred when changing allocations (simulates fees/slippage)
        """
        self.prices = prices.to_numpy()
        self.lookback = lookback
        self.n_assets = prices.shape[1]
        self.n_steps = len(prices) - lookback  # total steps agent can take
        self.transaction_cost = transaction_cost
        self.reset()  # initialize environment

    def reset(self):
        """
        Reset environment to initial state
        """
        self.t = 0  # start at first step
        self.portfolio = np.array(
            [1.0 / self.n_assets] * self.n_assets
        )  # equal allocation
        self.prev_portfolio = (
            self.portfolio.copy()
        )  # track previous allocation for transaction costs
        self.done = False  # flag for episode completion
        return self._get_state()

    def _get_state(self):
        """
        Construct state for RL agent:
        - Current portfolio weights
        - Mean returns over lookback window
        - Volatility (std) over lookback window
        """
        recent_prices = self.prices[self.t : self.t + self.lookback]
        returns = recent_prices[1:] / recent_prices[:-1] - 1  # daily returns
        mean_returns = np.mean(returns, axis=0)
        vol_returns = np.std(returns, axis=0)
        # State is a tuple: portfolio weights + mean returns + volatility
        state = (
            tuple(np.round(self.portfolio, 2))
            + tuple(np.round(mean_returns, 4))
            + tuple(np.round(vol_returns, 4))
        )
        return state

    def step(self, action):
        """
        Take a step in the environment:
        - action: new portfolio allocation (array)
        - returns: next state, reward, done flag
        """
        # Calculate returns for this step
        returns = (
            self.prices[self.t + self.lookback]
            / self.prices[self.t + self.lookback - 1]
            - 1
        )
        # Compute portfolio return
        portfolio_return = np.dot(action, returns)
        # Apply transaction cost based on allocation changes
        trans_cost = self.transaction_cost * np.sum(
            np.abs(action - self.prev_portfolio)
        )
        # Reward is return minus transaction costs
        reward = portfolio_return - trans_cost
        # Update portfolio state
        self.prev_portfolio = self.portfolio.copy()
        self.portfolio = np.array(action)
        # Advance time step
        self.t += 1
        # Check if episode is done
        self.done = self.t >= self.n_steps
        return self._get_state(), reward, self.done


# -----------------------------
# SARSA Agent
class SARSAAgent:
    def __init__(
        self, n_assets, alloc_levels=[0.0, 0.5, 1.0], alpha=0.1, gamma=0.99, epsilon=0.1
    ):
        """
        n_assets: number of assets in portfolio
        alloc_levels: discrete allocation levels
        alpha: learning rate
        gamma: discount factor
        epsilon: exploration rate for epsilon-greedy
        """
        self.n_assets = n_assets
        self.alloc_levels = alloc_levels
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        # Generate all valid allocation combinations that sum to 1
        self.actions = [
            a for a in product(alloc_levels, repeat=n_assets) if np.isclose(sum(a), 1.0)
        ]
        self.q_table = {}  # Q-values table

    def choose_action(self, state):
        """
        Epsilon-greedy action selection
        """
        if np.random.rand() < self.epsilon:
            # Exploration: random action
            return self.actions[np.random.randint(len(self.actions))]
        # Exploitation: choose action with max Q-value
        q_values = [self.q_table.get((state, a), 0.0) for a in self.actions]
        return self.actions[np.argmax(q_values)]

    def update(self, state, action, reward, next_state, next_action):
        """
        Update Q-table using SARSA formula
        """
        sa = (state, action)
        q_sa = self.q_table.get(sa, 0.0)
        next_q = self.q_table.get((next_state, next_action), 0.0)
        # SARSA update
        self.q_table[sa] = q_sa + self.alpha * (reward + self.gamma * next_q - q_sa)


# -----------------------------
# Load historical price data
tickers = ["SPY", "QQQ", "IWM"]
# Robust download: retry a few times and check for None/empty result
max_attempts = 3
resp = None
for attempt in range(max_attempts):
    resp = yf.download(tickers, start="2010-01-01", auto_adjust=False)
    if resp is None or (hasattr(resp, "empty") and resp.empty):
        if attempt < max_attempts - 1:
            print(f"yf.download returned empty on attempt {attempt+1}, retrying...")
            time.sleep(2)
            continue
        else:
            raise RuntimeError("Failed to download data for tickers after retries.")
    break

# Prefer the 'Adj Close' column if present (multi-column DataFrame); otherwise use the downloaded frame directly
if resp is None:
    # Should not happen due to earlier checks, but guard for static analyzers and unexpected cases
    raise RuntimeError("No data downloaded from yfinance.")
# If response is a DataFrame, prefer the 'Adj Close' column (handles multi-column / MultiIndex)
if isinstance(resp, pd.DataFrame):
    cols = resp.columns
    # Handle yfinance MultiIndex columns like ('Adj Close', 'SPY')
    if isinstance(cols, pd.MultiIndex) and "Adj Close" in cols.get_level_values(0):
        data = resp["Adj Close"].ffill().bfill()
    # Handle flat columns (single ticker or different formatting)
    elif "Adj Close" in resp.columns:
        data = resp["Adj Close"].ffill().bfill()
    else:
        # No explicit 'Adj Close' level — forward/backfill the whole frame
        data = resp.ffill().bfill()
else:
    # Unexpected type returned; attempt to coerce to DataFrame or fail
    try:
        data = pd.DataFrame(resp).ffill().bfill()
    except Exception:
        raise RuntimeError("Downloaded data is in an unexpected format.")

# Initialize environment and agent
env = PortfolioEnv(data, lookback=5, transaction_cost=0.001)
agent = SARSAAgent(n_assets=data.shape[1])

# -----------------------------
# Training loop
n_episodes = 200
portfolio_history = []
converged_episode = None
convergence_threshold = 0.001
patience_required = (
    5  # number of consecutive small-change episodes to confirm convergence
)
patience_count = 0
min_episodes = 20  # don't stop before this many episodes (avoid premature stop)
# Optional: epsilon decay to reduce exploration over time
epsilon_decay = 0.995
min_epsilon = 0.01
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
    portfolio_history.append(total_reward)
    print(f"Episode {ep+1}: Total Reward = {total_reward:.4f}")

    # Check for convergence using patience (requires several consecutive small changes)
    if ep > 0:
        change = abs(portfolio_history[-1] - portfolio_history[-2])
        if change < convergence_threshold:
            patience_count += 1
        else:
            patience_count = 0

        if patience_count >= patience_required and (ep + 1) >= min_episodes:
            converged_episode = ep + 1
            print(
                f"Convergence confirmed at episode {converged_episode} (change={change:.6f}, patience={patience_count})"
            )
            break

    # Decay epsilon (gradually reduce exploration)
    agent.epsilon = max(min_epsilon, agent.epsilon * epsilon_decay)

# -----------------------------
# Evaluation
state = env.reset()
done = False
portfolio_values = [1.0]  # starting with $1
allocation_history = [env.portfolio.copy()]  # track allocations

while not done:
    action = agent.choose_action(state)
    state, reward, done = env.step(action)
    # Update portfolio value
    portfolio_values.append(portfolio_values[-1] * (1 + reward))
    # Track allocation history
    allocation_history.append(env.portfolio.copy())

# Print at the beginning of evaluation
print("--- Evaluation Start ---")
start_step = env.lookback - 1
start_prices = data.iloc[start_step]
start_allocation = allocation_history[0]
if start_step + 1 < len(data):
    predicted_prices_series = data.iloc[start_step + 1]
    predicted_portfolio_price = np.dot(start_allocation, predicted_prices_series)
else:
    # No next-day prices available for the start; estimate next prices using mean returns over lookback
    window = data.iloc[0 : env.lookback]
    returns = window.iloc[1:].to_numpy() / window.iloc[:-1].to_numpy() - 1
    mean_returns = np.mean(returns, axis=0)
    predicted_prices = start_prices.to_numpy() * (1 + mean_returns)
    predicted_prices_series = pd.Series(predicted_prices, index=data.columns)
    predicted_portfolio_price = np.dot(start_allocation, predicted_prices)
print("Initial portfolio value:", portfolio_values[0])
print("Initial prices:")
for ticker, price in zip(tickers, start_prices):
    print(f"  {ticker}: {price:.2f}")
print("Predicted prices for next step:")
for ticker, price in zip(tickers, predicted_prices_series):
    print(f"  {ticker}: {price:.2f}")
print("Predicted portfolio price for next step:", predicted_portfolio_price)

# Print at the end of evaluation
print("--- Evaluation End ---")
convergent_level = portfolio_values[-1]
current_step = env.t + env.lookback - 1
current_prices = data.iloc[current_step]
last_allocation = allocation_history[-1]
if current_step + 1 < len(data):
    predicted_prices_series = data.iloc[current_step + 1]
    predicted_portfolio_price = np.dot(last_allocation, predicted_prices_series)
else:
    # No next-day prices available at the end; estimate next prices using mean returns over last lookback
    window = data.iloc[-env.lookback :]
    returns = window.iloc[1:].to_numpy() / window.iloc[:-1].to_numpy() - 1
    mean_returns = np.mean(returns, axis=0)
    predicted_prices = current_prices.to_numpy() * (1 + mean_returns)
    predicted_prices_series = pd.Series(predicted_prices, index=data.columns)
    predicted_portfolio_price = np.dot(last_allocation, predicted_prices)
print("Convergent (ending) portfolio value:", convergent_level)
print("Current prices:")
for ticker, price in zip(tickers, current_prices):
    print(f"  {ticker}: {price:.2f}")
print("Predicted prices for next step:")
for ticker, price in zip(tickers, predicted_prices_series):
    print(f"  {ticker}: {price:.2f}")
print("Predicted portfolio price for next step:", predicted_portfolio_price)

# -----------------------------
# Plot 1: Portfolio Value over Time
plt.figure(figsize=(10, 5))
plt.plot(portfolio_values, color="blue")
plt.title("Portfolio Value over Time (SARSA Agent)")
plt.xlabel("Time Steps (days)")
plt.ylabel("Portfolio Value (normalized to 1)")
plt.grid(True)
plt.show()

# Explanation:
# This plot shows how the agent's portfolio grows or shrinks over time.
# Ideally, it should grow steadily if the agent learns to allocate wisely.
# Peaks and dips reflect market fluctuations and the agent's decisions.

# -----------------------------
# Plot 2: Portfolio Allocation Over Time (Stackplot)
allocation_history = np.array(allocation_history)
plt.figure(figsize=(10, 5))
plt.stackplot(range(len(allocation_history)), allocation_history.T, labels=tickers)
plt.title("Portfolio Allocation Over Time")
plt.xlabel("Time Steps (days)")
plt.ylabel("Allocation Fraction")
plt.legend(loc="upper left")
plt.show()

# Explanation:
# Stackplot shows how the agent distributes capital across different assets over time.
# Each color band represents an asset.
# Changes in widths indicate portfolio rebalancing decisions.
# You can observe trends such as the agent shifting toward better-performing assets.
