import numpy as np
import pandas as pd
import yfinance as yf
import time
import matplotlib.pyplot as plt
from itertools import product


# -----------------------------
# 1. Environment Class
# -----------------------------
class PortfolioEnv:
    def __init__(self, prices, lookback=5, transaction_cost=0.001):
        self.prices = prices.to_numpy()
        self.lookback = lookback
        self.n_assets = prices.shape[1]
        self.n_steps = len(prices) - lookback
        self.transaction_cost = transaction_cost
        self.reset()

    def reset(self):
        self.t = 0
        self.portfolio = np.array([1.0 / self.n_assets] * self.n_assets)
        self.prev_portfolio = self.portfolio.copy()
        self.done = False
        return self._get_state()

    def _get_state(self):
        recent_prices = self.prices[self.t : self.t + self.lookback]
        returns = recent_prices[1:] / recent_prices[:-1] - 1
        mean_returns = np.mean(returns, axis=0)
        vol_returns = np.std(returns, axis=0)

        # Rounding to discretize the continuous state space for tabular RL
        state = (
            tuple(np.round(self.portfolio, 2))  # w_t
            + tuple(np.round(mean_returns, 4))  # mu_t
            + tuple(np.round(vol_returns, 4))  # sigma_t
        )
        return state

    def step(self, action):
        current_prices = self.prices[self.t + self.lookback - 1]
        next_prices = self.prices[self.t + self.lookback]

        # Calculate individual asset returns
        asset_returns = next_prices / current_prices - 1

        # Portfolio return
        portfolio_return = np.dot(action, asset_returns)  # r_t

        # Transaction costs
        trans_cost = self.transaction_cost * np.sum(
            np.abs(action - self.prev_portfolio)
        )  # where self.transaction_cost is initialized to 0.001

        reward = portfolio_return - trans_cost

        self.prev_portfolio = self.portfolio.copy()
        self.portfolio = np.array(action)
        self.t += 1
        self.done = self.t >= self.n_steps
        return self._get_state(), reward, self.done


# -----------------------------
# 2. Base Agent & SARSA Agent
# -----------------------------
class BaseAgent:
    def __init__(
        self, n_assets, alloc_levels=[0.0, 0.5, 1.0], alpha=0.1, gamma=0.99, epsilon=0.1
    ):
        self.n_assets = n_assets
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

        # Get Q-values for all actions in this state
        q_values = [self.q_table.get((state, a), 0.0) for a in self.actions]

        # If all Q-values are 0 (unvisited state), pick random to break ties, otherwise argmax
        if all(q == 0 for q in q_values):
            return self.actions[np.random.randint(len(self.actions))]

        return self.actions[np.argmax(q_values)]


class SARSAAgent(BaseAgent):
    def update(self, state, action, reward, next_state, next_action):
        sa = (state, action)
        q_sa = self.q_table.get(sa, 0.0)
        next_q = self.q_table.get((next_state, next_action), 0.0)
        # SARSA Update: Uses actual next action
        self.q_table[sa] = q_sa + self.alpha * (reward + self.gamma * next_q - q_sa)


# -----------------------------
# 3. Q-Learning Agent
# -----------------------------
class QLearningAgent(BaseAgent):
    def update(self, state, action, reward, next_state, next_action=None):
        # Note: next_action is ignored in Q-Learning update rule
        sa = (state, action)
        q_sa = self.q_table.get(sa, 0.0)

        # Find max Q-value for next state over ALL possible actions
        all_next_q_values = [
            self.q_table.get((next_state, a), 0.0) for a in self.actions
        ]
        max_next_q = max(all_next_q_values) if all_next_q_values else 0.0

        # Q-Learning Update: Uses max next Q
        self.q_table[sa] = q_sa + self.alpha * (reward + self.gamma * max_next_q - q_sa)


# -----------------------------
# 4. Data Loading
# -----------------------------
tickers = ["SPY", "QQQ", "IWM"]
print("Downloading data...")
# Simplified robust download with error handling
try:
    resp = yf.download(tickers, start="2015-01-01", end="2023-01-01", progress=False)
    # Handle yfinance structure changes
    if (
        isinstance(resp.columns, pd.MultiIndex)
        and "Adj Close" in resp.columns.levels[0]
    ):
        data = resp["Adj Close"]
    elif "Adj Close" in resp.columns:
        data = resp[["Adj Close"]]
    else:
        data = resp  # Fallback
    data = data.ffill().bfill()
except Exception as e:
    print(f"Error downloading data: {e}")
    # Create dummy data if download fails so code still runs
    dates = pd.date_range(start="2020-01-01", periods=500)
    data = pd.DataFrame(
        np.random.randn(500, 3) / 100 + 1.0002, index=dates, columns=tickers
    ).cumprod()

print(f"Data loaded. Shape: {data.shape}")


# -----------------------------
# 5. Training Function
# -----------------------------
def train_agent(agent_type, env_data, episodes=100):
    env = PortfolioEnv(env_data, lookback=5, transaction_cost=0.001)

    if agent_type == "SARSA":
        agent = SARSAAgent(n_assets=env_data.shape[1])
    else:
        agent = QLearningAgent(n_assets=env_data.shape[1])

    history = []

    print(f"\n--- Training {agent_type} ---")
    for ep in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0

        while True:
            next_state, reward, done = env.step(action)

            if agent_type == "SARSA":
                next_action = agent.choose_action(next_state)
                agent.update(state, action, reward, next_state, next_action)
                action = (
                    next_action  # For SARSA, we must take the action we used to update
                )
            else:
                # Q-Learning: Update uses max, then we choose new action based on policy
                agent.update(state, action, reward, next_state)
                next_action = agent.choose_action(next_state)
                action = next_action

            state = next_state
            total_reward += reward
            if done:
                break

        history.append(total_reward)
        agent.epsilon = max(0.01, agent.epsilon * 0.995)  # Decay epsilon

        if (ep + 1) % 20 == 0:
            print(f"Episode {ep+1}: Reward = {total_reward:.4f}")

    return agent, history


# -----------------------------
# 6. Main Execution & Comparison
# -----------------------------

# Train SARSA
sarsa_agent, sarsa_hist = train_agent("SARSA", data, episodes=200)

# Train Q-Learning
q_agent, q_hist = train_agent("Q-Learning", data, episodes=200)

# Visualization
plt.figure(figsize=(12, 6))
plt.plot(pd.Series(sarsa_hist).rolling(10).mean(), label="SARSA (Moving Avg)")
plt.plot(pd.Series(q_hist).rolling(10).mean(), label="Q-Learning (Moving Avg)")
plt.title("Training Convergence: SARSA vs Q-Learning")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.show()


# -----------------------------
# 7. Evaluation Runs & Comparison
# -----------------------------
# --- Run 1: Q-Learning ---
print("\n--- Evaluation Run (Q-Learning) ---")
env = PortfolioEnv(data, lookback=5)
state = env.reset()
done = False
q_portfolio_values = [1.0]

while not done:
    # Strictly exploit (epsilon=0) for evaluation
    q_agent.epsilon = 0
    action = q_agent.choose_action(state)
    state, reward, done = env.step(action)
    q_portfolio_values.append(q_portfolio_values[-1] * (1 + reward))

print(f"Final Q-Learning Portfolio Value: {q_portfolio_values[-1]:.4f}")

# --- Run 2: SARSA ---
print("\n--- Evaluation Run (SARSA) ---")

eval_env = PortfolioEnv(data, lookback=5)
state = eval_env.reset()  # Reset the environment for a clean run
done = False
sarsa_portfolio_values = [1.0]  # Track value starting at $1.0

sarsa_agent.epsilon = 0  # Turn off exploration

while not done:
    action = sarsa_agent.choose_action(
        state
    )  # Choose action based ONLY on Q-table (Greedy)
    state, reward, done = eval_env.step(action)
    current_value = sarsa_portfolio_values[-1] * (1 + reward)
    sarsa_portfolio_values.append(current_value)

print(f"Final SARSA Portfolio Value: {sarsa_portfolio_values[-1]:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(q_portfolio_values, color="green", label="Q-Learning", alpha=0.8)
plt.plot(sarsa_portfolio_values, color="blue", label="SARSA", alpha=0.8)
plt.title("Performance Comparison: SARSA vs Q-Learning (Greedy Policy)")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value ($)")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
