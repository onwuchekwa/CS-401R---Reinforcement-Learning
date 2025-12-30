import gymnasium as gym
from gymnasium import spaces
import numpy as np


class MultiAssetTradingEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(
        self, price_df, tickers=None, window=30, initial_cash=100000, tx_cost_pct=0.001
    ):
        super().__init__()
        self.price_df = price_df
        self.tickers = list(price_df.columns) if tickers is None else tickers
        self.window = int(window)
        self.initial_cash = float(initial_cash)
        self.tx_cost_pct = float(tx_cost_pct)

        self.n_assets = len(self.tickers)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window, self.n_assets),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_assets + 1)

        self._prices = self.price_df[self.tickers].values
        self._dates = list(self.price_df.index)
        self.T = len(self._prices)
        self.reset()

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.current_step = int(self.window)
        self.cash = float(self.initial_cash)
        self.portfolio_value = float(self.initial_cash)
        self.position = 0
        self.position_entry_price = None
        self.total_steps = 0
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        start = self.current_step - self.window
        slice_ = self._prices[start : self.current_step]
        mean = slice_.mean(axis=0, keepdims=True)
        mean[mean == 0.0] = 1.0
        norm = (slice_ / mean) - 1.0
        return norm.astype(np.float32)

    def _current_price(self):
        return self._prices[self.current_step]

    def step(self, action):
        assert self.action_space.contains(action), "Invalid action"
        prev_value = self.portfolio_value
        current_prices = self._current_price()

        if action == 0:
            if self.position != 0:
                entry_price = self.position_entry_price
                asset_idx = self.position - 1
                price_now = current_prices[asset_idx]
                gross_pnl = (price_now - entry_price) / (entry_price + 1e-12)
                self.portfolio_value = self.portfolio_value * (1 + gross_pnl)
                self.portfolio_value *= 1 - self.tx_cost_pct
                self.position = 0
                self.position_entry_price = None
        else:
            asset_idx = action - 1
            if self.position == 0:
                self.position = action
                self.position_entry_price = current_prices[asset_idx]
                self.portfolio_value *= 1 - self.tx_cost_pct
            elif self.position != action:
                old_idx = self.position - 1
                price_now_old = current_prices[old_idx]
                gross_pnl = (price_now_old - self.position_entry_price) / (
                    self.position_entry_price + 1e-12
                )
                self.portfolio_value = self.portfolio_value * (1 + gross_pnl)
                self.portfolio_value *= 1 - self.tx_cost_pct
                self.position = action
                self.position_entry_price = current_prices[asset_idx]

        self.current_step += 1
        self.total_steps += 1
        done = self.current_step >= (self.T - 1)

        if self.position != 0:
            idx = self.position - 1
            price_now = self._prices[self.current_step, idx]
            gross_pnl = (price_now - self.position_entry_price) / (
                self.position_entry_price + 1e-12
            )
            current_portfolio = self.portfolio_value * (1 + gross_pnl)
        else:
            current_portfolio = self.portfolio_value

        reward = 0.0
        if prev_value != 0:
            reward = (current_portfolio - prev_value) / (abs(prev_value) + 1e-12)

        info = {
            "portfolio_value": float(current_portfolio),
            "base_portfolio": float(self.portfolio_value),
            "position": int(self.position),
            "step": int(self.current_step),
        }

        obs = self._get_obs() if not done else np.zeros_like(self._get_obs())
        return obs, float(reward), bool(done), False, info

    def render(self, mode="human"):
        cur_price = self._current_price()
        pos = self.position
        pv = None
        if pos == 0:
            pv = self.portfolio_value
        else:
            idx = pos - 1
            price_now = cur_price[idx]
            gross_pnl = (price_now - self.position_entry_price) / (
                self.position_entry_price + 1e-12
            )
            pv = self.portfolio_value * (1 + gross_pnl)
        print(
            f"Step {self.current_step}/{self.T} | Position {pos} | Portfolio {pv:.2f}"
        )
