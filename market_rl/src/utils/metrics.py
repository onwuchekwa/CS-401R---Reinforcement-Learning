import numpy as np


def portfolio_returns_from_values(values):
    arr = np.array(values, dtype=float)
    if len(arr) < 2:
        return np.array([])
    return arr[1:] / arr[:-1] - 1.0


def sharpe_ratio(returns, risk_free=0.0, annualization=252.0):
    if len(returns) == 0:
        return 0.0
    mean = np.mean(returns) * annualization
    vol = np.std(returns) * np.sqrt(annualization)
    if vol == 0:
        return 0.0
    return (mean - risk_free) / vol


def volatility(returns, annualization=252.0):
    return float(np.std(returns) * np.sqrt(annualization))


def max_drawdown(values):
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    drawdown = (arr - peak) / (peak + 1e-12)
    return float(np.min(drawdown))
