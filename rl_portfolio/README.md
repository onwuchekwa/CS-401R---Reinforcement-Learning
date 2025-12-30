# Reinforcement Learning Portfolio Optimization

This project implements a reinforcement learning approach to optimize portfolio allocation using the SARSA algorithm. The goal is to learn an optimal strategy for allocating assets in a portfolio based on historical price data.

## Project Structure

```
rl_portfolio
├── src
│   └── main.py          # Main script combining all functionalities
├── requirements.txt     # List of dependencies
├── .gitignore           # Files and directories to ignore by Git
└── README.md            # Documentation for the project
```

## Installation

To set up the project, you need to install the required dependencies. You can do this using pip. First, ensure you have Python installed, then run:

```
pip install -r requirements.txt
```

## Usage

1. **Data Fetching**: The `main.py` script will automatically fetch historical price data for selected assets using the `yfinance` library.

2. **Training the Agent**: The script initializes the `PortfolioEnv` and `SARSAAgent`, and runs a specified number of training episodes to learn the optimal portfolio allocation strategy.

3. **Evaluation**: After training, the agent's performance is evaluated by simulating its actions and plotting the portfolio value over time.

## Dependencies

The project requires the following Python packages:

- `numpy`
- `pandas`
- `yfinance`
- `matplotlib` (for plotting)

You can install these packages using the `requirements.txt` file provided.

## License

This project is licensed under the MIT License - see the LICENSE file for details.