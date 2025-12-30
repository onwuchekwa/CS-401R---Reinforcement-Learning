# RL TicTacToe: PPO vs GRPO

This project implements and compares two reinforcement learning algorithms—Proximal Policy Optimization (PPO) and Group Relative Policy Optimization (GRPO)—for learning to play optimal TicTacToe. The codebase is designed for educational and experimental purposes, allowing you to train, evaluate, and analyze RL agents in a classic game environment.

## Features
- **PPO and GRPO Agents:** Modular implementations for TicTacToe.
- **Training and Validation:** Track agent performance against random and optimal opponents.
- **Performance Plots:** Visualize learning curves for both X and O players.
- **Complexity Analysis:** Includes theoretical and empirical resource usage.
- **Reproducible Results:** Caching and deterministic settings for fair comparison.

## Getting Started

### Prerequisites
- Python 3.7+
- Required packages: `numpy`, `matplotlib`, `tqdm`

Install dependencies:
```bash
pip install numpy matplotlib tqdm
```

### Running Training
To train both PPO and GRPO agents and generate results:
```bash
python midterms/midterm2/main.py
```

- Training progress and results will be printed to the console.
- Policy files and state caches are saved in the `data/` directory.
- Training plots are saved as PNG files in the working directory:
  - `ppo_training_X.png`, `ppo_training_O.png`
  - `grpo_training_X.png`, `grpo_training_O.png`

### Example Training Curves

#### PPO Training
![PPO Training X](ppo_training_X.png)
![PPO Training O](ppo_training_O.png)

#### GRPO Training
![GRPO Training X](grpo_training_X.png)
![GRPO Training O](grpo_training_O.png)

## How to Use
- Modify parameters in `main.py` to change the number of episodes, actors, or other hyperparameters.
- To run only PPO or GRPO, use the `-p` or `-g` flags, respectively.
- Results and complexity analysis are documented in `midterm2.md`.
- To train from scratch use the `-s` flag, otherwise it loads the cached policies.  ```

## Project Structure
- `Player.py` — Agent implementations (PPO, GRPO, etc.)
- `TicTacToe.py` — Game environment
- `main.py` — Training and evaluation script
- `midterm2.md` — Full report and analysis
- `data/` — Cached states and policies

## References
- [Proximal Policy Optimization Algorithms (PPO)](https://arxiv.org/abs/1707.06347)
- [Group Relative Policy Optimization (GRPO)](https://arxiv.org/abs/2402.03300)

---
