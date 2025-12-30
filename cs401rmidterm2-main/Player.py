# Player.py
import random
from TicTacToe import TicTacToe
import numpy as np
import pickle
from utils import timing, Model
from tqdm import tqdm
import matplotlib.pyplot as plt

class Player:
    def __init__(self, letter):
        # letter is 'X' or 'O'
        self.letter = letter
        self.opponent_letter = 'O' if self.letter == 'X' else 'X'

    def get_move(self, game):
        pass


class RandomPlayer(Player):
    def get_move(self, game):
        # Randomly choose a valid move
        square = random.choice(game.empty_squares())
        return square


class HumanPlayer(Player):
    def get_move(self, game):
        # Ask user for input
        valid_square = False
        val = None
        while not valid_square:
            square = input(f"Your turn ({self.letter}). Input move (0-8): ")
            try:
                val = int(square)
                if val not in game.empty_squares():
                    raise ValueError
                valid_square = True
            except ValueError:
                print("Invalid move. Try again.")
        return val


class OptPlayer(Player):

    def __init__(self, letter):
        super().__init__(letter)
        self.name = f"Optimal Player {self.letter}"
        self.model = Model(f'data/optimal_policy_{self.letter}.pkl')
        #Added saving policy as a pickle file to vastly improve load times
        self.policy = self.model.load()
        if self.policy is None:
            game = TicTacToe()
            self.policy = {}
            self.explore('X', game)
            self.model.save(self.policy)

    def explore(self, player, game):
        res = game.result()
        if res == 'not done':
            best_move = ''
            best_score = -float('inf') if player == self.letter else float('inf')
            for move in game.empty_squares():
                new_game = TicTacToe()
                new_game.board = game.board.copy()
                new_game.make_move(move, player)
                if player == self.letter:
                    new_player = self.opponent_letter
                else:
                    new_player = self.letter
                score = self.explore(new_player, new_game)
                if player == self.letter and score > best_score:
                    best_score = score
                    best_move = move
                elif player == self.opponent_letter and score < best_score:
                    best_score = score
                    best_move = move
            if player == self.letter:
                state = tuple(game.board)
                self.policy[state] = best_move
            return best_score

        elif res == self.letter:
            return 1
        elif res == self.opponent_letter:
            return -1
        else:
            return 0

    def get_move(self, game):
        state = tuple(game.board)
        return self.policy[state]


class PPOPlayer(Player):
    def __init__(self, letter):
        super().__init__(letter)
        self.name = f"PPO Player {self.letter}"
        self.model = Model(f'data/ppo_policy_{self.letter}.pkl')
        self.policy = self.model.load() or {}
        self.model_loaded = self.policy != {}            
        self.old_policy = {}
        self.value = {}
        self.states = self.generate_all_states()
        for state in self.states:
            self.policy[state] = np.zeros(9)  # Initialize policy parameters
            self.value[state] = 0.0
        self.old_policy = {state: self.policy[state].copy() for state in self.states}

    def generate_all_states(self, game=None, player_turn='X'):
        import os
        states_path = f"data/tictactoe_states_{self.letter}.pkl"
        if os.path.exists(states_path):
            with open(states_path, "rb") as f:
                return pickle.load(f)
        states = []
        def _explore(game, player_turn):
            state = tuple(game.board)
            if player_turn == self.letter and state not in states:
                states.append(state)
            if game.result() != 'not done':
                return
            for action in game.empty_squares():
                game_copy = TicTacToe()
                game_copy.board = game.board.copy()
                game_copy.make_move(action, player_turn)
                next_player = 'O' if player_turn == 'X' else 'X'
                _explore(game_copy, next_player)
        if game is None:
            game = TicTacToe()
        _explore(game, player_turn)
        with open(states_path, "wb") as f:
            pickle.dump(states, f)
        return states

    def get_action_probs(self, state):
        params = self.policy.get(state, np.zeros(9))
        exp_params = np.exp(params - np.max(params))
        probs = exp_params / np.sum(exp_params)
        return probs

    def choose_action(self, game):
        state = tuple(game.board)
        probs = self.get_action_probs(state)
        legal_moves = game.empty_squares()
        # Mask illegal moves
        masked_probs = np.zeros(9)
        masked_probs[legal_moves] = probs[legal_moves]
        if np.sum(masked_probs) > 0:
            masked_probs /= np.sum(masked_probs)
        else:
            masked_probs[legal_moves] = 1 / len(legal_moves)
        action = np.random.choice(9, p=masked_probs)
        log_prob = np.log(masked_probs[action])
        return action, log_prob
    def get_move(self, game):
        state = tuple(game.board)
        probs = self.get_action_probs(state)
        legal_moves = game.empty_squares()
        best_action = max(legal_moves, key=lambda move: probs[move])
        return best_action
    
    @timing
    def train(self, num_episodes=1000, num_actors=10, time_steps=10, gamma=0.99, epsilon=0.2, eta=0.01, K=10, M=32, opponent_policy='random', plot=True, validation_games=10):
        if opponent_policy == 'optimal':
            self.opponent = OptPlayer(self.opponent_letter)
        else:
            self.opponent = RandomPlayer(self.opponent_letter)
        rewards_per_episode = []
        val_scores_random = []
        val_scores_opt = []
        val_steps = []
        if self.model_loaded:
            self.policy = self.policy
        else:
            for episode in tqdm(range(num_episodes)):
                trajectories = []
                total_reward = 0
                for _ in range(num_actors):
                    # Run old policy in environment for T time steps
                    traj = self.collect_trajectory_with_old_policy(time_steps)
                    total_reward += sum([step[3] for step in traj])
                    trajectories.append(traj)
                # Compute advantage estimates
                all_returns, all_advantages = self.estimate_advantages(trajectories, gamma)
                # Update value function
                self.update_value_function(trajectories, all_returns, eta)
                # Optimize surrogate L wrt theta with K epochs and minibatch size M<=NT
                self.optimize_surrogate(trajectories, all_advantages, epsilon, eta, K, M)
                # update policy (theta_old <- theta)
                self.update_old_policy()
                rewards_per_episode.append(total_reward / num_actors)
                # Validation every (num_episodes//10) episodes vs random and optimal player
                if (episode+1) % max(1, (num_episodes//10)) == 0:
                    # vs Random
                    val_score_random = 0
                    val_opponent_random = RandomPlayer(self.opponent_letter)
                    for _ in range(validation_games):
                        game = TicTacToe()
                        if self.letter == 'X':
                            result = game.play(self, val_opponent_random, print_game=False)
                        else:
                            result = game.play(val_opponent_random, self, print_game=False)
                        if result == self.letter:
                            val_score_random += 1
                        elif result == self.opponent_letter:
                            val_score_random -= 1
                    avg_score_random = val_score_random / validation_games
                    val_scores_random.append(avg_score_random)
                    # vs Optimal
                    val_score_opt = 0
                    val_opponent_opt = OptPlayer(self.opponent_letter)
                    for _ in range(validation_games):
                        game = TicTacToe()
                        if self.letter == 'X':
                            result = game.play(self, val_opponent_opt, print_game=False)
                        else:
                            result = game.play(val_opponent_opt, self, print_game=False)
                        if result == self.letter:
                            val_score_opt += 1
                        elif result == self.opponent_letter:
                            val_score_opt -= 1
                    avg_score_opt = val_score_opt / validation_games
                    val_scores_opt.append(avg_score_opt)
                    val_steps.append(episode+1)
            # Save policy
            self.model.save(self.policy)
        # Plotting
        if plot:
            plt.figure(figsize=(10,5))
            plt.suptitle(self.name)
            plt.subplot(1,2,1)
            plt.plot(rewards_per_episode)
            plt.xlabel('Episode')
            plt.ylabel('Avg Total Reward')
            plt.title('Training Reward')
            plt.grid(True)
            plt.subplot(1,2,2)
            plt.plot(val_steps, val_scores_random, marker='o', label='Avg Score vs Random')
            plt.plot(val_steps, val_scores_opt, marker='x', label='Avg Score vs Optimal')
            plt.xlabel('Episode')
            plt.ylabel('Avg Score (Win=1, Tie=0, Loss=-1)')
            plt.title('Validation')
            plt.ylim(-1,1)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f'ppo_training_{self.letter}.png')
            plt.close()

    def update_value_function(self, trajectories, all_returns, eta):
        # Update value function using mean squared error between predicted value and actual return
        idx = 0
        for traj in trajectories:
            for (state, _, _, _), ret in zip(traj, all_returns[idx:idx+len(traj)]):
                self.value[state] += eta * (ret - self.value[state])
            idx += len(traj)

    def estimate_advantages(self, trajectories, gamma):
        # Compute returns and advantages for all steps in all trajectories
        all_returns = []
        all_advantages = []
        for traj in trajectories:
            returns = []
            advantages = []
            next_value = 0
            for t in reversed(range(len(traj))):
                state, action, log_prob, reward = traj[t]
                G = reward + gamma * next_value
                returns.insert(0, G)
                adv = reward + gamma * next_value - self.value[state]
                advantages.insert(0, adv)
                next_value = self.value[state]
            all_returns.extend(returns)
            all_advantages.extend(advantages)
        all_advantages = np.array(all_advantages)
        # Normalize advantages
        mean_adv = np.mean(all_advantages)
        std_adv = np.std(all_advantages) + 1e-8
        all_advantages = (all_advantages - mean_adv) / std_adv
        return np.array(all_returns), all_advantages

    def collect_trajectory_with_old_policy(self, T):
        trajectory = []
        game = TicTacToe()
        player = 'X'
        t = 0
        while game.result() == 'not done' and t < T:
            if player == self.letter:
                action, log_prob = self.choose_action_with_old_policy(game)
                trajectory.append((tuple(game.board), action, log_prob))
                game.make_move(action, self.letter)
            else:
                action = self.opponent.get_move(game)
                game.make_move(action, self.opponent_letter)
            player = 'O' if player == 'X' else 'X'
            t += 1
        reward = 1 if game.result() == self.letter else (-1 if game.result() == self.opponent_letter else 0)
        for i, step in enumerate(trajectory):
            trajectory[i] = step + (reward,)
        return trajectory

    def choose_action_with_old_policy(self, game):
        state = tuple(game.board)
        probs = self.get_action_probs_old(state)
        legal_moves = game.empty_squares()
        masked_probs = np.zeros(9)
        masked_probs[legal_moves] = probs[legal_moves]
        if np.sum(masked_probs) > 0:
            masked_probs /= np.sum(masked_probs)
        else:
            masked_probs[legal_moves] = 1 / len(legal_moves)
        action = np.random.choice(9, p=masked_probs)
        log_prob = np.log(masked_probs[action])
        return action, log_prob

    def get_action_probs_old(self, state):
        # Use the old policy parameters for ratio calculation
        params = self.old_policy.get(state, np.zeros(9))
        exp_params = np.exp(params - np.max(params))
        probs = exp_params / np.sum(exp_params)
        return probs

    def optimize_surrogate(self, trajectories, all_advantages, epsilon, eta, K, M):
        # Flatten trajectories for batching
        flat = []
        for traj in trajectories:
            flat.extend(traj)
        n = len(flat)
        indices = np.arange(n)
        for _ in range(K):
            np.random.shuffle(indices)
            for start in range(0, n, M):
                end = min(start + M, n)
                batch_idx = indices[start:end]
                batch = [flat[i] for i in batch_idx]
                batch_adv = all_advantages[batch_idx]
                self.ppo_clipped_update(batch, batch_adv, epsilon, eta)

    def ppo_clipped_update(self, batch, batch_adv, epsilon, eta):
        for i, (state, action, old_log_prob, _) in enumerate(batch):
            probs = self.get_action_probs(state)
            new_log_prob = np.log(probs[action])
            ratio = np.exp(new_log_prob - old_log_prob)
            clipped_ratio = np.clip(ratio, 1 - epsilon, 1 + epsilon)
            surrogate = min(ratio * batch_adv[i], clipped_ratio * batch_adv[i])
            self.policy[state][action] += eta * surrogate

    def update_old_policy(self):
        self.old_policy = {state: params.copy() for state, params in self.policy.items()}

    

# Algorithm 1: Iterative Group Relative Policy Optimization
# Input: initial policy model πθinit ; reward models rφ; task prompts D; hyperparameters ε, β, μ
class GRPOPlayer(Player):
    def __init__(self, letter):
        super().__init__(letter)
        # 1: policy model πθ ← πθinit
        self.name = f"GRPO Player {self.letter}"
        self.policy = {}  # State to policy parameters (9 actions), serving as πθinit
        self.value = {}  # Value function for states
        self.reward_model = {}  # Simple reward model rφ
        self.states = self.generate_all_states()
        for state in self.states:
            self.policy[state] = np.zeros(9)  # Initialize policy parameters
            self.value[state] = 0.0  # Initialize value
            self.reward_model[state] = 0.0  # Initialize reward model

    def generate_all_states(self, game=None, player_turn='X'):
        import os
        states_path = f"data/tictactoe_states_{self.letter}.pkl"
        if os.path.exists(states_path):
            with open(states_path, "rb") as f:
                return pickle.load(f)
        states = []
        def _explore(game, player_turn):
            state = tuple(game.board)
            if player_turn == self.letter and state not in states:
                states.append(state)
            if game.result() != 'not done':
                return
            for action in game.empty_squares():
                game_copy = TicTacToe()
                game_copy.board = game.board.copy()
                game_copy.make_move(action, player_turn)
                next_player = 'O' if player_turn == 'X' else 'X'
                _explore(game_copy, next_player)
        if game is None:
            game = TicTacToe()
        _explore(game, player_turn)
        with open(states_path, "wb") as f:
            pickle.dump(states, f)
        return states

    def get_action_probs(self, state):
        params = self.policy.get(state, np.zeros(9))
        exp_params = np.exp(params - np.max(params))
        probs = exp_params / np.sum(exp_params)
        return probs

    def choose_action(self, game):
        state = tuple(game.board)
        probs = self.get_action_probs(state)
        legal_moves = game.empty_squares()
        masked_probs = np.zeros(9)
        masked_probs[legal_moves] = probs[legal_moves]
        if np.sum(masked_probs) > 0:
            masked_probs /= np.sum(masked_probs)
        else:
            masked_probs[legal_moves] = 1 / len(legal_moves)
        action = np.random.choice(9, p=masked_probs)
        log_prob = np.log(masked_probs[action])
        return action, log_prob

    @timing
    def train(self, num_episodes=1000, M = 10, gamma=0.99, epsilon=0.2, eta=0.1, G=25, mu=4, opponent_policy='random', beta=0.01, plot=True, validation_games=10):
        # 2: for iteration = 1, . . . , I do
        rewards_per_episode = []
        val_scores_random = []
        val_scores_opt = []
        val_steps = []
        for iteration in tqdm(range(num_episodes)):
            # 3: reference model πref ← πθ
            pi_ref = {state: self.policy[state].copy() for state in self.states}
            # 4: for step = 1, . . . , M do
            for step in range(M):
                # 5: Sample a batch Db from D
                batch_trajectories = self.sample_batch(G, opponent_policy)
                # Track total reward for this batch
                total_reward = sum([step[-1] for traj in batch_trajectories for step in traj]) / (G if G > 0 else 1)
                rewards_per_episode.append(total_reward)
                # 6: Update the old policy model πθold ← πθ
                pi_theta_old = {state: self.policy[state].copy() for state in self.states}
                # 7: Sample G outputs {oi}G_i=1 ∼ πθold (· | q) for each question q ∈ Db
                # (Already done in sample_batch)
                # 8: Compute rewards {ri}G_i=1 for each sampled output oi by running rφ
                # (Rewards assigned in sample_batch)
                # 9: Compute Â_{i,t} for the t-th token of oi through group relative advantage estimation.
                all_advantages, all_returns = self.compute_advantages(batch_trajectories, gamma)
                # 10: for GRPO iteration = 1, . . . , μ do
                for grpo_iter in range(1, mu + 1):
                    # 11: Update the policy model πθ by maximizing the GRPO objective (Equation 21)
                    self.update_policy(batch_trajectories, all_advantages, epsilon, eta)
                # 12: Update rφ through continuous training using a replay mechanism.
                self.update_reward_model(batch_trajectories, all_returns, beta)
            # Validation every (num_episodes//10) iterations vs random and optimal player
            if (iteration) % max(1, (num_episodes//10)) == 0:
                # vs Random
                val_score_random = 0
                val_opponent_random = RandomPlayer(self.opponent_letter)
                for _ in range(validation_games):
                    game = TicTacToe()
                    if self.letter == 'X':
                        result = game.play(self, val_opponent_random, print_game=False)
                    else:
                        result = game.play(val_opponent_random, self, print_game=False)
                    if result == self.letter:
                        val_score_random += 1
                    elif result == self.opponent_letter:
                        val_score_random -= 1
                avg_score_random = val_score_random / validation_games
                val_scores_random.append(avg_score_random)
                # vs Optimal
                val_score_opt = 0
                val_opponent_opt = OptPlayer(self.opponent_letter)
                for _ in range(validation_games):
                    game = TicTacToe()
                    if self.letter == 'X':
                        result = game.play(self, val_opponent_opt, print_game=False)
                    else:
                        result = game.play(val_opponent_opt, self, print_game=False)
                    if result == self.letter:
                        val_score_opt += 1
                    elif result == self.opponent_letter:
                        val_score_opt -= 1
                avg_score_opt = val_score_opt / validation_games
                val_scores_opt.append(avg_score_opt)
                val_steps.append(iteration)
        # Output πθ
        self.save_policy()
        # Plotting
        if plot:
            plt.figure(figsize=(10,5))
            plt.suptitle(self.name)
            plt.subplot(1,2,1)
            plt.plot(rewards_per_episode)
            plt.xlabel('Iteration')
            plt.ylabel('Avg Total Reward')
            plt.title('Training Reward')
            plt.grid(True)
            plt.subplot(1,2,2)
            plt.plot(val_steps, val_scores_random, marker='o', label='Avg Score vs Random')
            plt.plot(val_steps, val_scores_opt, marker='x', label='Avg Score vs Optimal')
            plt.xlabel('Iteration')
            plt.ylabel('Avg Score (Win=1, Tie=0, Loss=-1)')
            plt.title('Validation')
            plt.ylim(-1,1)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f'grpo_training_{self.letter}.png')
            plt.close()

    def sample_batch(self, G, opponent_policy):
        batch_trajectories = []
        if opponent_policy == 'optimal':
            opponent = OptPlayer(self.opponent_letter)
        else:
            opponent = RandomPlayer(self.opponent_letter)
        for _ in range(G):
            trajectory = []
            game = TicTacToe()
            current_player = 'X'
            while game.result() == 'not done':
                if current_player == self.letter:
                    action, log_prob = self.choose_action(game)
                    trajectory.append((tuple(game.board), action, log_prob))
                    game.make_move(action, self.letter)
                else:
                    action = opponent.get_move(game)
                    game.make_move(action, self.opponent_letter)
                current_player = 'O' if current_player == 'X' else 'X'
            reward = 1 if game.result() == self.letter else (-1 if game.result() == self.opponent_letter else 0)
            for i, step in enumerate(trajectory):
                trajectory[i] = step + (reward,)
            batch_trajectories.append(trajectory)
        return batch_trajectories

    def compute_advantages(self, batch_trajectories, gamma):
        all_advantages = []
        all_returns = []
        for traj in batch_trajectories:
            returns = []
            advantages = []
            next_v = 0
            for t in reversed(range(len(traj))):
                state, action, log_prob, r = traj[t]
                G_val = r + gamma * next_v
                returns.insert(0, G_val)
                adv = G_val - self.value[state]
                advantages.insert(0, adv)
                next_v = self.value[state]
            all_returns.extend(returns)
            all_advantages.extend(advantages)
        all_advantages = np.array(all_advantages)
        mean_adv = np.mean(all_advantages)
        std_adv = np.std(all_advantages) + 1e-8
        all_advantages = (all_advantages - mean_adv) / std_adv
        return all_advantages, all_returns

    def update_policy(self, batch_trajectories, all_advantages, epsilon, eta):
        idx = 0
        grad_policy = {state: np.zeros(9) for state in self.states}
        for traj in batch_trajectories:
            for state, action, old_log_prob, _ in traj:
                advantage = all_advantages[idx]
                idx += 1
                probs = self.get_action_probs(state)
                new_log_prob = np.log(probs[action])
                ratio = np.exp(new_log_prob - old_log_prob)
                surrogate = min(ratio * advantage, np.clip(ratio, 1 - epsilon, 1 + epsilon) * advantage)
                grad_policy[state][action] += surrogate
        for state in self.states:
            self.policy[state] += eta * grad_policy[state]

    def update_reward_model(self, batch_trajectories, all_returns, beta):
        idx = 0
        for traj in batch_trajectories:
            for (state, _, _, _), r in zip(traj, all_returns[idx:idx+len(traj)]):
                self.reward_model[state] += beta * (r - self.reward_model[state])
            idx += len(traj)

    def save_policy(self):
        with open(f'data/grpo_policy_{self.letter}.pkl', 'wb') as f:
            pickle.dump(self.policy, f)

    def get_move(self, game):
        state = tuple(game.board)
        probs = self.get_action_probs(state)
        legal_moves = game.empty_squares()
        best_action = max(legal_moves, key=lambda a: probs[a])
        return best_action
