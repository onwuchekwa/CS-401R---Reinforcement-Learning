# Player.py
import random
from TicTacToe import TicTacToe
import numpy as np


class Player:
    def __init__(self, letter):
        # letter is 'X' or 'O'
        self.letter = letter
        self.opponent_letter = "O" if self.letter == "X" else "X"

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
        print("finding optimal policy...")
        game = TicTacToe()
        self.policy = {}
        self.explore("X", game)
        print("done")

    def explore(self, player, game):
        res = game.result()
        if res == "not done":
            best_move = ""
            best_score = -float("inf") if player == self.letter else float("inf")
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


class RLPlayer(Player):
    def __init__(self, letter):
        super().__init__(letter)
        self.V = {}  # State-value function
        self.policy = {}  # Policy mapping state to action
        self.all_possible_states = []  # List of all possible states for the player

    # ----- Helper Function: Get opponent ----
    def get_opponent_player(self, opponent):
        if opponent.lower() == "random":
            return RandomPlayer(self.opponent_letter)
        elif opponent.lower() == "human":
            return HumanPlayer(self.opponent_letter)
        elif opponent.lower() == "optimal":
            return OptPlayer(self.opponent_letter)
        else:
            return RandomPlayer(self.opponent_letter)

    # ----- Helper Function: Get Reward ----
    def get_reward(self, game_result):
        if game_result == self.letter:
            return 1
        elif game_result == self.opponent_letter:
            return -1
        else:
            return 0

    # ----- Helper Function: Get Learning Rate ----
    def get_learning_rate(self, eta_type, n):
        if n <= 0:
            return 1.0
        if eta_type in ["standard", "1/n"]:
            return 1.0 / n
        elif eta_type in ["constant", "0.5/(n+1)"]:
            return 0.5 / (n + 1)
        elif eta_type in ["decay", "1/(n+3)^2"]:
            return 1.0 / ((n + 3) ** 2)
        else:
            return 1.0 / n

    # ----- Helper Function: Expected Value after Action ----
    def get_expected_value_after_action(self, game_copy, opponent):
        """
        Given a game state after the RL player takes an action,
        return the expected value of the resulting next state by averaging
        over all legal opponent replies
        """
        opponent_moves = game_copy.empty_squares()
        if not opponent_moves:
            next_state = self.get_state(game_copy)
            return self.V.get(next_state, 0.0)

        # Average over all possible opponent moves
        if isinstance(opponent, RandomPlayer):
            v_sum = 0.0
            for opp_move in opponent_moves:
                next_game = TicTacToe()
                next_game.board = game_copy.board.copy()
                next_game.make_move(opp_move, self.opponent_letter)
                result = next_game.result()
                if result != "not done":
                    v_sum += self.get_reward(result)
                else:
                    next_state = self.get_state(next_game)
                    v_sum += self.V.get(next_state, 0.0)
            expected_v = v_sum / len(opponent_moves)
            return expected_v

    ############################################################################
    # this is the function you will implement policy iteration with Monte-Carlo
    # simulation for the policy evaluation step
    ##########################################################
    def train(
        self,
        eta_type="standard",
        N=1000,
        gamma=0.1,
        epsilon=0.001,
        opponent_policy="random",
        max_iterations=100,
    ):
        print(f"Starting training for {self.letter} using Incremental Monte Carlo")

        # ---------- Initialization ----------
        self.generate_all_states(TicTacToe(), "X")
        # self.generate_all_states(TicTacToe(), self.letter)
        opponent = self.get_opponent_player(opponent_policy)
        visit_counts = {}

        for state in self.all_possible_states:
            self.V[state] = 0.0
            visit_counts[state] = 0
            game = TicTacToe()
            game.board = list(state)
            if game.empty_squares():
                self.policy[state] = random.choice(game.empty_squares())

        # ---------- Policy Iteration ----------
        for iteration in range(max_iterations):
            old_policy = self.policy.copy()
            print(
                f"Iteration {iteration + 1}/{max_iterations}: Policy Evaluation (N={N} walks)"
            )

            # ----- Policy Evaluation -----
            for walk in range(N):
                game = TicTacToe()
                episode_states = []
                rewards = []
                t = 0
                current_player = "X"

                while True:
                    if current_player == self.letter:
                        state = self.get_state(game)
                        # epsilon-greedy for exploration during evaluation
                        if random.random() < epsilon or state not in self.policy:
                            action = random.choice(game.empty_squares())
                        else:
                            action = self.policy[state]
                        episode_states.append((state, t))
                        game.make_move(action, self.letter)
                    else:
                        action = opponent.get_move(game)
                        game.make_move(action, self.opponent_letter)

                    res = game.result()
                    if res != "not done":
                        rewards.append(self.get_reward(res))
                        break
                    else:
                        rewards.append(0.0)

                    # Switch player
                    current_player = "O" if current_player == "X" else "X"
                    t += 1

                T = len(rewards)
                seen = set()
                # First-visit incremental MC with discounted returns
                for state, time_step in episode_states:
                    if state in seen:
                        continue
                    seen.add(state)
                    # Compute discounted return starting from time_step
                    G = 0.0
                    for k in range(time_step, T):
                        G += (gamma ** (k - time_step)) * rewards[k]

                    # Incremental update
                    visit_counts[state] = visit_counts.get(state, 0) + 1
                    n = visit_counts[state]
                    eta_n = self.get_learning_rate(eta_type, n)
                    v_old = self.V.get(state, 0.0)
                    self.V[state] = v_old + eta_n * (G - v_old)

            # ----- Policy Improvement -----
            policy_stable = True
            for state in self.all_possible_states:
                game = TicTacToe()
                game.board = list(state)
                available_moves = game.empty_squares()
                if not available_moves:
                    continue

                old_action = self.policy.get(state)
                best_action, best_value = None, -float("inf")

                for action in available_moves:
                    game_copy = TicTacToe()
                    game_copy.board = game.board.copy()
                    game_copy.make_move(action, self.letter)
                    terminal_reward_after_move = self.get_reward(game_copy.result())

                    if terminal_reward_after_move != 0:
                        current_value = terminal_reward_after_move
                    else:
                        current_value = self.get_expected_value_after_action(
                            game_copy, opponent
                        )

                    if current_value > best_value:
                        best_value = current_value
                        best_action = action

                self.policy[state] = best_action
                if old_action != best_action:
                    policy_stable = False

            if policy_stable:
                print(f"Policy converged after {iteration + 1} iterations.")
                break

        print(f"Training finished after {iteration + 1} iterations.")

    def get_state(self, game):
        # Convert the board to a tuple (immutable and hashable)
        return tuple(game.board)

    def get_move(self, game):
        state = self.get_state(game)
        available_moves = game.empty_squares()
        # Ensure the policy has an action for the current state
        if state not in self.policy:
            self.policy[state] = random.choice(available_moves)
        return self.policy[state]

    def generate_all_states(self, game, player_turn):
        """
        Generate all possible states for the game.
        Populate self.all_possible_states with all possible states for the player given the current state of the game.

        It is recommended to run this at the beginning of the training process once to generate all possible states for the player.

        input:
            game: the current game object (TicTacToe)
            player_turn: the player whose turn it is (self.letter or self.opponent_letter)
        output:
            None
        side effects:
            Populates self.all_possible_states with all possible states for the player given the current state of the game.
        """
        state = self.get_state(game)

        # Only add the state if it's RLPlayer's turn
        if player_turn == self.letter and state not in self.all_possible_states:
            self.all_possible_states.append(state)

        # Check for terminal state
        if game.current_winner or game.is_full():
            return

        for action in game.empty_squares():
            # Make a copy of the game
            game_copy = TicTacToe()
            game_copy.board = game.board.copy()
            game_copy.current_winner = game.current_winner

            # Make a move
            game_copy.make_move(action, player_turn)

            # Switch player turn
            next_player_turn = "O" if player_turn == "X" else "X"

            # Recursively generate states
            self.generate_all_states(game_copy, next_player_turn)
