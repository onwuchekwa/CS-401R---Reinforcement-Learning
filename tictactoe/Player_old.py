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
            return 1  # Win: +1
        elif game_result == self.opponent_letter:
            return -1  # Loss: -1
        else:
            return 0  # tie: 0

    # ----- Helper Function: Get Learning Rate ----
    def get_learning_rate(self, eta_type, n):
        # Implement different learning rate schedules based on eta_type
        if eta_type == "standard" or eta_type == "1/n":
            return 1.0 / n
        elif eta_type == "constant" or eta_type == "0.5/(n+1)":
            return 0.5 / (n + 1)
        elif eta_type == "decay" or eta_type == "1/(n+3)^2":
            return 1.0 / ((n + 3) ** 2)
        else:
            return 1.0 / n

    ############################################################################
    # this is the function you will implement policy iteration with Monte-Carlo
    # simulation for the policy evaluation step
    ############################################################################
    def train(
        self,
        eta_type="standard",
        N=1000,
        gamma=0.1,
        epsilon=0.001,
        opponent_policy="random",
        max_iterations=100,
    ):
        """
        Policy iteration with Monte-Carlo policy evaluation using discounted returns.
        This implementation performs N episodic rollouts per evaluation step and
        computes discounted return G for each first-visit RL state, then performs
        incremental updates: V <- V + eta_n * (G - V).
        """
        import random

        print(
            f"Starting training for {self.letter} using Incremental Monte Carlo Policy Evaluation..."
        )

        # generate all states where RLPlayer acts
        self.generate_all_states(TicTacToe(), "X")
        opponent = self.get_opponent_player(opponent_policy)

        # initialize V and policy for all possible states
        for state in self.all_possible_states:
            if state not in self.V:
                self.V[state] = 0.0
            # initialize policy to a legal random move if not present
            if state not in self.policy:
                t_game = TicTacToe()
                t_game.board = list(state)
                moves = t_game.empty_squares()
                if moves:
                    self.policy[state] = random.choice(moves)

        visit_counts = (
            {}
        )  # number of times each state has been visited (for eta schedule)

        for iteration in range(max_iterations):
            print(
                f"Iteration {iteration + 1}/{max_iterations}: Policy Evaluation (N={N} walks)"
            )
            # Policy evaluation via N Monte-Carlo episodes
            for ep in range(N):
                game = TicTacToe()
                episode_states = (
                    []
                )  # list of tuples (state, step_index) when RLPlayer acted
                rewards = (
                    []
                )  # reward per time step (0 for non-terminal steps, terminal reward at end)
                step = 0
                current_player = "X"

                # play an episode until terminal
                while True:
                    if current_player == self.letter:
                        state = self.get_state(game)
                        # epsilon-greedy action selection for exploration during evaluation
                        if random.random() < epsilon or state not in self.policy:
                            action = random.choice(game.empty_squares())
                        else:
                            action = self.policy[state]
                        # record the state and step when RL acts
                        episode_states.append((state, step))
                        game.make_move(action, self.letter)
                    else:
                        # opponent move (use opponent object)
                        action = opponent.get_move(game)
                        game.make_move(action, self.opponent_letter)

                    res = game.result()
                    if res != "not done":
                        # terminal: put terminal reward for this final step and break
                        terminal_r = self.get_reward(res)
                        rewards.append(terminal_r)
                        break
                    else:
                        # non-terminal step reward 0
                        rewards.append(0.0)

                    # switch player and increment step counter
                    current_player = "O" if current_player == "X" else "X"
                    step += 1

                T = len(rewards)  # total number of time steps in episode

                # For each first-visit RL state, compute discounted return G from its step index
                seen_states = set()
                for state, s in episode_states:
                    if state in seen_states:
                        continue  # first-visit MC: skip repeats
                    seen_states.add(state)

                    # compute discounted return starting at time s: G = sum_{k=s}^{T-1} gamma^{k-s} * r_k
                    G = 0.0
                    # pow_g = 1.0
                    for k in range(s, T):
                        G += (gamma ** (k - s)) * rewards[k]

                    # incremental update with learning rate from schedule
                    n = visit_counts.get(state, 0) + 1
                    visit_counts[state] = n
                    eta = self.get_learning_rate(eta_type, n)
                    v_old = self.V.get(state, 0.0)
                    self.V[state] = v_old + eta * (G - v_old)

            # ------ Policy Improvement ------
            policy_stable = True
            for state in self.all_possible_states:
                # reconstruct game from state
                game = TicTacToe()
                game.board = list(state)

                # skip terminal / full boards
                if not game.empty_squares():
                    continue

                available_moves = game.empty_squares()
                best_action = None
                best_value = -float("inf")

                for action in available_moves:
                    # simulate player's action
                    game_copy = TicTacToe()
                    game_copy.board = game.board.copy()
                    game_copy.make_move(action, self.letter)

                    # If player's move ends the game, use terminal reward directly
                    res_after_player = game_copy.result()
                    if res_after_player != "not done":
                        current_value = self.get_reward(res_after_player)
                    else:
                        # After the player's move it's the opponent's turn.
                        # Compute expected discounted return over opponent actions:
                        opp_moves = game_copy.empty_squares()
                        if not opp_moves:
                            current_value = 0.0
                        else:
                            total = 0.0
                            for opp_action in opp_moves:
                                game_copy2 = TicTacToe()
                                game_copy2.board = game_copy.board.copy()
                                game_copy2.make_move(opp_action, self.opponent_letter)

                                res_after_opp = game_copy2.result()
                                if res_after_opp != "not done":
                                    # terminal after opponent move -> use terminal reward
                                    total += self.get_reward(res_after_opp)
                                else:
                                    # non-terminal -> use estimated V for the resulting RL-player state
                                    next_state = self.get_state(game_copy2)
                                    total += self.V.get(next_state, 0.0)

                            # expected return over opponent responses (no further discounting here:
                            # V already reflects discounted returns learned during MC)
                            current_value = total / len(opp_moves)

                    if current_value > best_value:
                        best_value = current_value
                        best_action = action

                old_action = self.policy.get(state, None)
                if best_action is not None:
                    self.policy[state] = best_action
                    if old_action != best_action:
                        policy_stable = False

            # -------- Check for Convergence --------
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
