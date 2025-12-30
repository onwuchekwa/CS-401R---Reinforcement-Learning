import numpy as np


def policy_iteration(
    g, blocked, terminal_states, gamma, epsilon, probs, max_iterations=None
):
    """
    Performs Policy Iteration for a Grid World using Cost Minimization.

    Args:
        g (np.ndarray): Grid of immediate costs
        blocked (list): List of (r,c) blocked cell coordinates
        terminal_states (list): List of (r,c) terminal state coordinates
        gamma (float): Discount factor
        epsilon (float): Convergence threshold
        probs (list): Transition probabilities [intended, clockwise, counterclockwise]
        max_iterations (int): Maximum number of iterations (optional)

    Returns:
        tuple: (V, policy, iterations)
    """
    rows, cols = g.shape
    V = g.copy()

    # Initialize policy randomly
    actions = ["U", "R", "D", "L"]
    policy = np.full((rows, cols), "U", dtype=object)

    # Mark blocked and terminal cells
    for r, c in blocked:
        policy[r, c] = "BL"
        V[r, c] = np.nan
    for r, c in terminal_states:
        policy[r, c] = "•"

    action_vectors = {"U": (-1, 0), "R": (0, 1), "D": (1, 0), "L": (0, -1)}
    clockwise = {"U": "R", "R": "D", "D": "L", "L": "U"}
    counterclockwise = {"U": "L", "R": "U", "D": "R", "L": "D"}

    def is_valid(r, c):
        return 0 <= r < rows and 0 <= c < cols and (r, c) not in blocked

    def move(r, c, action):
        dr, dc = action_vectors[action]
        nr, nc = r + dr, c + dc
        return (nr, nc) if is_valid(nr, nc) else (r, c)

    def expected_value(r, c, action, V_val):
        """Calculate expected value for given state-action pair"""
        total = 0
        for prob, direction in zip(
            probs, [action, clockwise[action], counterclockwise[action]]
        ):
            nr, nc = move(r, c, direction)
            # Terminal states: only immediate cost, no future value
            if (nr, nc) in terminal_states:
                total += prob * g[nr, nc]
            else:
                total += prob * V_val[nr, nc]
        return total

    def policy_evaluation(current_policy, V_current):
        """Evaluate policy until convergence"""
        while True:
            delta = 0.0
            new_V = V_current.copy()

            for r in range(rows):
                for c in range(cols):
                    if (r, c) in blocked or (r, c) in terminal_states:
                        continue

                    action = current_policy[r, c]
                    # Bellman equation for current policy
                    val = g[r, c] + gamma * expected_value(r, c, action, V_current)

                    change = abs(val - V_current[r, c])
                    if change > delta:
                        delta = change
                    new_V[r, c] = val

            V_current = new_V

            if delta <= epsilon:
                break

        return V_current

    def policy_improvement(V_current, current_policy):
        """Improve policy greedily"""
        policy_stable = True

        for r in range(rows):
            for c in range(cols):
                if (r, c) in blocked or (r, c) in terminal_states:
                    continue

                # Find best action (MINIMIZATION for costs)
                best_val = float("inf")
                best_action = current_policy[r, c]

                for a in actions:
                    val = g[r, c] + gamma * expected_value(r, c, a, V_current)
                    if val < best_val:  # MINIMIZATION: choose action with lowest cost
                        best_val = val
                        best_action = a

                # Check if policy changed
                if current_policy[r, c] != best_action:
                    policy_stable = False
                    current_policy[r, c] = best_action

        return policy_stable

    # Policy Iteration Loop
    iterations = 0
    while True:
        iterations += 1
        V = policy_evaluation(policy, V)

        if policy_improvement(V, policy):
            break

        if max_iterations is not None and iterations >= max_iterations:
            break

    return V, policy, iterations


def print_results(
    V, policy, blocked, terminal_states, iterations, title="Policy Iteration"
):
    """Print formatted results"""
    rows, cols = V.shape

    ARROW_MAP = {"U": "↑", "R": "→", "D": "↓", "L": "←", "•": "•", "BL": "BL"}

    print(f"\n{title} converged in {iterations} iterations.\n")

    print("Final Value Function V(x):")
    for r in range(rows):
        row_values = []
        for c in range(cols):
            if (r, c) in blocked:
                row_values.append("   BL")
            elif (r, c) in terminal_states:
                row_values.append(f"{V[r, c]:6.2f}")
            else:
                row_values.append(f"{V[r, c]:6.2f}")
        print(" ".join(row_values))

    print("\nOptimal Policy π(x):")
    for r in range(rows):
        row_policy = []
        for c in range(cols):
            action = policy[r, c]
            row_policy.append(ARROW_MAP.get(action, action).center(6))
        print(" ".join(row_policy))


# Example usage
if __name__ == "__main__":
    # Grid parameters
    rows, cols = 4, 5
    grid_world = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, -5.0],
            [25.0, np.nan, np.nan, np.nan, 100.0],
            [0.0, 50.0, 0.0, np.nan, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    blocked_cells = [(1, 1), (1, 2), (1, 3), (2, 3)]
    terminal_states = [(0, 4)]  # Only the -5 cell is terminal
    probabilities = [0.5, 0.25, 0.25]  # intended, clockwise, counterclockwise

    # Test with gamma = 0.9
    print("=" * 50)
    print("PART (a) and (b): Running with gamma = 0.9")
    print("=" * 50)

    V_final, policy_final, num_iterations = policy_iteration(
        grid_world,
        blocked_cells,
        terminal_states,
        gamma=0.9,
        epsilon=1e-6,
        probs=probabilities,
    )

    print_results(V_final, policy_final, blocked_cells, terminal_states, num_iterations)

    # Test with gamma = 0.1 for part (c)
    print("\n" + "=" * 50)
    print("PART (c): Running with gamma = 0.1")
    print("=" * 50)

    V_final, policy_final, num_iterations = policy_iteration(
        grid_world,
        blocked_cells,
        terminal_states,
        gamma=0.1,
        epsilon=1e-6,
        probs=probabilities,
    )

    print_results(V_final, policy_final, blocked_cells, terminal_states, num_iterations)
