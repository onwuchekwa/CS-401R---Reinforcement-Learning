import numpy as np


def value_iteration(
    g, blocked, terminal_states, gamma, epsilon, probs, max_iterations=None
):
    """
    Performs Value Iteration for a Grid World using Cost Minimization (min Bellman operator).
    """
    rows, cols = g.shape
    W_prev = g.copy()
    policy = np.full((rows, cols), "", dtype=object)
    iteration = 0

    # Static environment definitions
    actions = ["U", "R", "D", "L"]
    action_vectors = {"U": (-1, 0), "R": (0, 1), "D": (1, 0), "L": (0, -1)}

    # CORRECTED: Define clockwise and counterclockwise properly
    # For each action, what are the clockwise and counterclockwise directions?
    clockwise_map = {"U": "R", "R": "D", "D": "L", "L": "U"}
    counterclockwise_map = {"U": "L", "R": "U", "D": "R", "L": "D"}

    def is_valid(r, c):
        return 0 <= r < rows and 0 <= c < cols and (r, c) not in blocked

    def move(r, c, action):
        dr, dc = action_vectors[action]
        nr, nc = r + dr, c + dc
        return (nr, nc) if is_valid(nr, nc) else (r, c)

    def expected_value(r, c, action, W):
        # Get all possible movement directions for this action
        intended_dir = action
        clockwise_dir = clockwise_map[action]
        counterclockwise_dir = counterclockwise_map[action]

        # Calculate expected value
        total = 0
        directions = [intended_dir, clockwise_dir, counterclockwise_dir]

        for prob, direction in zip(probs, directions):
            nr, nc = move(r, c, direction)
            if (nr, nc) in terminal_states:
                total += prob * g[nr, nc]  # Terminal state: only immediate cost
            else:
                total += prob * W[nr, nc]  # Non-terminal: include future value

        return total

    # Value Iteration Loop
    while True:
        iteration += 1
        W_curr = W_prev.copy()
        delta = 0.0

        for r in range(rows):
            for c in range(cols):
                if (r, c) in blocked:
                    policy[r, c] = "BL"
                    W_curr[r, c] = np.nan
                    continue

                if (r, c) in terminal_states:
                    policy[r, c] = "•"
                    W_curr[r, c] = g[r, c]
                    continue

                best_val = float("inf")
                best_action = None
                immediate_cost = g[r, c]

                for a in actions:
                    val = immediate_cost + gamma * expected_value(r, c, a, W_prev)
                    if val < best_val:
                        best_val = val
                        best_action = a

                change = abs(best_val - W_prev[r, c])
                delta = max(delta, change)
                W_curr[r, c] = best_val
                policy[r, c] = best_action

        if max_iterations is not None and iteration == max_iterations:
            break

        if delta < epsilon:
            break

        W_prev = W_curr

    return W_curr, policy, iteration


# --- Parameters ---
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
terminal_states = [(0, 4)]
gamma_09 = 0.9
gamma_01 = 0.1
epsilon = 1e-6
probs = [0.5, 0.25, 0.25]

# --- Execute Value Iteration ---
W_final, policy_final, num_iterations = value_iteration(
    grid_world,
    blocked_cells,
    terminal_states,
    gamma_09,
    epsilon,
    probs,
)

# --- Display Results ---
np.set_printoptions(precision=4, suppress=True)

ARROW_MAP = {
    "U": "↑",
    "D": "↓",
    "L": "←",
    "R": "→",
    "•": "•",
    "BL": "BL",
}

print(f"Value Iteration converged in {num_iterations} iterations.\n")

print("Final Value Function V(x):")
for r in range(rows):
    row_values = []
    for c in range(cols):
        if (r, c) in blocked_cells:
            row_values.append("   BL")
        elif (r, c) in terminal_states:
            row_values.append(f"{W_final[r, c]:6.2f}")
        else:
            row_values.append(f"{W_final[r, c]:4.2f}")
    print(" ".join(row_values))

print("\nOptimal Policy π(x) with gamma=0.9:")
for r in range(rows):
    row_policy = []
    for c in range(cols):
        action = policy_final[r, c]
        row_policy.append(ARROW_MAP.get(action, action).center(6))
    print(" ".join(row_policy))

# Also run for gamma = 0.1 as requested in part (c)
print("\n" + "=" * 50)
print("PART (c): Running with gamma = 0.1")
print("=" * 50)

W_final_g01, policy_final_g01, num_iterations_g01 = value_iteration(
    grid_world,
    blocked_cells,
    terminal_states,
    gamma_01,
    epsilon,
    probs,
)

print(f"Value Iteration converged in {num_iterations_g01} iterations.\n")

print("Final Value Function V(x) with gamma=0.1:")
for r in range(rows):
    row_values = []
    for c in range(cols):
        if (r, c) in blocked_cells:
            row_values.append("   BL")
        elif (r, c) in terminal_states:
            row_values.append(f"{W_final_g01[r, c]:4.2f}")
        else:
            row_values.append(f"{W_final_g01[r, c]:4.2f}")
    print(" ".join(row_values))

print("\nOptimal Policy π(x) with gamma=0.1:")
for r in range(rows):
    row_policy = []
    for c in range(cols):
        action = policy_final_g01[r, c]
        row_policy.append(ARROW_MAP.get(action, action).center(6))
    print(" ".join(row_policy))
