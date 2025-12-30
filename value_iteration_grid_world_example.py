import numpy as np


def value_iteration(
    g, blocked, terminal_states, gamma, epsilon, probs, max_iterations=None
):
    """
    Performs Value Iteration for a Grid World using Cost Minimization (min Bellman operator).

    NOTE: Policy for terminal states is now assigned the symbol '•' for visualization.
    """
    rows, cols = g.shape
    W_prev = g.copy()
    policy = np.full((rows, cols), "", dtype=object)
    iteration = 0

    # Static environment definitions
    actions = ["U", "R", "D", "L"]
    action_vectors = {"U": (-1, 0), "R": (0, 1), "D": (1, 0), "L": (0, -1)}
    clockwise = {"U": "R", "R": "D", "D": "L", "L": "U"}
    counterclockwise = {"U": "L", "R": "U", "D": "R", "L": "D"}

    def is_valid(r, c):
        return 0 <= r < rows and 0 <= c < cols and (r, c) not in blocked

    def move(r, c, action):
        dr, dc = action_vectors[action]
        nr, nc = r + dr, c + dc
        return (nr, nc) if is_valid(nr, nc) else (r, c)

    def expected_value(r, c, action, W):
        return sum(
            prob * W[move(r, c, direction)]
            for prob, direction in zip(
                probs, [action, clockwise[action], counterclockwise[action]]
            )
        )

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
                    # MODIFICATION: Assign dot symbol '•' instead of 'T'
                    policy[r, c] = "•"
                    W_curr[r, c] = g[r, c]
                    continue

                # --- Core Modification for Minimization ---
                best_val = float("inf")
                best_action = None

                immediate_cost = g[r, c]

                for a in actions:
                    # V(s) = min_a ( g(s) + gamma * E[V(s')] )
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


# --- Parameters for the Slide's Grid World Example (Cost Minimization with g(x)=0 transient cost) ---

rows, cols = 3, 4
g_slide_example = np.array(
    [[0.0, 0.0, 0.0, -1.0], [0.0, np.nan, 0.0, 100.0], [0.0, 0.0, 0.0, 0.0]],
    dtype=float,
)

blocked_slide_example = [(1, 1)]
terminal_states_slide_example = [(0, 3), (1, 3)]
gamma_slide_example = 0.9
epsilon = 1e-4
probs_slide_example = [0.8, 0.1, 0.1]

# --- Execute Value Iteration ---

W_final, policy_final, num_iterations = value_iteration(
    g_slide_example,
    blocked_slide_example,
    terminal_states_slide_example,
    gamma_slide_example,
    epsilon,
    probs_slide_example,
)

# --- Display Results with ASCII Arrows and Dot Symbol ---

np.set_printoptions(precision=4, suppress=True)

# Define the arrow/symbol mapping
ARROW_MAP = {
    "U": "↑",
    "D": "↓",
    "L": "←",
    "R": "→",
    "•": "•",  # Terminal state symbol
    "BL": "BL",
}

print(f"Value Iteration converged in {num_iterations} iterations.\n")

print("Final Value Function V(x):")
for r in range(rows):
    row_values = []
    for c in range(cols):
        if (r, c) in blocked_slide_example:
            row_values.append("   BL")
        elif (r, c) in terminal_states_slide_example:
            row_values.append(f"{W_final[r, c]:6.2f}")
        else:
            row_values.append(f"{W_final[r, c]:6.4f}")
    print(" ".join(row_values))

print("\nOptimal Policy π(x) (ASCII Arrows and Dot):")
for r in range(rows):
    row_policy = []
    for c in range(cols):
        action = policy_final[r, c]
        # Center the symbol/arrow for visual clarity
        row_policy.append(ARROW_MAP.get(action, action).center(6))
    print(" ".join(row_policy))
