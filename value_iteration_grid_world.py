import numpy as np

# Grid setup
rows, cols = 4, 5
g = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, -5.0],
        [25.0, np.nan, np.nan, np.nan, 100.0],
        [0.0, 50.0, 0.0, np.nan, 0.0],
        [0.0, -1.0, 0.0, 0.0, 0.0],
    ],
    dtype=float,
)

blocked = [(1, 1), (1, 2), (1, 3), (2, 3)]

actions = ["U", "R", "D", "L"]
action_vectors = {"U": (-1, 0), "R": (0, 1), "D": (1, 0), "L": (0, -1)}
clockwise = {"U": "R", "R": "D", "D": "L", "L": "U"}
counterclockwise = {"U": "L", "R": "U", "D": "R", "L": "D"}
probs = [0.5, 0.25, 0.25]

gamma = 0.9
epsilon = 1e-6

W_prev = g.copy()
policy = np.full((rows, cols), "", dtype=object)
iteration = 0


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
    delta = 0

    for r in range(rows):
        for c in range(cols):
            if (r, c) in blocked:
                policy[r, c] = "BL"
                W_curr[r, c] = np.nan
                continue

            best_val = float("-inf")
            best_action = None
            for a in actions:
                val = g[r, c] + gamma * expected_value(r, c, a, W_prev)
                if val > best_val:
                    best_val = val
                    best_action = a

            delta = min(delta, abs(best_val - W_prev[r, c]))
            W_curr[r, c] = best_val
            policy[r, c] = best_action

    if delta <= epsilon:
        break
    W_prev = W_curr

# Print results
np.set_printoptions(precision=4, suppress=True)
print(f"\nValue Iteration converged in {iteration} iterations.\n")

print("Final Value Function V(x):")
for r in range(rows):
    print(
        [
            f"{W_curr[r, c]:.4f}" if not np.isnan(W_curr[r, c]) else "BL"
            for c in range(cols)
        ]
    )

print("\nOptimal Policy π(x):")
for r in range(rows):
    print([policy[r, c] for c in range(cols)])
