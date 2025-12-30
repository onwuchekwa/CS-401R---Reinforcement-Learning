import numpy as np

# --- 1. Grid and Parameter Setup ---

# Dimensions of the grid (4 rows, 5 columns)
ROWS, COLS = 4, 5

# Current belief state b_k
initial_belief_k = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 0.0, 0.0],
        [0.1, 0.1, 0.2, 0.0, 0.0],
        [0.1, 0.2, 0.1, 0.1, 0.0],
    ]
)

# Define Obstacles (cells with 0 belief mass that act as walls)
OBSTACLES = [(1, 1), (1, 2), (1, 3), (2, 3)]

# Action and observation
ACTION_UK = "left"
# The observed cell y_{k+1} (orange cell at row 2, column 2)
OBSERVATION_Y_KP1 = (2, 2)

# Motion model probabilities P(x' | x, u)
P_INTENDED = 0.5
P_LATERAL = 0.25

# Observation model probability P(y | x')
# P(y_kp1 | x') = 0.2 if y_kp1 is x' or one of x''s 4 neighbors.
P_OBSERVATION = 0.2

# --- 2. Helper Functions ---

def is_valid(r, c):
    """Checks if a cell is within the grid boundaries."""
    return 0 <= r < ROWS and 0 <= c < COLS


def is_obstacle(r, c):
    """Checks if a cell is one of the defined obstacles."""
    return (r, c) in OBSTACLES


def get_target_cell(r, c, action):
    """Returns the intended target cell (r', c') given a current cell (r, c) and action."""
    if action == "left":
        return r, c - 1
    elif action == "right":
        return r, c + 1
    elif action == "up":
        return r - 1, c
    elif action == "down":
        return r + 1, c
    return r, c


def get_lateral_cells(r, c, action):
    """Returns the two lateral cells given a current cell (r, c) and action."""
    lateral_cells = []
    if action in ["left", "right"]:
        lateral_cells.extend([(r - 1, c), (r + 1, c)])  # Up and Down
    elif action in ["up", "down"]:
        lateral_cells.extend([(r, c - 1), (r, c + 1)])  # Left and Right

    # Filter only for cells within bounds
    return [(r_lat, c_lat) for r_lat, c_lat in lateral_cells if is_valid(r_lat, c_lat)]


# --- 3. POMDP Belief Update Logic ---


def prediction_update(b_k, action):
    """
    Calculates the predicted belief state b_bar_{k+1} (motion update).
    b_bar_{k+1}(x') = sum_x P(x' | x, u) * b_k(x)
    """
    b_bar_kp1 = np.zeros((ROWS, COLS))

    # Iterate over all possible next states x'=(r_prime, c_prime)
    for r_prime in range(ROWS):
        for c_prime in range(COLS):
            # If x' is an obstacle, its predicted probability must be 0
            if is_obstacle(r_prime, c_prime):
                continue

            sum_of_probs = 0.0

            # Iterate over all current states x=(r, c)
            for r in range(ROWS):
                for c in range(COLS):
                    # Skip current states with 0 probability (or obstacles)
                    if b_k[r, c] == 0.0:
                        continue

                    # Calculate P(x' | x, u_k)
                    P_x_prime_given_x = 0.0
                    prob_staying = 0.0

                    # 1. Intended Movement (left)
                    intended_r, intended_c = get_target_cell(r, c, action)

                    if is_valid(intended_r, intended_c) and not is_obstacle(
                        intended_r, intended_c
                    ):
                        # Move is successful
                        if (r_prime, c_prime) == (intended_r, intended_c):
                            P_x_prime_given_x += P_INTENDED
                    else:
                        # Move is blocked (by wall or obstacle), mass stays at x
                        prob_staying += P_INTENDED

                    # 2. Lateral Movements
                    lateral_cells = get_lateral_cells(r, c, action)

                    for lat_r, lat_c in lateral_cells:
                        if is_valid(lat_r, lat_c) and not is_obstacle(lat_r, lat_c):
                            # Move is successful
                            if (r_prime, c_prime) == (lat_r, lat_c):
                                P_x_prime_given_x += P_LATERAL
                        else:
                            # Move is blocked, mass stays at x
                            prob_staying += P_LATERAL

                    # 3. Mass staying at current state x
                    if (r_prime, c_prime) == (r, c):
                        P_x_prime_given_x += prob_staying

                    # Sum: sum_{x} P(x' | x, u_k) * b_k(x)
                    sum_of_probs += P_x_prime_given_x * b_k[r, c]

            b_bar_kp1[r_prime, c_prime] = sum_of_probs

    return b_bar_kp1


def observation_update(b_bar_kp1, observation):
    """
    Calculates the updated belief state b_{k+1} (observation update).
    b_{k+1}(x') = eta * P(y | x') * b_bar_{k+1}(x')
    """
    y_r, y_c = observation

    # 1. Determine the set of states x' that could generate the observation y
    # P(y | x') = 0.2 if x' is y or a valid, non-obstacle neighbor of y.

    # States that are supported by the observation y=(2, 2):
    # (r, c): self, up, down, left, right
    potential_x_primes = [
        (y_r, y_c),
        (y_r - 1, y_c),
        (y_r + 1, y_c),
        (y_r, y_c - 1),
        (y_r, y_c + 1),
    ]

    # Filter for valid, non-obstacle states x'
    supported_x_primes = set()
    for r_prime, c_prime in potential_x_primes:
        if is_valid(r_prime, c_prime) and not is_obstacle(r_prime, c_prime):
            supported_x_primes.add((r_prime, c_prime))

    # 2. Calculate the normalization constant: eta^{-1} = sum_{x'} P(y | x') * b_bar_{k+1}(x')
    eta_inverse = 0.0

    for r_prime in range(ROWS):
        for c_prime in range(COLS):
            P_y_given_x_prime = 0.0

            if (r_prime, c_prime) in supported_x_primes:
                P_y_given_x_prime = P_OBSERVATION

            # The sum only includes states x' that have a non-zero predicted belief
            eta_inverse += P_y_given_x_prime * b_bar_kp1[r_prime, c_prime]

    if eta_inverse == 0.0:
        print(
            "Warning: Normalization constant is zero. No states support the observation."
        )
        return np.zeros((ROWS, COLS))

    eta = 1.0 / eta_inverse

    # 3. Calculate the final belief b_{k+1}(x')
    belief_kp1 = np.zeros((ROWS, COLS))
    for r_prime in range(ROWS):
        for c_prime in range(COLS):
            P_y_given_x_prime = 0.0
            if (r_prime, c_prime) in supported_x_primes:
                P_y_given_x_prime = P_OBSERVATION

            belief_kp1[r_prime, c_prime] = (
                eta * P_y_given_x_prime * b_bar_kp1[r_prime, c_prime]
            )

    return belief_kp1


# --- 4. Execution ---

# Step 1: Prediction Update
predicted_belief = prediction_update(initial_belief_k, ACTION_UK)

# Step 2: Observation Update
updated_belief = observation_update(predicted_belief, OBSERVATION_Y_KP1)

# Recalculate eta_inverse for the printout
y_r, y_c = OBSERVATION_Y_KP1
potential_x_primes = [
    (y_r, y_c),
    (y_r - 1, y_c),
    (y_r + 1, y_c),
    (y_r, y_c - 1),
    (y_r, y_c + 1),
]
supported_x_primes = set()
for r_prime, c_prime in potential_x_primes:
    if is_valid(r_prime, c_prime) and not is_obstacle(r_prime, c_prime):
        supported_x_primes.add((r_prime, c_prime))

eta_inv = sum(P_OBSERVATION * predicted_belief[r, c] for r, c in supported_x_primes)

# --- 5. Printout ---

print("=" * 50)
print("--- POMDP Belief Update ---")
print("=" * 50)
print(f"Action (u_k): {ACTION_UK}")
print(f"Observation (y_{{k+1}}): {OBSERVATION_Y_KP1} (The orange cell)")
print(f"P(intended) = {P_INTENDED}, P(lateral) = {P_LATERAL}")
print(f"P(observation | x') = {P_OBSERVATION} (if x' is y or neighbor of y)\n")

print("=" * 50)
print("1. Initial Belief State b_k:")
print("=" * 50)
# Print the initial belief, rounded for clean display
print(np.round(initial_belief_k, 5))
print()

print("=" * 50)
print("2. Predicted Belief State b_bar_{k+1} (After movement):")
print("=" * 50)
# Print the predicted belief, rounded for clean display
print(np.round(predicted_belief, 5))

print(f"\nNormalization Constant Denominator (eta_inverse) = {eta_inv:.4f}")
print(f"Supported States (x' with P(y|x')=0.2): {supported_x_primes}\n")

print("=" * 50)
print("3. Final Updated Belief State b_{k+1} (Final Answer):")
print("=" * 50)
# Print the final belief, rounded for clean display
print(np.round(updated_belief, 4))

# Print key states for clarity
print("\nKey State Probabilities (Final Answer):")
key_states = [(2, 1), (2, 2), (3, 2)]
for r, c in key_states:
    print(f"P(State {r}, {c}) = {updated_belief[r, c]:.4f}")

# Verify sum is 1
print(f"\nSum of final belief probabilities: {np.sum(updated_belief):.4f}")
