import numpy as np

# --- 1. CONFIGURATION AND INITIAL STATE ---

R_SIZE, C_SIZE = 4, 4   # The grid is 4x4 (not 4x5)
Y_OBS = (2, 2)          # Orange Cell (0-indexed: Row 3, Col 3)
ACTION = 'left'

# Definition of Black/Blocked Cells (0-indexed)
WALLS = {(1, 2), (2, 3)}  # (Row 2, Col 3) and (Row 3, Col 4) are walls

# Initial Prior Belief Grid (p_k(x)) - corrected to sum to 1
P_K = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [0.1, 0.0, 0.0, 0.0],
    [0.1, 0.1, 0.2, 0.0],
    [0.1, 0.2, 0.1, 0.1]
])

# --- Transition Probabilities ---
# Intended = 0.8, Slips Up or Down = 0.1 each
PROBS = {
    'left': {'intended': (0, -1), 'errors': [(-1, 0), (1, 0)], 'prob': 0.8},
    'right': {'intended': (0, 1), 'errors': [(-1, 0), (1, 0)], 'prob': 0.8},
    'up': {'intended': (-1, 0), 'errors': [(0, -1), (0, 1)], 'prob': 0.8},
    'down': {'intended': (1, 0), 'errors': [(0, -1), (0, 1)], 'prob': 0.8}
}

# --- 2. HELPER FUNCTIONS ---

def is_valid(r, c): # r = row, c = column
    return 0 <= r < R_SIZE and 0 <= c < C_SIZE

def is_wall(r, c):  # r = row, c = column
    return (r, c) in WALLS

def get_neighbors(r, c): # r = row, c = column
    """Returns valid 4-connected neighbors (up, down, left, right)."""
    moves = [(-1,0),(1,0),(0,-1),(0,1)]
    return [(r+dr, c+dc) for dr,dc in moves if is_valid(r+dr, c+dc)] # dr = delta row, dc = delta column

# --- 3. TRANSITION MODEL ---

def transition_model(r_prime, c_prime, action):
    """
    Computes transition probabilities P(x | u_k, x').
    """
    T = np.zeros((R_SIZE, C_SIZE))

    # Intended move (0.8)
    dr_i, dc_i = PROBS[action]['intended']
    r_i, c_i = r_prime + dr_i, c_prime + dc_i
    prob_i = PROBS[action]['prob']
    if is_valid(r_i, c_i) and not is_wall(r_i, c_i):
        T[r_i, c_i] += prob_i
    else:
        T[r_prime, c_prime] += prob_i

    # Slips (0.1 each)
    for dr_e, dc_e in PROBS[action]['errors']:
        r_e, c_e = r_prime + dr_e, c_prime + dc_e
        if is_valid(r_e, c_e) and not is_wall(r_e, c_e):
            T[r_e, c_e] += 0.1
        else:
            T[r_prime, c_prime] += 0.1

    return T

# --- 4. SENSOR MODEL ---

def sensor_model(r, c, y_obs):
    """Observation likelihood P(y_obs | x)."""
    y_r, y_c = y_obs
    if (r, c) == (y_r, y_c):  # exact match
        return 0.2
    if (y_r, y_c) in get_neighbors(r, c):  # direct neighbor
        return 0.2
    return 0.0

# --- 5. BELIEF UPDATE FUNCTION ---

def belief_update(p_k, action, y_obs):
    R, C = p_k.shape
    P_pred = np.zeros((R, C))
    for r_prime in range(R):
        for c_prime in range(C):
            if p_k[r_prime, c_prime] > 0:
                P_pred += transition_model(r_prime, c_prime, action) * p_k[r_prime, c_prime]

    tilde_p = np.zeros((R, C))
    for r in range(R):
        for c in range(C):
            tilde_p[r, c] = sensor_model(r, c, y_obs) * P_pred[r, c]

    eta = np.sum(tilde_p)
    p_norm = tilde_p / eta if eta > 0 else np.zeros_like(tilde_p)
    return tilde_p, p_norm, P_pred

# --- 6. DISPLAY UTILITY ---

def print_grid(matrix, title, highlight_cell=None):
    print(f"\n{title}:")
    print("-" * 45)
    for i, row in enumerate(matrix):
        formatted = []
        for j, val in enumerate(row):
            cell = f"{val:.4f}"
            if highlight_cell == (i, j):
                cell = f"\033[1m{cell}\033[0m"
            formatted.append(cell)
        print("Row {:<2}: ".format(i+1) + " | ".join(formatted))

# --- 7. EXECUTION ---

tilde_p, p_norm, p_pred = belief_update(P_K, ACTION, Y_OBS)

print("\n--- POMDP BELIEF UPDATE SOLUTION ---")
print(f"Action: {ACTION.upper()}, Observation: Orange Cell (Row 3, Col 3)")
print_grid(P_K, "0. Initial Prior Belief")
print_grid(p_pred, "1. Predicted Prior Belief", highlight_cell=Y_OBS)
print_grid(tilde_p, "2. Unnormalized Belief", highlight_cell=Y_OBS)
print_grid(p_norm, "3. Normalized Posterior Belief", highlight_cell=Y_OBS)
print(f"\nNormalization constant η = {np.sum(tilde_p):.4f}")
print(f"Posterior at Orange Cell (3,3) = {p_norm[Y_OBS]:.5f}")
