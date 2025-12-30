import numpy as np

# ---------- CONFIGURATION ----------
states = ["A", "B", "C", "D"]
N = 4  # finite horizon (k = 0..4)

# Cost for each state and time step (from problem statement)
cost = {
    "A": [1, 2, 3, 4, 0],
    "B": [4, 3, 2, 1, 5],
    "C": [2, 1, 2, 1, 5],
    "D": [0, 5, 0, 5, 0],
}

# Deterministic action graph: each state has exactly 2 outgoing edges
actions = {"A": ["B", "C"], "B": ["B", "D"], "C": ["B", "D"], "D": ["D", "A"]}

# Transition matrix for steady-state illustration (part c)
# Columns = from state, Rows = to state
A = np.array(
    [
        [0.0, 0.0, 0.0, 0.5],  # To A
        [0.7, 0.2, 0.9, 0.0],  # To B
        [0.3, 0.0, 0.0, 0.0],  # To C
        [0.0, 0.8, 0.1, 0.5],  # To D
    ]
)

# ---------- SOLVERS ----------


def solve_deterministic(actions):
    """
    Solve finite-horizon deterministic cost problem (Problem a).
    """
    V = {s: [0] * (N + 1) for s in states}  # cost-to-go table
    U = {s: [None] * (N + 1) for s in states}  # optimal action table

    # Set terminal costs
    for s in states:
        V[s][N] = cost[s][N]

    # Backward induction
    for k in range(N - 1, -1, -1):
        for s in states:
            best = float("inf")
            best_a = None
            for a in actions[s]:
                val = cost[s][k] + V[a][k + 1]
                if val < best:
                    best = val
                    best_a = a
            V[s][k] = best
            U[s][k] = best_a
    return V, U


def solve_noisy(actions, p_correct=0.75, p_wrong=0.25):
    """
    Solve finite-horizon cost problem with noise (Problem c).
    Each state has exactly 2 outgoing edges.
    """
    V = {s: [0] * (N + 1) for s in states}
    U = {s: [None] * (N + 1) for s in states}

    # Set terminal costs
    for s in states:
        V[s][N] = cost[s][N]

    # Backward induction with expected cost under noisy transitions
    for k in range(N - 1, -1, -1):
        for s in states:
            best = float("inf")
            best_a = None
            for a in actions[s]:
                # Identify the other outgoing state
                other = [x for x in actions[s] if x != a][0]
                # Expected future cost
                expected_future = p_correct * V[a][k + 1] + p_wrong * V[other][k + 1]
                val = cost[s][k] + expected_future
                if val < best:
                    best = val
                    best_a = a
            V[s][k] = round(best, 6)
            U[s][k] = best_a
    return V, U


# ---------- DISPLAY FUNCTIONS ----------


def print_tables(V, U, title):
    """
    Print cost-to-go table and optimal policy table.
    """
    print(f"\n{title}\n")
    hdr = "State | " + " | ".join([f"k={i}" for i in range(N + 1)])
    print(hdr)
    print("-" * len(hdr))

    # Print V_k table
    for s in states:
        row = " | ".join(f"{V[s][k]:>6}" for k in range(N + 1))
        print(f"{s:>5} | {row}")

    # Print u_k table
    print("\nOptimal Policy u_k(s):")
    print(hdr)
    print("-" * len(hdr))
    for s in states:
        row = " | ".join(
            f"{U[s][k] if U[s][k] is not None else '-':>6}" for k in range(N + 1)
        )
        print(f"{s:>5} | {row}")


def compute_steady_state(A, v0, steps=100):
    """
    Compute approximate steady-state distribution for given A and initial vector v0.
    """
    v = v0.copy()
    for _ in range(steps):
        v = A @ v
    return np.round(v, 4)


# ---------- MAIN ----------

# Steady-state illustration (Problem b/c)
v_uniform = np.array([0.25, 0.25, 0.25, 0.25])
v_start_A = np.array([1.0, 0.0, 0.0, 0.0])

v_star_uniform = compute_steady_state(A, v_uniform)
v_star_A = compute_steady_state(A, v_start_A)

print("\nTransition Matrix A used:")
for row in A:
    print("[" + " ".join(f"{x:.1f}" for x in row) + "]")

print("\nSteady State (Equal Distribution Start) Vector v*:")
print(v_star_uniform)

print("\nSteady State (Start in State A) Vector v*:")
print(v_star_A)

# Solve deterministic and noisy problems
V_det, U_det = solve_deterministic(actions)
V_noisy, U_noisy = solve_noisy(actions, p_correct=0.75, p_wrong=0.25)

# Display results
print_tables(V_det, U_det, "Deterministic transitions (Problem a)")
print_tables(V_noisy, U_noisy, "Noisy transitions (Problem c, p_correct=0.75)")