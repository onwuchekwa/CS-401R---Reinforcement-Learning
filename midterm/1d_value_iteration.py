import numpy as np

# ---------- CONFIGURATION ----------
states = ["A", "B", "C", "D"]
gamma = 0.6
epsilon = 1e-6

# Time-invariant costs
base_cost = {"A": 0, "B": 1, "C": 2, "D": 0}

# Actions (outgoing edges)
actions = {"A": ["B", "C"], "B": ["B", "D"], "C": ["B", "D"], "D": ["D", "A"]}

# Additional cost if we stay in the same state
stay_cost = 1

# ---------- VALUE ITERATION ----------
V = {s: 0.0 for s in states}  # initial guess
pi = {s: None for s in states}  # optimal policy
iterations = 0

while True:
    delta = 0
    V_new = V.copy()
    for s in states:
        min_val = float("inf")
        best_a = None
        for a in actions[s]:
            cost = base_cost[s] + (stay_cost if a == s else 0)
            val = cost + gamma * V[a]
            if val < min_val:
                min_val = val
                best_a = a
        V_new[s] = min_val
        pi[s] = best_a
        delta = max(delta, abs(V_new[s] - V[s]))
    V = V_new
    iterations += 1
    if delta < epsilon:
        break

# ---------- DISPLAY RESULTS ----------
print("Optimal Values V*:")
for s in states:
    print(f"V[{s}] = {V[s]:.6f}")

print("\nOptimal Policy π*:")
for s in states:
    print(f"π[{s}] = {pi[s]}")

print(f"\nNumber of iterations for convergence: {iterations}")
