import numpy as np

# ---------- CONFIGURATION ----------
states = ["A", "B", "C", "D"]
gamma = 0.6

# Time-invariant costs
base_cost = {"A": 0, "B": 1, "C": 2, "D": 0}

# Actions (outgoing edges)
actions = {"A": ["B", "C"], "B": ["B", "D"], "C": ["B", "D"], "D": ["D", "A"]}

# Additional cost if staying
stay_cost = 1

# ---------- POLICY ITERATION ----------
# 1. Initialize a random policy
pi = {s: actions[s][0] for s in states}  # pick first outgoing action
V = {s: 0.0 for s in states}  # initial value function
policy_stable = False
iterations = 0

while not policy_stable:
    # ----- Policy Evaluation -----
    while True:
        delta = 0
        V_new = V.copy()
        for s in states:
            a = pi[s]
            cost_sa = base_cost[s] + (stay_cost if a == s else 0)
            V_new[s] = cost_sa + gamma * V[a]
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        if delta < 1e-10:  # tight convergence for evaluation
            break

    # ----- Policy Improvement -----
    policy_stable = True
    for s in states:
        min_val = float("inf")
        best_a = None
        for a in actions[s]:
            cost_sa = base_cost[s] + (stay_cost if a == s else 0)
            val = cost_sa + gamma * V[a]
            if val < min_val:
                min_val = val
                best_a = a
        if best_a != pi[s]:
            pi[s] = best_a
            policy_stable = False

    iterations += 1

# ---------- DISPLAY RESULTS ----------
print("Optimal Values V* (Policy Iteration):")
for s in states:
    print(f"V[{s}] = {V[s]:.6f}")

print("\nOptimal Policy π* (Policy Iteration):")
for s in states:
    print(f"π[{s}] = {pi[s]}")

print(f"\nNumber of policy iterations: {iterations}")
