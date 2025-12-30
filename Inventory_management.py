import numpy as np

# -----------------------
# Parameters
# -----------------------
c_u = 3   # shortage penalty
c_x = 1   # holding cost
c_d = 5   # disposal cost (final period)
cN  = 4   # fixed ordering cost

# Demand distributions
demand_probs = {
    1: np.array([0.2, 0.2, 0.2, 0.4]), 
    2: np.array([0.25, 0.25, 0.25, 0.25]), 
    3: np.array([0.25, 0.25, 0.25, 0.25]), 
    4: np.array([0.1, 0.4, 0.1, 0.4])
}
demands = np.array([0, 1, 2, 3])

K = 4
states = np.array([0, 1, 2, 3])   # inventory states
S_values = np.array([0, 1, 2, 3]) # order-up-to levels

# -----------------------
# Functions
# -----------------------

def immediate_cost(k, x, S, d):
    """Compute immediate cost given stage k, state x, decision S, and demand d."""
    order_cost = cN if S > x else 0
    leftover = max(S - d, 0)
    shortage = max(d - S, 0)
    if k == K:  # final period
        carry_cost = c_d * leftover
    else:
        carry_cost = c_x * leftover
    return order_cost + carry_cost + c_u * shortage, leftover

def expected_cost(k, x, S, V_next, pk):
    """Compute expected total cost of choosing order-up-to level S."""
    total = 0.0
    for d_idx, d in enumerate(demands):
        prob = pk[d_idx]
        immediate, leftover = immediate_cost(k, x, S, d)
        if leftover < len(states):
            future = V_next[leftover]
        else:
            future = 1e9  # penalty if leftover outside state space
        total += prob * (immediate + future)
    return total

def backward_induction():
    """Run dynamic programming backward from K to 1."""
    V = np.zeros((K+2, len(states)))   # V[k, x]
    U = np.zeros((K+1, len(states)), dtype=int) # policy
    for k in range(K, 0, -1):
        pk = demand_probs[k]
        for i, x in enumerate(states):
            best_cost = 1e9
            best_S = x
            for S in S_values:
                if S < x:  # cannot reduce inventory
                    continue
                cost = expected_cost(k, x, S, V[k+1], pk)
                if cost < best_cost:
                    best_cost = cost
                    best_S = S
            V[k, i] = best_cost
            U[k, i] = best_S
    return V, U

def print_results(V, U):
    """Pretty-print the value function and policy tables."""
    print("Value function V_k(x):")
    for i, x in enumerate(states):
        row = [f"{V[k, i]:.2f}" for k in range(1, K+1)]
        print(f"x={x}: ", row)

    print("\nOptimal policy u_k(x):")
    for i, x in enumerate(states):
        row = [str(U[k, i]) for k in range(1, K+1)]
        print(f"x={x}: ", row)

# -----------------------
# Main program
# -----------------------
def main():
    V, U = backward_induction()
    print_results(V, U)


if __name__ == "__main__":
    main()
