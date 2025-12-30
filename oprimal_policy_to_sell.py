import numpy as np

# -----------------------------
# Parameters
# -----------------------------
N = 7
r = 0.15
w_observed = [17.44, 18.94, 13.54, 9.20, 20.60, 12.13, 27.32, 25.64]
num_samples = 10000
W_min, W_max = 0, 30

# -----------------------------
# Monte Carlo samples for expectation
# -----------------------------
W_samples = np.random.uniform(W_min, W_max, (num_samples, N+1))

# -----------------------------
# Compute EV_k(x_k) for all stages
# -----------------------------
EV = np.zeros(N+1)
EV[N] = np.mean(W_samples[:, N])  # terminal value

# Backward induction
for k in range(N-1, -1, -1):
    sell_value = ((1+r)**(N-k)) * W_samples[:, k]
    continue_value = EV[k+1]
    EV[k] = np.mean(np.maximum(sell_value, continue_value))

# Print EV_k(x_k) table
print("EV_k(x_k) (Expected Value Function):")
print("Stage k\tEV_k(x_k)")
for k in range(N+1):
    print(f"{k}\t{EV[k]:.2f}")

# -----------------------------
# Observed sequence table
# -----------------------------
print("\nObserved Sequence Table:")
print("Stage k\tw_k\tDiscounted Value\tExpected Future Value\tDecision")

for k in range(N+1):
    w_k = w_observed[k]
    discounted = ((1+r)**(N-k)) * w_k
    expected_future = EV[k+1] if k < N else None
    if expected_future is not None:
        decision = "Sell" if discounted >= expected_future else "Continue"
        print(f"{k}\t{w_k:.2f}\t{discounted:.2f}\t\t{expected_future:.2f}\t\t{decision}")
    else:
        # Terminal stage
        print(f"{k}\t{w_k:.2f}\t{discounted:.2f}\t\t—\t\tSell")
