import math

# --- Problem Constants ---
N = 10  # Total number of time steps (k=0 to k=10)
r = 0.1  # Discount rate
E_values = {}  # Dictionary to store E[V_k(x_k)] results

# --- Part (a) Implementation: Calculate E[V_k(x_k)] using Backward Induction ---

# 1. Base Case (k=N)
# At k=N, stopping is mandatory. E[V_N] = E[W].
# E[W] = integral_0^50 (w * (1/1250)w) dw = 100/3
E_values[N] = 100 / 3


def calculate_E_k(k: int, E_k_plus_1: float, N: int, r: float) -> float:
    """
    Calculates E[V_k(x_k)] where E_k_plus_1 = E[V_{k+1}(x_{k+1})].

    Formula:
    E_k = (E_{k+1}^3 / (7500 * D_k^2)) + (100 * D_k / 3)
    where D_k = (1+r)^(N-k)
    """
    if k == N:
        return E_values[N]

    D_k = (1 + r) ** (N - k)

    # Term 1: E_{k+1}^3 / (7500 * D_k^2)
    term1 = (E_k_plus_1**3) / (7500 * (D_k**2))

    # Term 2: 100 * D_k / 3
    term2 = (100 * D_k) / 3

    E_k = term1 + term2
    return E_k


# 2. Backward Iteration: Calculate E[V_k] for k = 9 down to k = 0
for k in range(N - 1, -1, -1):
    E_values[k] = calculate_E_k(k, E_values[k + 1], N, r)

# --- Output for Part (a) ---
print("=" * 60)
print("--- Part (a): Expected Value E[V_k(x_k)] for all k ---")
print("Working Backward Induction Results (Rounded to 4 decimal places):")
print("k | E[V_k(x_k)]")
print("--+--------------")
for k in sorted(E_values.keys()):
    print(f"{k:<1}| {E_values[k]:.4f}")
print("=" * 60)


# --- Part (b) Implementation: Optimal Policy ---


# Optimal stopping rule: stop at time k if w_k >= c_k (Reservation Price)
def calculate_reservation_price(k: int, E_k_plus_1: float, N: int, r: float) -> float:
    """
    Calculates the reservation price c_k at time k.
    Based on the structural interpretation of the problem:
    c_k = E[V_{k+1}(x_{k+1})] / (1+r)^(N-k)
    """
    # This price is only needed for decisions from k=0 to k=N-1
    if k == N:
        return float("inf")

    D_k = (1 + r) ** (N - k)
    c_k = E_k_plus_1 / D_k
    return c_k


# Provided sequence of observations (w_k) for Part (b)
W_observations = {
    0: 10.33,
    1: 7.25,
    2: 17.15,
    3: 5.12,
    4: 33.21,
    5: 8.56,
    6: 43.32,
    7: 31.44,
    8: 22.90,
    9: 50.00,
}

stopping_time = N  # Default to stopping at the final step
stop_reason = "No optimal stop found before k=9; mandatory stop at k=10."

print("\n--- Part (b): Optimal Policy Decision Table ---")
# New Header: k | E[V_k+1] (Continuation Value) | w_k | Threshold c_k | Decision
# E[V_k+1] is the expected value of continuing optimally from the next step (k+1).
print(
    f"{'k':<2} | {'E[V_k+1]':<12} | {'w_k':<6} | {'Threshold c_k':<15} | {'Decision'}"
)
print("-" * 59)

for k in range(N):
    w_k = W_observations[k]

    # E[V_{k+1}] is needed to calculate the reservation price c_k
    E_k_plus_1 = E_values[k + 1]

    # Calculate the reservation price for the current step
    c_k = calculate_reservation_price(k, E_k_plus_1, N, r)

    # Determine decision
    if w_k >= c_k:
        decision = "ACCEPT (Sell)"
        stopping_time = k
        stop_reason = f"Optimal stop: w_{k} ({w_k:.2f}) >= c_{k} ({c_k:.4f})."

    else:
        decision = "REJECT"

    # Print the row
    print(f"{k:<2} | {E_k_plus_1:<12.4f} | {w_k:<6.2f} | {c_k:<15.4f} | {decision}")

    if decision == "ACCEPT (Sell)":
        break

# --- Output for Part (b) ---
print("\n" + "=" * 60)
print(f"The optimal policy chooses to sell at time step k = {stopping_time}")
print(f"Reason: {stop_reason}")
print("=" * 60)
