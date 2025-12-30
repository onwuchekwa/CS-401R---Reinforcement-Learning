import numpy as np


def lqr_solver(A, B, Q, R, x0, N):
    """
    Finite-horizon LQR solver
    Returns: P, K, state trajectory x, control sequence u, total cost J, V0
    """
    P = [None] * (N + 1)
    P[N] = Q.copy()
    K = [None] * N

    # Backward Riccati recursion
    for k in reversed(range(N)):
        P_next = P[k + 1]
        S = R + B.T @ P_next @ B
        S_inv = np.linalg.inv(S)
        K[k] = S_inv @ (B.T @ P_next @ A)
        P[k] = Q + A.T @ P_next @ A - A.T @ P_next @ B @ S_inv @ B.T @ P_next @ A

    # Forward simulation
    x = [x0]
    u_seq = []
    J = 0.0
    for k in range(N):
        u_k = -K[k] @ x[k]
        u_seq.append(u_k)
        J += (x[k].T @ Q @ x[k] + u_k.T @ R @ u_k).item()
        x_next = A @ x[k] + B @ u_k
        x.append(x_next)

    V0 = (x0.T @ P[0] @ x0).item()
    return P, K, x, u_seq, J, V0


# ================= Problem 3(a) =================
A1 = np.array([[1, 2, -1], [-4, 1, 2], [-1, -1, 3]])
B1 = np.array([[1, 2], [5, -1], [-1, 3]])
Q1 = np.array([[5, -4, 0], [-4, 16, 8], [0, 8, 5]])
R1 = np.array([[5, 0], [0, 2]])
x0 = np.array([[20], [20], [20]])
N = 7

P1, K1, x1, u1, J1, V0_1 = lqr_solver(A1, B1, Q1, R1, x0, N)

print("=== Problem 3(a): LQR optimal solution ===")
print(f"V0(x0) = {V0_1:.4f}\n")
print(f"{'k':<3} {'x_k':<35} {'u_k':<20}")
print("-" * 60)
for k in range(N):
    x_print = np.round(x1[k].flatten(), 4).tolist()
    u_print = np.round(u1[k].flatten(), 4).tolist()
    print(f"{k:<3} {str(x_print):<35} {str(u_print):<20}")
x_print = np.round(x1[N].flatten(), 4).tolist()
print(f"{N:<3} {str(x_print):<35} {'-':<20}")
print(f"\nTotal optimal cost J* = {J1:.4f}")

# ================= Problem 3(b) =================
A2 = np.array([[1, 0, 0], [-4, 1, 2], [-1, -1, 3]])
B2 = np.array([[0, 0], [5, -1], [-1, 3]])
Q2 = np.array([[5, 0, 0], [0, 0, 0], [0, 0, 0]])
R2 = np.array([[5, 0], [0, 2]])

# Trivial policy u_k = [0,0]^T
x2 = [x0]
u2 = [np.zeros((2, 1)) for _ in range(N)]
for k in range(N):
    x_next = A2 @ x2[k] + B2 @ u2[k]
    x2.append(x_next)

print("\n=== Problem 3(b): Trivial policy ===")
print("Optimal policy is u_k = [0.0, 0.0] for all k\n")
print(f"{'k':<3} {'x_k':<35} {'u_k':<20}")
print("-" * 60)
for k in range(N):
    x_print = np.round(x2[k].flatten(), 4).tolist()
    u_print = np.round(u2[k].flatten(), 4).tolist()
    print(f"{k:<3} {str(x_print):<35} {str(u_print):<20}")
x_print = np.round(x2[N].flatten(), 4).tolist()
print(f"{N:<3} {str(x_print):<35} {[0.0, 0.0]}")
