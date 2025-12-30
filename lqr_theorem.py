import numpy as np

# Parameters
g, l, m = 9.8, 1.0, 0.3
A = np.array([[0.0, 1.0], [g/l, 0.0]])
B = np.array([[0.0], [1.0/(m*l**2)]])
Q = np.array([[1.0, 0.0], [0.0, 0.0]])
R = np.array([[3.0]])
N = 9  
x0 = np.array([[1.0], [2.0]])

# Backward Riccati recursion
P = [None] * (N + 1)
P[N] = np.zeros((2, 2))
K = [None] * N

for k in range(N - 1, -1, -1):
    Pkp1 = P[k + 1]
    S = R + B.T @ Pkp1 @ B
    S_inv = np.linalg.inv(S)
    K[k] = S_inv @ (B.T @ Pkp1 @ A)
    P[k] = Q + A.T @ Pkp1 @ A - A.T @ Pkp1 @ B @ S_inv @ B.T @ Pkp1 @ A

# Forward simulation with optimal control
x = x0.copy()
u_seq = []
J = 0.0
for k in range(N):
    u = -K[k] @ x           
    u_scalar = u.item()     
    u_seq.append(u_scalar)
    J += (x.T @ Q @ x).item() + (u.T @ R @ u).item()
    x = A @ x + B * u_scalar

print("Optimal input sequence u0,...,u8:")
for i, ui in enumerate(u_seq):
    print(f"u{i} = {ui:.9f}")

print("\nOptimal cost J* =", J)

# Compare with constant input -1
x = x0.copy()
J_const = 0.0
for k in range(N):
    u = -1.0
    J_const += (x.T @ Q @ x).item() + (R * u**2).item()
    x = A @ x + B * u
print("\nCost with constant input u=-1:", J_const)

# Compare with random input (example normal distribution)
trials = 100
costs = []
for t in range(trials):
    x = x0.copy()
    J_rand = 0.0
    for k in range(N):
        u = np.random.randn()  
        J_rand += (x.T @ Q @ x).item() + (R * u**2).item()
        x = A @ x + B * u
    costs.append(J_rand)

print("\nRandom input cost statistics:")
print("Mean =", np.mean(costs), "Min =", np.min(costs), "Max =", np.max(costs))