import numpy as np

# Define the system matrices and initial conditions
A = np.array([[1, 2, 0], [-4, 1, 0], [0, -1, 3]])
B = np.array([[1, 2], [0, -1], [-1, 0]])
Q = np.array([[5, -4, 0], [-4, 16, 0], [0, 0, 0]])
R = np.array([[1, 0], [0, 3]])
x0 = np.array([[-13], [25], [20]])
N = 4

# Function to perform one step of the Discrete-time Riccati Equation (DARE)
def dare_step(A, B, Q, R, P_next):
    # R + B^T * P_{k+1} * B
    R_plus_BT_Pnext_B = R + B.T @ P_next @ B
    M_next = np.linalg.inv(R_plus_BT_Pnext_B)

    # B^T * P_{k+1} * A
    BT_Pnext_A = B.T @ P_next @ A

    # A^T * P_{k+1} * A
    AT_Pnext_A = A.T @ P_next @ A

    # Subtraction term: A^T * P_{k+1} * B * M_{k+1} * B^T * P_{k+1} * A
    subtraction_term = A.T @ P_next @ B @ M_next @ BT_Pnext_A

    # P_k = A^T * P_{k+1} * A - subtraction_term + Q
    P_k = AT_Pnext_A - subtraction_term + Q

    return P_k

# 1. Initialize P_4 and iterate backward to find P_1
P_matrices = {N: Q}
for k in range(N - 1, 0, -1):
    P_matrices[k] = dare_step(A, B, Q, R, P_matrices[k + 1])

P1 = P_matrices[1]

# 2. Calculate optimal gain K_0
P_next = P1
R_plus_BT_Pnext_B = R + B.T @ P_next @ B
M_next = np.linalg.inv(R_plus_BT_Pnext_B)
BT_Pnext_A = B.T @ P_next @ A
K0 = M_next @ BT_Pnext_A

# 3. Calculate the state x_1
u0 = -K0 @ x0
x1 = A @ x0 + B @ u0

# 4. Calculate V_1(x_1)
V1_x1 = x1.T @ P1 @ x1
# Extract the scalar value for V1_x1
V1_x1_scalar = V1_x1[0, 0]

# --- PRINT TO DISPLAY RESULTS ---

print("--- LQR Results ---")
print(f"Optimal Riccati Matrix P1 (k=1):\n{P1.round(4)}")
print("-" * 25)
print(f"Optimal Gain K0 (k=0):\n{K0.round(4)}")
print("-" * 25)
print(f"Optimal Input u0:\n{u0.round(4)}")
print("-" * 25)
print(f"State x1:\n{x1.round(4)}")
print("-" * 25)
print(f"Cost-to-go V1(x1) = x1' * P1 * x1:\n{V1_x1_scalar:.4f}")