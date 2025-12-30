import numpy as np

# A is defined such that A[j, i] = p(from x_i, to x_j)
A = np.array(
    [
        [0.0, 0.9, 0.0, 0.0],
        [0.9, 0.0, 0.1, 0.0],
        [0.1, 0.0, 0.9, 0.9],
        [0.0, 0.1, 0.0, 0.1],
    ]
)

# Define an initial state vector v0
v_k = np.array([1.0, 0.0, 0.0, 0.0])

# Implement the iterative process v(k+1) = A * v(k)
num_steps = 100
for _ in range(num_steps):
    v_k = A @ v_k

# Print the final state vector v*
v_star = np.round(v_k, 4)
print("Transition Matrix A used:")
# Round the elements to exactly one decimal place using a format string for printing
A_list = A.tolist()
formatted_matrix = ""
for row in A_list:
    formatted_row = "[" + " ".join([f"{x:.1f}" for x in row]) + "]"
    formatted_matrix += formatted_row + "\n"
print(formatted_matrix.strip())

print("\nSteady State Vector v* (after 100 iterations):")
print(v_star)
