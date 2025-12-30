import numpy as np


def calculate_steady_state(
    A: np.ndarray, v_initial: np.ndarray, num_steps: int = 100, round_decimals: int = 4
) -> np.ndarray:
    """
    Calculates the approximated steady-state vector (v*) of a Markov chain
    using the iterative process: v(k+1) = A * v(k).

    The function is 'shape-agnostic' and works for any N x N transition matrix A.

    Args:
        A (np.ndarray): The N x N column-stochastic transition matrix, where
                        A[j, i] is the probability of moving FROM state i TO state j.
        v_initial (np.ndarray): The N-element initial probability distribution vector (v0).
        num_steps (int, optional): The number of iterations to run for convergence. Defaults to 100.
        round_decimals (int, optional): The number of decimal places to round the final result. Defaults to 4.

    Returns:
        np.ndarray: The approximated steady-state vector (v*).

    Raises:
        ValueError: If the matrix A is not square or its dimensions do not match v_initial.
    """
    # Robustness Check: Ensure A is square and matches the vector size
    N = A.shape[0]
    if A.shape != (N, N) or v_initial.shape != (N,):
        raise ValueError(
            "Matrix A must be square and its dimensions must match v_initial size."
        )

    v_k = v_initial.copy()  # Use a copy to avoid modifying the original v_initial

    # Implement the iterative process v(k+1) = A * v(k)
    for _ in range(num_steps):
        v_k = A @ v_k

    # Return the rounded result
    v_star = np.round(v_k, round_decimals)
    return v_star


# ----------------- Example Usage -----------------

# 1. Original 3x3 Example (Sunny, Cloudy, Rainy)
print("--- 1. Original 3x3 Markov Chain Example ---")
A_3x3 = np.array(
    [
        [0.6, 0.4, 0.2],
        [0.3, 0.4, 0.5],
        [0.1, 0.2, 0.3],
    ]
)
v0_3x3 = np.array([1.0, 0.0, 0.0])  # Start in State 1 (Sunny)

v_star_3x3 = calculate_steady_state(A_3x3, v0_3x3, num_steps=100)

print("Transition Matrix A (3x3):\n", A_3x3)
print("\nSteady State Vector v*:\n", v_star_3x3)
print("Sum (Should be ~1.0):", sum(v_star_3x3))


print("\n" + "=" * 50 + "\n")

# 2. Reusable 4x4 Example
print("--- 2. Reusable 4x4 Markov Chain Example ---")
A_4x4 = np.array(
    [
        [0.5, 0.1, 0.1, 0.3],
        [0.3, 0.6, 0.1, 0.1],
        [0.1, 0.2, 0.7, 0.1],
        [0.1, 0.1, 0.1, 0.5],
    ]
)
v0_4x4 = np.array([0.25, 0.25, 0.25, 0.25])  # Uniform initial distribution

v_star_4x4 = calculate_steady_state(A_4x4, v0_4x4, num_steps=200, round_decimals=5)

print("Transition Matrix A (4x4):\n", A_4x4)
print("\nSteady State Vector v*:\n", v_star_4x4)
print("Sum (Should be ~1.0):", sum(v_star_4x4))
