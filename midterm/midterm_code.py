# ---------- QUESTION 1A - C ----------
import numpy as np

# ---------- CONFIGURATION ----------
states = ["A", "B", "C", "D"]
N = 4  # finite horizon (k = 0..4)

# Cost for each state and time step (from problem statement)
cost = {
    "A": [1, 2, 3, 4, 0],
    "B": [4, 3, 2, 1, 5],
    "C": [2, 1, 2, 1, 5],
    "D": [0, 5, 0, 5, 0],
}

# Deterministic action graph: each state has exactly 2 outgoing edges
actions = {"A": ["B", "C"], "B": ["B", "D"], "C": ["B", "D"], "D": ["D", "A"]}

# Transition matrix for steady-state illustration (part c)
# Columns = from state, Rows = to state
A = np.array(
    [
        [0.0, 0.0, 0.0, 0.5],  # To A
        [0.7, 0.2, 0.9, 0.0],  # To B
        [0.3, 0.0, 0.0, 0.0],  # To C
        [0.0, 0.8, 0.1, 0.5],  # To D
    ]
)

# ---------- SOLVERS ----------


def solve_deterministic(actions):
    """
    Solve finite-horizon deterministic cost problem (Problem a).
    """
    V = {s: [0] * (N + 1) for s in states}  # cost-to-go table
    U = {s: [None] * (N + 1) for s in states}  # optimal action table

    # Set terminal costs
    for s in states:
        V[s][N] = cost[s][N]

    # Backward induction
    for k in range(N - 1, -1, -1):
        for s in states:
            best = float("inf")
            best_a = None
            for a in actions[s]:
                val = cost[s][k] + V[a][k + 1]
                if val < best:
                    best = val
                    best_a = a
            V[s][k] = best
            U[s][k] = best_a
    return V, U


def solve_noisy(actions, p_correct=0.75, p_wrong=0.25):
    """
    Solve finite-horizon cost problem with noise (Problem c).
    Each state has exactly 2 outgoing edges.
    """
    V = {s: [0] * (N + 1) for s in states}
    U = {s: [None] * (N + 1) for s in states}

    # Set terminal costs
    for s in states:
        V[s][N] = cost[s][N]

    # Backward induction with expected cost under noisy transitions
    for k in range(N - 1, -1, -1):
        for s in states:
            best = float("inf")
            best_a = None
            for a in actions[s]:
                # Identify the other outgoing state
                other = [x for x in actions[s] if x != a][0]
                # Expected future cost
                expected_future = p_correct * V[a][k + 1] + p_wrong * V[other][k + 1]
                val = cost[s][k] + expected_future
                if val < best:
                    best = val
                    best_a = a
            V[s][k] = round(best, 6)
            U[s][k] = best_a
    return V, U


# ---------- DISPLAY FUNCTIONS ----------


def print_tables(V, U, title):
    """
    Print cost-to-go table and optimal policy table.
    """
    print(f"\n{title}\n")
    hdr = "State | " + " | ".join([f"k={i}" for i in range(N + 1)])
    print(hdr)
    print("-" * len(hdr))

    # Print V_k table
    for s in states:
        row = " | ".join(f"{V[s][k]:>6}" for k in range(N + 1))
        print(f"{s:>5} | {row}")

    # Print u_k table
    print("\nOptimal Policy u_k(s):")
    print(hdr)
    print("-" * len(hdr))
    for s in states:
        row = " | ".join(
            f"{U[s][k] if U[s][k] is not None else '-':>6}" for k in range(N + 1)
        )
        print(f"{s:>5} | {row}")


def compute_steady_state(A, v0, steps=100):
    """
    Compute approximate steady-state distribution for given A and initial vector v0.
    """
    v = v0.copy()
    for _ in range(steps):
        v = A @ v
    return np.round(v, 4)


# ---------- MAIN ----------

# Steady-state illustration (Problem b/c)
v_uniform = np.array([0.25, 0.25, 0.25, 0.25])
v_start_A = np.array([1.0, 0.0, 0.0, 0.0])

v_star_uniform = compute_steady_state(A, v_uniform)
v_star_A = compute_steady_state(A, v_start_A)

print("\nTransition Matrix A used:")
for row in A:
    print("[" + " ".join(f"{x:.1f}" for x in row) + "]")

print("\nSteady State (Equal Distribution Start) Vector v*:")
print(v_star_uniform)

print("\nSteady State (Start in State A) Vector v*:")
print(v_star_A)

# Solve deterministic and noisy problems
V_det, U_det = solve_deterministic(actions)
V_noisy, U_noisy = solve_noisy(actions, p_correct=0.75, p_wrong=0.25)

# Display results
print_tables(V_det, U_det, "Deterministic transitions (Problem a)")
print_tables(V_noisy, U_noisy, "Noisy transitions (Problem c, p_correct=0.75)")

# ---------- EXPLANATION ----------
print("\nExplanation:")
print(
    "1. V_k values are higher under noise due to the 0.25 probability of ending in the other outgoing state."
)
print(
    "2. The optimal policy u_k(s) remains the same because, for each state, the cheaper action remains optimal even after accounting for the noise."
)


# ---------- QUESTION 1D ----------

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


# ---------- QUESTION 1E ----------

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


# ---------- QUESTION 1F ----------


# -------------------------------
# POMDP Belief Update for 4-State Problem
# -------------------------------
class SimplePOMDPSolver:
    def __init__(
        self, actions, p_correct=0.75, p_wrong=0.25, obs_true=0.5, obs_neighbor=0.25
    ):
        """
        actions: dict of outgoing neighbors per state
        """
        self.actions = actions
        self.p_correct = p_correct
        self.p_wrong = p_wrong
        self.obs_true = obs_true
        self.obs_neighbor = obs_neighbor
        self.states = list(actions.keys())

    def get_transition_probabilities(self, state, action):
        """Return {next_state: probability}"""
        other = [s for s in self.actions[state] if s != action][0]
        return {action: self.p_correct, other: self.p_wrong}

    def get_observation_probability(self, true_state, observation):
        neighbors = self.actions[true_state]
        if observation == true_state:
            return self.obs_true
        elif observation in neighbors:
            return self.obs_neighbor
        else:
            return 0.0

    def update_belief(self, prev_belief, chosen_actions, observation):
        """Bayes update"""
        new_belief = {}
        for x in self.states:
            prior_sum = 0.0
            for x_prev, p_prev in prev_belief.items():
                trans_probs = self.get_transition_probabilities(
                    x_prev, chosen_actions[x_prev]
                )
                if x in trans_probs:
                    prior_sum += p_prev * trans_probs[x]
            likelihood = self.get_observation_probability(x, observation)
            new_belief[x] = prior_sum * likelihood

        # normalize
        Z = sum(new_belief.values())
        if Z > 0:
            for x in new_belief:
                new_belief[x] /= Z
        return new_belief


# -------------------------------
# Usage
# -------------------------------
if __name__ == "__main__":
    actions = {"A": ["B", "C"], "B": ["B", "D"], "C": ["B", "D"], "D": ["D", "A"]}
    solver = SimplePOMDPSolver(actions)

    # Current belief
    prev_belief = {"A": 0.4, "B": 0.1, "C": 0.5, "D": 0.0}

    # Alphabetically first action from each state
    chosen_actions = {s: sorted(actions[s])[0] for s in actions}  # "first" action

    # Observation
    observation = "C"

    # Update belief
    new_belief = solver.update_belief(prev_belief, chosen_actions, observation)

    print("Updated Belief State p_{k+1}:")
    for s in sorted(new_belief):
        print(f"{s}: {new_belief[s]:.4f}")
    print("Sum of beliefs:", sum(new_belief.values()))


# ---------- QUESTION 2A - B ----------

import numpy as np


class OptimalStopping:
    def __init__(self, N=10, r=0.1, W_max=50, pdf_scale=1250):
        self.N = N
        self.r = r
        self.a = 0
        self.b = W_max
        self.pdf_scale = pdf_scale

        # Compute E[V_k] and thresholds
        self.EV = self._compute_expected_values()
        self.thresholds = self._compute_thresholds()

    def _expected_max(self, c):
        """Compute E[max(W,c)] for triangular PDF p(w)=w/pdf_scale"""
        if c <= self.a:
            return (self.b**3 - self.a**3) / (3 * self.pdf_scale)
        elif c >= self.b:
            return c
        else:
            integral_0_c = c * (c**2 / (2 * self.pdf_scale))
            integral_c_b = (self.b**3 - c**3) / (3 * self.pdf_scale)
            return integral_0_c + integral_c_b

    def _compute_expected_values(self):
        EV = np.zeros(self.N + 1)
        EV[self.N] = (self.b**3 - self.a**3) / (3 * self.pdf_scale)
        for k in range(self.N - 1, -1, -1):
            c = EV[k + 1] / (1 + self.r)
            EV[k] = (1 + self.r) * self._expected_max(c)
        return EV

    def _compute_thresholds(self):
        thresholds = np.zeros(self.N)
        for k in range(self.N):
            thresholds[k] = self.EV[k + 1] / (1 + self.r)
        return thresholds

    def generate_policy_table(self, offers):
        table = []
        sell_time = None
        accepted_offer = None

        for k in range(self.N):
            threshold = self.thresholds[k]
            decision = "REJECT"
            discounted_value = ""

            if offers[k] >= threshold and sell_time is None:
                decision = "ACCEPT"
                sell_time = k
                accepted_offer = offers[k]
                discounted_value = accepted_offer * (1 + self.r) ** (self.N - k)

            table.append(
                {
                    "k": k,
                    "E_V_k": self.EV[k],
                    "threshold": threshold,
                    "w_k": offers[k],
                    "decision": decision,
                    "discounted_value": discounted_value,
                }
            )

        # Add the final step k = N
        table.append(
            {
                "k": self.N,
                "E_V_k": self.EV[self.N],
                "threshold": "",
                "w_k": "",
                "decision": "" if sell_time is not None else "ACCEPT",
                "discounted_value": "" if sell_time is not None else "",
            }
        )

        # If no offer was accepted, set sell_time to last step
        if sell_time is None:
            sell_time = self.N

        return table, sell_time, accepted_offer


def main():
    N = 10
    r = 0.1
    W_max = 50
    offers = [10.33, 7.25, 17.15, 5.12, 33.21, 8.56, 43.32, 31.44, 22.90, 50]

    problem = OptimalStopping(N=N, r=r, W_max=W_max)
    table, sell_time, accepted_offer = problem.generate_policy_table(offers)

    # Print full table
    print(
        f"{'k':<3} {'E[V_k]':<10} {'Threshold':<10} {'w_k':<8} {'Decision':<8} {'(1+r)^(N-k)*x_k':<20}"
    )
    print("-" * 75)
    for row in table:
        discounted = (
            f"{row['discounted_value']:.2f}" if row["discounted_value"] != "" else ""
        )
        threshold_display = f"{row['threshold']:.2f}" if row["threshold"] != "" else ""
        w_k_display = f"{row['w_k']:.2f}" if row["w_k"] != "" else ""
        print(
            f"{row['k']:<3} {row['E_V_k']:<10.2f} {threshold_display:<10} {w_k_display:<8} {row['decision']:<8} {discounted:<20}"
        )

    if accepted_offer is not None:
        print(
            f"\nOptimal policy chooses to sell at time k={sell_time}, accepting w_{sell_time} = {accepted_offer:.2f}"
        )
    else:
        print(f"\nNo offer was accepted before the last step k={sell_time}")


if __name__ == "__main__":
    main()


# ---------- QUESTION 3A - B ----------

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
