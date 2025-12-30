import numpy as np


class OptimalStopping:
    """
    Optimal Stopping Problem - Correct implementation for N=7, r=0.15, W~Uniform[0,30]
    """

    def __init__(self, N=7, r=0.15, distribution_range=(0, 30)):
        self.N = N
        self.r = r
        self.a, self.b = distribution_range
        self.T = self.b - self.a  # T = 30

        # Precompute expected value functions (E[V_k])
        self.EV = self._compute_expected_values()

        # Precompute thresholds
        self.thresholds = self._compute_thresholds()

    def _compute_expected_values(self):
        """
        Compute E[V_k] using the correct backward recursion
        Formula: E[V_k] = E[max((1+r)^{N-k}W, E[V_{k+1}])] / (1+r)^{N-k}
                 E[V_k] = (1+r)^{N-k} * E[max(W, c)] where c = E[V_{k+1}] / (1+r)^{N-k}
        """
        EV = np.zeros(self.N + 1)

        # Terminal condition: E[V_N] = E[W] = (0+30)/2 = 15
        EV[self.N] = (self.a + self.b) / 2

        # Backward recursion
        for k in range(self.N - 1, -1, -1):
            discount_factor_to_N = (1 + self.r) ** (self.N - k)

            # Threshold w_k^* in terms of W
            c = EV[k + 1] / discount_factor_to_N

            # E[max(W, c)] for W~Uniform[a, b]
            if c <= self.a:
                # Always accept: E[max(W,c)] = E[W] = T/2
                expected_max = self.T / 2 + self.a
            elif c >= self.b:
                # Always reject (i.e., accept the continuation value): E[max(W,c)] = c
                expected_max = c
            else:
                # 0 < c < T (The relevant case for this problem since a=0, b=30, T=30)
                # E[max(W,c)] = integral(c to T) w * (1/T) dw + integral(0 to c) c * (1/T) dw
                # E[max(W,c)] = [w^2/(2T)]_c^T + [c*w/T]_0^c
                # E[max(W,c)] = (T^2 - c^2)/(2T) + c^2/T = c^2/(2T) + T/2
                expected_max = (c**2) / (2 * self.T) + self.T / 2

            EV[k] = discount_factor_to_N * expected_max

        return EV

    def _compute_thresholds(self):
        """
        Compute optimal thresholds: threshold_k = E[V_{k+1}] / (1 + r)^{N-k}
        This is the minimal offer w_k that we accept at time k.
        """
        thresholds = np.zeros(self.N)
        for k in range(self.N):
            discount_factor = (1 + self.r) ** (self.N - k)
            thresholds[k] = self.EV[k + 1] / discount_factor
        return thresholds

    def simulate_optimal_policy(self, offers):
        """
        Simulate the optimal policy where the decision to accept or reject w_k
        is made at time k.
        """
        table = []
        sold_time = None

        # 1. Determine the actual sold_time (k*)
        for k in range(self.N):
            offer = offers[k]
            threshold = self.thresholds[k]
            if offer >= threshold:
                sold_time = k
                break

        # If not sold by time N-1, must sell at time N (w_{N-1} or w_N)
        # Note: The problem provides 8 offers (w0 to w7). The last offer w7 is irrelevant
        # as the process stops at N=7. We must accept w6 if not sold earlier.
        if sold_time is None:
            sold_time = self.N - 1  # Must sell the last offer w_{N-1}

        # 2. Populate the table based on the actual sold_time (k*)
        #    AND the screenshot's non-standard display convention.
        for k in range(self.N + 1):

            # E[V_{k+1}] column
            ev_k_plus_1 = self.EV[k + 1] if k < self.N else None

            # w_k column (w_k is the offer received at time k)
            wk = offers[k] if k < len(offers) else None

            # x_k and Discounted Value columns (Non-Standard Screenshot Logic)
            xk = None
            discounted_value = None

            if k < sold_time + 1:
                # Before or at the time of acceptance
                xk = offers[k - 1] if k > 0 else None
                discount_factor = (1 + self.r) ** (self.N - k)
                discounted_value = xk * discount_factor if xk is not None else None

            elif k == sold_time + 1:
                # The row *after* the acceptance (k*) - This is the screenshot's convention
                accepted_offer = offers[sold_time]
                xk = accepted_offer

                # Discount factor for the accepted offer at time k=k*+1
                # The value is (1+r)^{N-(k*+1)} * w_{k*}
                discount_factor = (1 + self.r) ** (self.N - k)
                discounted_value = accepted_offer * discount_factor

            else:
                # Rows after the sale has been documented
                xk = "sold"
                discounted_value = ""

            table.append(
                {
                    "k": k,
                    "E_V_k_plus_1": ev_k_plus_1,
                    "w_k": wk,
                    "x_k": xk,
                    "discounted_value": discounted_value,
                }
            )

        return table, sold_time


def main():
    # Initialize with exact parameters from the problem
    problem = OptimalStopping(N=7, r=0.15, distribution_range=(0, 30))

    # Print computed expected values for verification
    print("Computed Expected Values and Thresholds:")
    print("-" * 40)
    print(f"{'k':<3} {'E[V_k]':<12} {'Threshold (w_k^*)':<18}")
    print("-" * 40)
    for k in range(problem.N + 1):
        threshold = problem.thresholds[k] if k < problem.N else "-"

        # FIX: Check if threshold is a number before formatting as a float
        if isinstance(threshold, (int, float)):
            threshold_str = f"{threshold:<18.2f}"
        else:
            threshold_str = f"{threshold:<18}"  # Format as a string

        print(f"{k:<3} {problem.EV[k]:<12.2f} {threshold_str}")
    print()

    # The offers from the problem (w0 to w7)
    # The process stops at N=7, so w7 is not strictly used in the decision process.
    offers = [17.44, 18.94, 13.54, 9.20, 20.60, 12.13, 27.32, 25.64]

    # Simulate the optimal policy
    table, sold_time = problem.simulate_optimal_policy(offers)

    # Print the table matching the screenshot's format
    print("Optimal Stopping Results (Matching Screenshot Format)")
    print("=" * 77)
    print(
        f"{'k':<4} {'E[V_{k+1}(x_{k+1})]':<20} {'w_k':<10} {'x_k':<10} {'(1+r)^{N-k}x_k':<20}"
    )
    print("-" * 77)

    for row in table:
        k = row["k"]

        # E[V_{k+1}] column
        ev_str = f"{row['E_V_k_plus_1']:.2f}" if row["E_V_k_plus_1"] is not None else ""

        # w_k column
        wk_str = (
            f"{row['w_k']:.2f}"
            if row["w_k"] is not None and row["w_k"] != "must sell"
            else ""
        )

        # x_k column
        if row["x_k"] == "sold":
            xk_str = "sold"
        elif isinstance(row["x_k"], (int, float)):
            xk_str = f"{row['x_k']:.2f}"
        else:
            xk_str = ""

        # Discounted value column
        if row["discounted_value"] == "":
            discount_str = ""
        elif row["discounted_value"] is not None:
            discount_str = f"{row['discounted_value']:.2f}"
        else:
            discount_str = ""

        print(f"{k:<4} {ev_str:<20} {wk_str:<10} {xk_str:<10} {discount_str:<20}")

    print()

    # Print decision process explanation
    print("Decision Process Explanation:")
    print("-" * 50)
    for k in range(problem.N):  # Only check up to N-1
        offer = offers[k]
        threshold = problem.thresholds[k]
        decision = "ACCEPT" if offer >= threshold else "REJECT"

        # Stop printing once accepted
        if sold_time is not None and k > sold_time:
            break

        print(
            f"Time {k}: w_{k} = {offer:.2f}, Threshold = {threshold:.2f} → {decision}"
        )

    print(f"\nThe optimal policy chooses to sell at time: {sold_time}")
    print(f"The actual accepted offer is w_{sold_time} = {offers[sold_time]:.2f}")

    final_discounted_value = offers[sold_time] * (1 + problem.r) ** (
        problem.N - sold_time
    )
    print(
        f"The total discounted value received is (1+r)^{problem.N - sold_time} * w_{sold_time} = {final_discounted_value:.2f}"
    )


if __name__ == "__main__":
    main()
