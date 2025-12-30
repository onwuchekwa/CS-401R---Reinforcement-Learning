import numpy as np


class OptimalStopping:
    """
    Optimal Stopping Problem - implementation of the lecture example
    """

    def __init__(self, N=10, r=0.1, distribution_range=(0, 100)):
        self.N = N
        self.r = r
        self.a, self.b = distribution_range
        self.T = self.b - self.a

        # Precompute expected value functions
        self.EV = self._compute_expected_values()

        # Precompute thresholds
        self.thresholds = self._compute_thresholds()

    def _compute_expected_values(self):
        """
        Compute E[V_k(x_k)] using the backward recursion
        """
        EV = np.zeros(self.N + 1)

        # Terminal condition: E[V_N] = E[W] = 50
        EV[self.N] = (self.a + self.b) / 2

        # Backward recursion using formula
        for k in range(self.N - 1, -1, -1):
            # This is the key formula:
            # E[V_k] = (E[V_{k+1}]^2) / (200 * (1+r)^{N-k}) + 50 * (1+r)^{N-k}
            discount_factor = (1 + self.r) ** (self.N - k)
            term1 = (EV[k + 1] ** 2) / (200 * discount_factor)
            term2 = 50 * discount_factor
            EV[k] = term1 + term2

        return EV

    def _compute_thresholds(self):
        """
        Compute optimal thresholds: threshold_k = E[V_{k+1}] / (1 + r)^{N-k}
        """
        thresholds = np.zeros(self.N)
        for k in range(self.N):
            discount_factor = (1 + self.r) ** (self.N - k)
            thresholds[k] = self.EV[k + 1] / discount_factor
        return thresholds

    def create_table(self, offers):
        """
        The key insight: x_k represents the offer received at time k-1
        and we're evaluating whether to accept at time k
        """
        table = []
        sold_time = None

        for k in range(self.N + 1):
            row = {
                "k": k,
                "E_V_k_plus_1": self.EV[k + 1] if k < self.N else None,
                "x_k": None,
                "discounted_value": None,
            }

            if sold_time is not None:
                # Asset already sold
                row["x_k"] = "sold"
                row["discounted_value"] = ""
            else:
                # x_k is the offer from previous time period (w_{k-1})
                if k == 0:
                    # At time 0, no previous offer yet
                    row["x_k"] = None
                    row["discounted_value"] = None
                elif k - 1 < len(offers):
                    # x_k is the offer we received at time k-1
                    previous_offer = offers[k - 1]
                    row["x_k"] = previous_offer

                    # Calculate discounted value if we accepted this offer
                    discount_factor = (1 + self.r) ** (self.N - k)
                    row["discounted_value"] = previous_offer * discount_factor

                    # Check if we SHOULD HAVE accepted at previous time
                    # The decision at time k-1 is based on threshold at time k-1
                    if k - 1 < len(offers):
                        threshold = self.thresholds[k - 1]
                        if previous_offer >= threshold:
                            sold_time = k - 1

                # Special case: if we reach the end without selling
                if k == self.N and sold_time is None:
                    row["x_k"] = "must sell"
                    row["discounted_value"] = ""

            table.append(row)

        return table


def main():
    # Initialization
    problem = OptimalStopping(N=10, r=0.1, distribution_range=(0, 100))

    print("Computed Expected Values (for verification):")
    print("-" * 40)
    print(f"{'k':<3} {'E[V_k]':<12} {'Threshold':<12}")
    print("-" * 40)
    for k in range(problem.N + 1):
        if k < problem.N:
            print(f"{k:<3} {problem.EV[k]:<12.2f} {problem.thresholds[k]:<12.2f}")
        else:
            print(f"{k:<3} {problem.EV[k]:<12.2f} {'-':<12}")
    print()

    # Use offers from the question that produce the shown table
    # The offers are: 45.33, 59.93, 16.34, 65.72
    # And the asset gets sold at time 4
    offers = [45.33, 59.93, 16.34, 65.72]

    print("Optimal Stopping Results")
    print("=" * 65)
    print(f"{'k':<4} {'E[V_{k+1}(x_{k+1})]':<20} {'x_k':<10} {'(1 + r)^{N-k} x_k':<20}")
    print("-" * 65)

    table = problem.create_table(offers)

    for row in table:
        k = row["k"]

        # E[V_{k+1}] column
        ev_str = f"{row['E_V_k_plus_1']:.2f}" if row["E_V_k_plus_1"] is not None else ""

        # x_k column
        if row["x_k"] == "sold":
            xk_str = "sold"
        elif row["x_k"] == "must sell":
            xk_str = "must sell"
        elif row["x_k"] is not None:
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

        print(f"{k:<4} {ev_str:<20} {xk_str:<10} {discount_str:<20}")

    print()

    # Explain the decision process
    print("Decision Process Explanation:")
    print("-" * 40)
    for k in range(len(offers)):
        offer = offers[k]
        threshold = problem.thresholds[k]
        decision = "ACCEPT" if offer >= threshold else "REJECT"
        print(
            f"Time {k}: Offer = {offer:.2f}, Threshold = {threshold:.2f} → {decision}"
        )

    print("\nThe asset is sold at time 4 because:")
    print(
        f"Offer at time 3 (65.72) ≥ Threshold at time 3 ({problem.thresholds[3]:.2f})"
    )


if __name__ == "__main__":
    main()
