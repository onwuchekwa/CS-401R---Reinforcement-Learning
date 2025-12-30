import numpy as np
import math


class OptimalStopping:
    """
    Solves the optimal stopping problem using the specific non-linear
    recurrence relation provided in the problem statement images.
    """

    def __init__(self, N=10, r=0.1, W_max=50, pdf_scale=1250):
        self.N = N
        self.r = r
        # The scale for the specific recurrence relation is 7500 * D_k^2 in the denominator,
        # but we don't need the W_max/pdf_scale parameters directly for the EV calculation,
        # only for the base case (E[W] = 100/3)
        self.W_max = W_max
        self.pdf_scale = pdf_scale

        # Compute E[V_k] and thresholds
        self.EV = self._compute_expected_values()
        self.thresholds = self._compute_thresholds()

    def _compute_expected_values(self):
        """
        Computes E[V_k(x_k)] using the specific non-linear recurrence formula
        derived from the problem's Bellman equation and W's distribution.

        Formula: E_k = (E_{k+1}^3 / (7500 * D_k^2)) + (100 * D_k / 3)
        where D_k = (1+r)^(N-k)
        """
        EV = np.zeros(self.N + 1)

        # Base Case (k=N): E[V_N] = E[W] = integral_0^50 (w * (1/1250)w) dw = 100/3
        EV[self.N] = 100 / 3

        for k in range(self.N - 1, -1, -1):
            E_k_plus_1 = EV[k + 1]

            # D_k is the discount factor adjusted for the time remaining
            D_k = (1 + self.r) ** (self.N - k)

            # Term 1: E_{k+1}^3 / (7500 * D_k^2)
            term1 = (E_k_plus_1**3) / (7500 * (D_k**2))

            # Term 2: 100 * D_k / 3
            term2 = (100 * D_k) / 3

            EV[k] = term1 + term2
        return EV

    def _compute_thresholds(self):
        """
        Computes the optimal reservation price c_k at time k.
        The threshold is found by equating the value of stopping and continuing:
        w_k * (1+r)^(N-k) = E[V_{k+1}]  => c_k = E[V_{k+1}] / (1+r)^(N-k)
        """
        thresholds = np.zeros(self.N)
        for k in range(self.N):
            D_k = (1 + self.r) ** (self.N - k)
            # The reservation price is based on the EV of the next step
            thresholds[k] = self.EV[k + 1] / D_k
        return thresholds

    def generate_policy_table(self, offers):
        """
        Generates the decision table based on the optimal policy.
        """
        table = []
        sell_time = None
        accepted_offer = None

        for k in range(self.N):
            threshold = self.thresholds[k]
            decision = "REJECT"
            discounted_value = ""

            # Optimal stopping rule: Stop if the current offer w_k is >= the threshold c_k
            if offers[k] >= threshold and sell_time is None:
                decision = "ACCEPT (Sell)"
                sell_time = k
                accepted_offer = offers[k]

                # Discounted value is w_k * D_k
                discounted_value = accepted_offer * (1 + self.r) ** (self.N - k)

            table.append(
                {
                    "k": k,
                    "E_V_k": self.EV[k],  # Expected value of V_k if we start at k
                    "E_V_k+1": self.EV[
                        k + 1
                    ],  # Expected value of continuing optimally from k+1
                    "threshold": threshold,
                    "w_k": offers[k],
                    "decision": decision,
                    "discounted_value": discounted_value,
                }
            )

            if decision == "ACCEPT (Sell)":
                break

        # If we broke early, we need to fill the rest of the table with empty or 'N/A' decisions
        for k in range(len(table), self.N):
            table.append(
                {
                    "k": k,
                    "E_V_k": self.EV[k],
                    "E_V_k+1": self.EV[k + 1],
                    "threshold": self.thresholds[k],
                    "w_k": offers[k],
                    "decision": "REJECTED (Stopped at k={})".format(sell_time),
                    "discounted_value": "",
                }
            )

        # Add the final step k = N
        table.append(
            {
                "k": self.N,
                "E_V_k": self.EV[self.N],
                "E_V_k+1": None,
                "threshold": 0,  # Trivial threshold
                "w_k": (
                    offers[self.N - 1] if sell_time is None else ""
                ),  # Last offer must be accepted if no stop occurred
                "decision": "STOP (Mandatory)" if sell_time is None else "N/A",
                "discounted_value": (
                    offers[self.N - 1] * (1 + self.r) ** (self.N - (self.N - 1))
                    if sell_time is None
                    else ""
                ),
            }
        )

        # If no offer was accepted (sell_time is None), it means the last offer was accepted
        if sell_time is None:
            sell_time = self.N
            accepted_offer = offers[self.N - 1]

        return table, sell_time, accepted_offer


def main():
    N = 10
    r = 0.1
    W_max = 50
    # Corrected offers list to match the provided sequence (k=0 to k=9)
    offers = [10.33, 7.25, 17.15, 5.12, 33.21, 8.56, 43.32, 31.44, 22.90, 50.00]

    problem = OptimalStopping(N=N, r=r, W_max=W_max)
    table, sell_time, accepted_offer = problem.generate_policy_table(offers)

    # --- Part (a) Results ---
    print("=" * 60)
    print("--- Part (a): Expected Value E[V_k(x_k)] ---")
    print("k | E[V_k(x_k)]")
    print("--+--------------")
    for k in range(N + 1):
        print(f"{k:<1}| {problem.EV[k]:.2f}")
    print("=" * 60)

    # --- Part (b) Results ---
    print("\n--- Part (b): Optimal Policy Decision Table ---")
    print(
        f"{'k':<3} {'E[V_k+1]':<11} {'Threshold c_k':<14} {'w_k':<8} {'Decision':<12} {'Discounted Value':<20}"
    )
    print("-" * 70)

    for row in table:
        # Handle None/Empty values for display
        e_v_k_plus_1_display = (
            f"{row['E_V_k+1']:.2f}" if row["E_V_k+1"] is not None else ""
        )
        threshold_display = (
            f"{row['threshold']:.2f}"
            if row["threshold"] != 0 and row["threshold"] != ""
            else ""
        )
        w_k_display = f"{row['w_k']:.2f}" if row["w_k"] != "" else ""
        discounted = (
            f"{row['discounted_value']:.2f}" if row["discounted_value"] != "" else ""
        )

        if row["k"] < N:
            print(
                f"{row['k']:<3} {e_v_k_plus_1_display:<11} {threshold_display:<14} {w_k_display:<8} {row['decision']:<12} {discounted:<20}"
            )
        else:  # For k=N
            print(
                f"{row['k']:<3} {'N/A':<11} {'N/A':<14} {w_k_display:<8} {row['decision']:<12} {discounted:<20}"
            )

    print("\n" + "=" * 70)
    print(f"The optimal policy chooses to sell at time step k = {sell_time}")
    print(f"Accepted Offer w_{sell_time} = {accepted_offer:.2f}")

    # Calculate and display the final discounted value from the accepted offer
    if sell_time < N:
        final_discounted_value = accepted_offer * (1 + r) ** (N - sell_time)
        print(
            f"Final Discounted Value (V_{sell_time}(x_{sell_time})) = {final_discounted_value:.2f}"
        )
    elif sell_time == N:
        # The value of stopping at k=10 is the last offer (w_9) discounted by (1+r)^(10-9) = (1+r)
        last_offer = offers[N - 1]
        final_discounted_value = last_offer * (1 + r)
        print(f"Final Discounted Value (V_{N}(x_{N})) = {final_discounted_value:.2f}")

    print("=" * 70)


if __name__ == "__main__":
    main()
