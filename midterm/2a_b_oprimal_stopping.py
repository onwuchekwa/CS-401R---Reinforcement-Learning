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
