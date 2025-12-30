import numpy as np
import matplotlib.pyplot as pt


# ------ STEP SIZE FUNCTIONS (η(n)) ------
def eta_1_divide_by_n(n):
    return 1.0 / n


def eta_0_5_divide_by_n_plus_1(n):
    return 0.5 / (n + 1)


def eta_1_divide_by_n_plus_3_squared(n):
    return 1.0 / ((n + 3) ** 2)


# ------ MY CHOICE ------
def eta_1_divide_by_n_power_0_75(n):
    return 1.0 / (n**0.75)


def estimate_stochastic_mean(eta_func, num_samples, num_runs, distribution):
    total_estimates = np.zeros((num_runs, num_samples))

    for nr in range(num_runs):
        mu = 0.0  # Initial estimate
        estimates = []
        samples = np.random.uniform(distribution[0], distribution[1], size=num_samples)

        for n, x_n in enumerate(samples, start=1):  # n starts from 1
            eta_n = eta_func(n)
            mu = mu + eta_n * (x_n - mu)
            estimates.append(mu)

        total_estimates[nr, :] = estimates

    return total_estimates


# --- PLOTTING ---
def create_plot(eta_items, samples, runs, distrib, mean):
    for label, eta_func in eta_items.items():
        results = estimate_stochastic_mean(eta_func, samples, runs, distrib)
        pt.figure(figsize=(8, 4))

        for r in range(runs):
            pt.plot(results[r], lw=0.8, alpha=0.6)

        mean_traj = np.mean(results, axis=0)
        pt.plot(mean_traj, color="red", lw=2, label="Mean trajectory")
        pt.axhline(
            mean, color="black", linestyle="--", label="True Mean = " + str(mean)
        )
        pt.title(f"Stochastic Approximation of Mean with {label}")
        pt.xlabel("Iteration n")
        pt.ylabel("Estimated Mean μₙ")
        pt.grid(alpha=0.3)
        pt.legend()
        pt.tight_layout()
        pt.show()


def main():
    # ----- SETUP -----
    uniform_distribution = [50, 100]
    np.random.seed(40)
    N = 1000
    runs = 10
    true_mean = (uniform_distribution[0] + uniform_distribution[1]) / 2.0

    # --- RUN SIMULATIONS FOR EACH η(n) ---
    etas = {
        r"$\eta(n) = 1/n$": eta_1_divide_by_n,
        r"$\eta(n) = 0.5/(n+1)$": eta_0_5_divide_by_n_plus_1,
        r"$\eta(n) = 1/(n+3)^2$": eta_1_divide_by_n_plus_3_squared,
        r"$\eta(n) = 1/n^{0.75}$": eta_1_divide_by_n_power_0_75,
    }

    create_plot(etas, N, runs, uniform_distribution, true_mean)


if __name__ == "__main__":
    main()
