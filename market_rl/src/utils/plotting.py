import matplotlib.pyplot as plt


def plot_equity(values, out_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(values)
    plt.title("Equity Curve")
    plt.xlabel("Step")
    plt.ylabel("Portfolio Value")
    plt.grid(True)
    if out_path:
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
    else:
        plt.show()
