import numpy as np

# Parameters
np.random.seed(42)          # for reproducibility
num_candidates = 100
num_simulations = 1000
skip_ratio = 0.37           # skip first 37% of candidates
success_count = 0

# Simulation
for sim in range(num_simulations):
    seq = np.random.permutation(np.arange(1, num_candidates+1))
    best_so_far = 0
    skip = int(num_candidates * skip_ratio)
    
    # Observe first skip candidates
    for i in range(skip):
        if seq[i] > best_so_far:
            best_so_far = seq[i]
    
    # Hire first candidate better than best so far
    for i in range(skip, num_candidates):
        if seq[i] > best_so_far:
            if seq[i] == num_candidates:
                success_count += 1
            break

# Probability of selecting best candidate
prob_best_hired = success_count / num_simulations
print(f"Probability of selecting the best candidate: {prob_best_hired:.3f}")
