# PROBLEM
# Reinforcement Learning for Optimal TicTacToe: PPO and GRPO Approaches
In homework problem 8, we used Monte Carlo Policy Iteration to create an optimal TicTacToe agent. In this assignment, we explore alternative reinforcement learning algorithms—Proximal Policy Optimization (PPO) and its group-based variant, Group Relative Policy Optimization (GRPO)—to solve the same problem. The goal is to compare their theoretical properties, implementation, and empirical performance. Create agents PPOPlayer and GRPOPlayer and compare them with an optimal player. Use the references as guides to create the algorithms.
## References

[1] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint arXiv:1707.06347. https://arxiv.org/abs/1707.06347

[2] Liu, S., Li, X., & Li, J. (2024). Group Relative Policy Optimization. arXiv preprint arXiv:2402.03300. https://arxiv.org/abs/2402.03300


# SOLUTION
## Proximal Policy Optimization (PPO)

### Introduction
### PPO: Implementation Details
![[PPOAlgorithm.png]]

The PPO algorithm (Algorithm 1, Actor-Critic Style) proceeds as follows:

1. **For each iteration:**
	- This is the outer training loop, where the policy is improved over multiple rounds.

2. **For each actor $i = 1, \ldots, N$ (in parallel):**
	- Multiple actors (agents) interact with the environment independently to collect diverse experience.

	a. **Run policy $\pi_{\theta_{old}}$ in the environment for $T$ time-steps:**
		- Each actor uses the current policy parameters $\theta_{old}$ to generate a trajectory of states, actions, and rewards of length $T$.
		- This produces data: $\{(s_t, a_t, r_t)\}_{t=1}^T$ for each actor.

	b. **Compute advantage estimates $\hat{A}_1, \ldots, \hat{A}_T$:**
		- For each time-step, estimate how much better (or worse) the taken action was compared to the expected value:
		$$
		\hat{A}_t = r_t + \gamma V(s_{t+1}) - V(s_t)
		$$
		- More generally, Generalized Advantage Estimation (GAE) can be used for lower variance.

3. **Optimize the surrogate objective $L$ with respect to $\theta$, using $K$ epochs and mini-batch size $M \leq NT$:**
	- Gather all trajectories from all actors (total $N \times T$ samples).
	- For $K$ epochs, sample mini-batches of size $M$ from the collected data and perform gradient ascent on the clipped surrogate objective:
	$$
	L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t, \ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]
	$$
	- Here, $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ is the probability ratio between new and old policy.
	- The clipping prevents large, destabilizing policy updates.

4. **Update old policy parameters:**
	- After optimization, set $\theta_{old} \leftarrow \theta$ so the next iteration uses the improved policy as the new reference.

5. **Repeat:**
	- Continue iterating, gradually improving the policy.

**Value Function Update:**
In parallel, the value function $V(s)$ is updated by minimizing the squared error between predicted and actual returns:
$$
L^{VF}(\phi) = \mathbb{E}_t \left[ (V_\phi(s_t) - R_t)^2 \right]
$$
where $R_t$ is the empirical return (sum of discounted rewards).


### PPO Implementation in Code

- **Policy Representation** (`self.policy`, `get_action_probs`):
	- The policy $\pi_\theta$ is stored as a dictionary mapping states to action preferences (logits). The function `get_action_probs(state)` converts these preferences to probabilities using softmax.

- **Data Collection** (`collect_trajectory_with_old_policy`):
	- Multiple actors simulate games in parallel, each using `collect_trajectory_with_old_policy(T)` to generate a trajectory of $(s_t, a_t, r_t)$ for $T$ timesteps under the old policy.

- **Advantage Estimation** (`estimate_advantages`):
	- For each step, the function `estimate_advantages(trajectories, gamma)` computes the advantage $\hat{A}_t$ as the difference between observed return and value function prediction.

- **Surrogate Optimization** (`optimize_surrogate`, `ppo_clipped_update`):
	- The function `optimize_surrogate(trajectories, all_advantages, epsilon, eta, K, M)` performs $K$ epochs of minibatch updates. For each batch, `ppo_clipped_update(batch, batch_adv, epsilon, eta)` computes the probability ratio $r_t(\theta)$ and applies the clipped surrogate objective to update the policy parameters.

- **Value Update** (`update_value_function`):
	- The value function is updated using `update_value_function(trajectories, all_returns, eta)`, which applies mean squared error between predicted and actual returns.

- **Old Policy Update** (`update_old_policy`):
	- After each policy update, `update_old_policy()` copies the current policy parameters to $\theta_{old}$ for the next round.

- **Validation** (in `train`):
	- The agent is periodically evaluated against both a random player and an optimal player within the `train` function. The number of validation games is configurable via the `validation_games` parameter.

### PPO Complexity Analysis

#### Theoretical Analysis
**Time Complexity:**
- Outer loop: num_episodes = E
- Inner loop: num_actors = N
- Each actor: time_steps = T per trajectory
- Surrogate optimization: K epochs per episode (usually 1)
- Total steps per agent: $E \times N \times T \times K$

**RAM Complexity:**
- Policy table: $S \times A$ (S = number of unique states, A = actions)
- Value table: $S \times 1$
- Old policy table: $S \times A$
- Trajectories per episode: $N \times T$
- Total RAM: $O(S \times A + N \times T)$

#### Actual Usage in Main Training
- num_episodes = 500
- num_actors = 50
- time_steps = 8
- K = 1
- Unique states (S): ~5,478
- Actions (A): 9

**Total steps per agent:** 500 × 50 × 8 × 1 = **200,000**
**RAM per agent:** ~800 KB

---

### PPO: Empirical Results

Below are the results of training the PPO agent. The plot shows the average score (win=1, tie=0, loss=-1) against both a random player and an optimal player over the course of training. For the training, 50 validation games were played by the player vs its opponent. The validation games were not used to improve the model, just to evaluate it.

![[ppo_training_X.png]]
![[ppo_training_O.png]]

*Figure: PPO agent's average score vs random and optimal opponents during training.*

#### Training Analysis
During PPO training, each agent played a total of **25,000 games** (500 episodes × 50 actors). This substantial number of games provides diverse experience and supports robust policy learning. Validation was performed using 50 games per evaluation round, which were not used for training. Training each player required approximately 21.5 seconds.

---

## Group Relative Policy Optimization (GRPO)

### Introduction
### GRPO: Implementation Details
Group Relative Policy Optimization (GRPO) is a reinforcement learning algorithm that optimizes policies using group-based advantage estimation and iterative updates. GRPO is designed for settings with sparse or delayed rewards and leverages group comparisons to stabilize learning [2].
![[GRPOAlgorithm.png]]

### GRPO Algorithm (Step by Step)

The GRPO algorithm (Algorithm 1, Iterative Group Relative Policy Optimization) proceeds as follows:

1. **Initialize policy model $\pi_\theta \leftarrow \pi_{\theta_{init}}$**
2. **For each iteration $i = 1, \ldots, I:**
	- Outer loop for iterative policy improvement.
3. **Reference model $\pi_{ref} \leftarrow \pi_\theta$**
4. **For each step $j = 1, \ldots, M:**
	- Inner loop for batch updates.
5. **Sample a batch $D_b$ from $D$:**
	- Select a batch of prompts or initial states for training.
6. **Update the old policy model $\pi_{\theta_{old}} \leftarrow \pi_\theta$**
7. **Sample $G$ outputs $\{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}(\cdot | q)$ for each $q \in D_b$:**
	- For each prompt, generate $G$ trajectories using the old policy.
8. **Compute rewards $\{r_i\}_{i=1}^G$ for each sampled output $o_i$ by running $r_\phi$:**
	- Evaluate each trajectory using the reward model.
9. **Compute group relative advantage estimates $\hat{A}_{i,t}$ for the $t$-th token of $o_i$:**
	- Estimate the advantage for each step in each trajectory using group-based comparisons.
10. **For GRPO iteration $k = 1, \ldots, \mu:**
		- Repeat policy updates for stability.
11. **Update the policy model $\pi_\theta$ by maximizing the GRPO objective (Equation 21):**
	- Adjust policy parameters to maximize expected advantage, using clipping for stability.
12. **Update reward model $r_\phi$ through continuous training using a replay mechanism:**
	- Refine the reward model based on new experience.

**Output:** Final policy $\pi_\theta$

### GRPO Implementation in Code

- **Policy Representation** (`self.policy`, `get_action_probs`):
	- The policy $\pi_\theta$ is stored as a dictionary mapping states to parameters. The function `get_action_probs(state)` converts these to probabilities using softmax.
- **Batch Sampling and Trajectory Generation** (`sample_batch`):
	- For each batch, the code samples $G$ trajectories using the current policy and opponent.
- **Reward Computation** (in `sample_batch`):
	- Rewards are assigned at the end of each trajectory based on game outcome.
- **Group Relative Advantage Estimation** (`compute_advantages`):
	- Advantages are computed for each step in each trajectory using the difference between return and value function.
- **Policy Update** (`update_policy`):
	- The policy is updated by maximizing the GRPO objective, using multiple inner iterations ($\mu$).
- **Reward Model Update** (`update_reward_model`):
	- The reward model is updated using a replay mechanism after each batch.
- **Validation** (in `train`):
	- The agent is periodically evaluated against both a random player and an optimal player within the `train` function. The number of validation games is configurable via the `validation_games` parameter.

### GRPO Complexity Analysis

#### Theoretical Analysis
**Time Complexity:**
- Outer loop: num_episodes = E
- Inner loop: M batch steps (usually 1)
- Each batch: G trajectories
- Each trajectory: up to L steps (max game length, ≤9)
- Inner GRPO updates: mu per batch
- Total steps per agent: $E \times M \times G \times L \times \mu$

**RAM Complexity:**
- Policy table: $S \times A$
- Value table: $S \times 1$
- Reward model: $S \times 1$
- Batch trajectories: $G \times L$
- Total RAM: $O(S \times A + G \times L)$

#### Actual Usage in Main Training
- num_episodes = 500
- M = 1
- G = 25
- L = 9
- mu = 4
- Unique states (S): ~5,478
- Actions (A): 9

**Total steps per agent:** 500 × 1 × 25 × 9 × 4 = **450,000**
**RAM per agent:** ~1.2 MB

---

### GRPO: Empirical Results

Below are the results of training the GRPO agent. The plot shows the average score (win=1, tie=0, loss=-1) against both a random player and an optimal player over the course of training. For the training, 50 validation games were played by the player vs its opponent. The validation games were not used to improve the model, just to evaluate it.

![[grpo_training_X.png]]
![[grpo_training_O.png]]

*Figure: GRPO agent's average score vs random and optimal opponents during training.*

#### Training Analysis
During GRPO training, each agent played a total of **12,500 games** (500 episodes × 1 batch × 25 trajectories). This batch-based approach enables group-based experience, which can improve learning stability. Validation was performed using 50 games per evaluation round, which were not used for training. Training each player required approximately 17.4 seconds.

---

### PPO vs GRPO Complexity Comparison

| Metric         | PPO (per agent) | GRPO (per agent) |
|--------------- |-----------------|------------------|
| Steps          | 200,000         | 450,000          |
| Time Complexity| $O(E \times N \times T \times K)$ | $O(E \times M \times G \times L \times \mu)$ |
| RAM            | ~800 KB         | ~1.2 MB          |
| Table Storage  | Policy, Value   | Policy, Value, Reward |
| Trajectories   | N × T           | G × L            |

- **PPO** uses fewer steps and less RAM per agent, but only updates policy once per episode.
- **GRPO** uses more steps and RAM per agent, but performs multiple inner updates per batch, which may improve sample efficiency and stability.
- For TicTacToe, GRPO consumes more resources overall, but usually converges faster or more stably in more complex environments.
- As an example of how PPO is more overall efficient than PPO, GRPO took 450k steps in 17 seconds, while PPO took 200k steps in 22 seconds.