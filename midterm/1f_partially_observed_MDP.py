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
