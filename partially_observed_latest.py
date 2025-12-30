class GridPOMDPSolver:
    def __init__(
        self,
        grid_size,
        black_squares,
        observation_prob_true,
        observation_prob_neighbor,
        transition_prob_intended,
        transition_prob_lateral,
    ):
        """
        Grid World POMDP solver.
        Coordinate system: (0,0) = bottom-left.
        Action 'up' means y + 1.
        """
        self.grid_size = grid_size
        self.black_squares = set(black_squares)
        self.obs_true = observation_prob_true
        self.obs_neighbor = observation_prob_neighbor
        self.trans_intended = transition_prob_intended
        self.trans_lateral = transition_prob_lateral

        # All valid states
        self.states = [
            (x, y)
            for x in range(grid_size[0])
            for y in range(grid_size[1])
            if (x, y) not in self.black_squares
        ]

    # ----------------------------
    # MOVEMENT MODEL
    # ----------------------------
    def _move(self, state, action):
        x, y = state
        intended = {
            "up": (x, y + 1),
            "down": (x, y - 1),
            "left": (x - 1, y),
            "right": (x + 1, y),
        }.get(action, state)

        if (
            intended in self.black_squares
            or intended[0] < 0
            or intended[0] >= self.grid_size[0]
            or intended[1] < 0
            or intended[1] >= self.grid_size[1]
        ):
            return state
        return intended

    def get_transition_probabilities(self, state, action):
        transitions = {}
        intended = self._move(state, action)
        transitions[intended] = transitions.get(intended, 0) + self.trans_intended

        if action in ["up", "down"]:
            lateral_actions = ["left", "right"]
        else:
            lateral_actions = ["up", "down"]

        for la in lateral_actions:
            lateral_state = self._move(state, la)
            transitions[lateral_state] = (
                transitions.get(lateral_state, 0) + self.trans_lateral
            )

        total = sum(transitions.values())
        if total < 1.0:
            transitions[state] = transitions.get(state, 0) + (1.0 - total)
        return transitions

    # ----------------------------
    # OBSERVATION MODEL (Bounce-Back)
    # ----------------------------
    def get_observation_probability(self, true_state, observation):
        """Observation model with bounce-back for invalid neighbor directions."""
        x, y = true_state
        neighbors = [(x + dx, y + dy) for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]]

        # Filter valid neighbors (on-grid and not white)
        valid_neighbors = [
            n
            for n in neighbors
            if 0 <= n[0] < self.grid_size[0]
            and 0 <= n[1] < self.grid_size[1]
            and n not in self.black_squares
        ]
        invalid_neighbors = len(neighbors) - len(valid_neighbors)

        if observation == true_state:
            return self.obs_true + invalid_neighbors * self.obs_neighbor
        elif observation in valid_neighbors:
            return self.obs_neighbor
        else:
            return 0.0

    # ----------------------------
    # BELIEF UPDATE
    # ----------------------------
    def update_belief(self, prev_belief, action, observation):
        new_belief = {}

        # For every destination state x in the whole grid support
        for x in self.states:
            # Prediction: \bar p(x) = sum_{x'} P(x | x', u) p(x')
            prior_sum = 0.0
            for x_prev, p_prev in prev_belief.items():  # only sum over nonzero support
                for x_next, tprob in self.get_transition_probabilities(
                    x_prev, action
                ).items():
                    if x_next == x:
                        prior_sum += p_prev * tprob

            # Likelihood: P(y | x)
            lik = self.get_observation_probability(x, observation)

            # Unnormalized posterior: p(x) ∝ P(y|x) * \bar p(x)
            new_belief[x] = lik * prior_sum

        # Normalize over ALL states
        Z = sum(new_belief.values())
        if Z > 0:
            for x in self.states:
                new_belief[x] /= Z
        else:
            # Degenerate case: keep previous or spread uniformly; choose one policy.
            # Here we fall back to uniform over valid states.
            unif = 1.0 / len(self.states)
            for x in self.states:
                new_belief[x] = unif

        return new_belief


# -------------------------------
# Example Usage (Slide Scenario)
# -------------------------------
if __name__ == "__main__":
    solver = GridPOMDPSolver(
        grid_size=(5, 4),
        black_squares=[(1, 1), (1, 2), (1, 3), (2, 3)],  # blocked cell
        observation_prob_true=0.2,
        observation_prob_neighbor=0.2,
        transition_prob_intended=0.5,
        transition_prob_lateral=0.25,
    )

    prev_belief = {
        (0, 1): 0.1,  # c1 r2
        (0, 2): 0.1,  # c1 r3
        (1, 2): 0.1,  # c2 r 3
        (2, 2): 0.2,  # c3 r3 (orange cell)
        (0, 3): 0.1,  # c1 r4
        (1, 3): 0.2,  # c2 r4
        (2, 3): 0.1,  # c3 r4
        (3, 3): 0.1,  # c4 r4
    }

    action = "left"
    observation = (2, 2)  # observed orange cell

    new_belief = solver.update_belief(prev_belief, action, observation)

    print("Grid POMDP Belief Update")
    print("=" * 50)
    for s in sorted(new_belief):
        print(f"{s}: {new_belief[s]:.4f}")
    print("=" * 50)
    print(f"New belief for state C (2,2): {new_belief.get((2,2), 0):.4f}")
    print("=" * 50)
    print("Sum of new belief:", sum(new_belief.values()))
