import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_shape, n_actions, hidden_sizes=(256, 256), dueling=False):
        super().__init__()
        self.dueling = dueling
        in_size = int(obs_shape[0] * obs_shape[1])
        layers = []
        prev = in_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.feature = nn.Sequential(*layers)
        if dueling:
            self.value_stream = nn.Sequential(
                nn.Linear(prev, 128), nn.ReLU(), nn.Linear(128, 1)
            )
            self.adv_stream = nn.Sequential(
                nn.Linear(prev, 128), nn.ReLU(), nn.Linear(128, n_actions)
            )
        else:
            self.out = nn.Linear(prev, n_actions)

    def forward(self, x):
        b = x.shape[0]
        # x = x.view(b, -1)
        x = x.reshape(b, -1)
        f = self.feature(x)
        if self.dueling:
            v = self.value_stream(f)
            a = self.adv_stream(f)
            q = v + (a - a.mean(dim=1, keepdim=True))
        else:
            q = self.out(f)
        return q
