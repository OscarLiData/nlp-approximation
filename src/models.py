import torch.nn as nn

class Net(nn.Module):
    def __init__(self, hidden_size, activation='tanh'):
        super().__init__()
        act = nn.ReLU() if activation == 'relu' else nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            act,
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.net(x)
