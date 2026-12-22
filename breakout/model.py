"""The same layer names and dimensions as the trained checkpoint."""

import torch
from torch import nn


class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.q_values = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 4),
        )

    def forward(self, frames):
        """Map a batch of four 84x84 byte frames to four action values."""
        return self.q_values(self.features(frames.float() / 255.0))

    @torch.no_grad()
    def act(self, state):
        frames = torch.from_numpy(state).unsqueeze(0).to(next(self.parameters()).device)
        return self(frames).argmax(dim=1).item()
