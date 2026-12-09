import torch
from torch import nn
from torch.nn import functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.set_head = self._dense_head(latent_dim, 15)
        self.time_head = self._dense_head(latent_dim, 18)
        self.bandwidth_projection = nn.Sequential(nn.Linear(latent_dim, 2048), nn.ReLU())
        self.bandwidth_decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=(1, 18)),
            nn.Tanh(),
        )

    @staticmethod
    def _dense_head(latent_dim, output_size):
        return nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, output_size), nn.Tanh(),
        )

    def forward(self, z):
        bandwidth_seed = self.bandwidth_projection(z).reshape(-1, 32, 64, 1)
        bandwidth_seed = F.interpolate(
            bandwidth_seed, size=(720, 1), mode="bilinear", align_corners=False
        )
        return {
            "set_feature": self.set_head(z),
            "time_feature": self.time_head(z).reshape(-1, 3, 6),
            "bandwidth_feature": self.bandwidth_decoder(bandwidth_seed).squeeze(1),
        }


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(), nn.Conv2d(channels // 4, channels, 1), nn.Sigmoid(),
        )

    def forward(self, values):
        return values * self.gate(values)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.set_encoder = nn.Sequential(
            nn.Linear(15, 64), nn.LeakyReLU(0.2), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
        )
        self.time_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(2, 2)), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(16 * 2 * 5, 64), nn.LeakyReLU(0.2),
        )
        self.bandwidth_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.LeakyReLU(0.2),
            ChannelAttention(32), nn.AdaptiveAvgPool2d((4, 2)), nn.Flatten(), nn.Dropout(0.1),
        )
        self.embedding = nn.Sequential(
            nn.Linear(352, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 128), nn.LeakyReLU(0.2),
        )
        self.output = nn.Linear(128, 1)

    def forward(self, features, return_features=False):
        embedding = self.embedding(torch.cat((
            self.set_encoder(features["set_feature"]),
            self.time_encoder(features["time_feature"].unsqueeze(1)),
            self.bandwidth_encoder(features["bandwidth_feature"].unsqueeze(1)),
        ), dim=1))
        scores = self.output(embedding)
        return (scores, embedding) if return_features else scores
