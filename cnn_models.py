import torch
from torch import nn


class ResBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.net(x))


class ResBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.net(x))


class Encoder3D(nn.Module):
    def __init__(self, latent_dim: int = 256, base_ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, base_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock3D(base_ch),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(base_ch, base_ch * 2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock3D(base_ch * 2),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(base_ch * 2, base_ch * 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock3D(base_ch * 4),
        )
        self.fc = nn.Linear(base_ch * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, T, H, W)
        h = self.net(x)
        h = h.mean(dim=[2, 3, 4])
        return self.fc(h)


class Decoder3D(nn.Module):
    def __init__(self, latent_dim: int = 256, base_ch: int = 32):
        super().__init__()
        self.fc = nn.Linear(latent_dim, (base_ch * 4) * 1 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose3d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock3D(base_ch * 2),
            nn.ConvTranspose3d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock3D(base_ch),
            nn.ConvTranspose3d(base_ch, base_ch // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(base_ch // 2, base_ch // 2, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_ch // 2, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, latent_dim)
        h = self.fc(z)
        h = h.view(z.size(0), 128, 1, 4, 4)
        return self.net(h)


class Generator2D(nn.Module):
    def __init__(self, enc_dim: int = 1056, base_ch: int = 64):
        super().__init__()
        self.fc = nn.Linear(enc_dim, base_ch * 4 * 8 * 8)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(base_ch * 2),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(base_ch),
            nn.ConvTranspose2d(base_ch, base_ch // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, enc_vec: torch.Tensor) -> torch.Tensor:
        h = self.fc(enc_vec)
        h = h.view(enc_vec.size(0), 256, 8, 8)
        return self.net(h)


class Hider2D(nn.Module):
    def __init__(self, enc_dim: int = 1056, base_ch: int = 64):
        super().__init__()
        self.enc_fc = nn.Linear(enc_dim, 32 * 64 * 64)
        self.net = nn.Sequential(
            nn.Conv2d(35, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(64),
            nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, cover: torch.Tensor, enc_vec: torch.Tensor) -> torch.Tensor:
        enc_map = self.enc_fc(enc_vec).view(enc_vec.size(0), 32, 64, 64)
        x = torch.cat([cover, enc_map], dim=1)
        return self.net(x)


class Revealer2D(nn.Module):
    def __init__(self, enc_dim: int = 1056):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock2D(128),
        )
        self.fc = nn.Linear(128, enc_dim)
        self.out = nn.Sigmoid()

    def forward(self, steg: torch.Tensor) -> torch.Tensor:
        h = self.net(steg)
        h = h.mean(dim=[2, 3])
        return self.out(self.fc(h))


class LegacyEncoder3D(nn.Module):
    """Compatibility model for older checkpoints without residual blocks."""

    def __init__(self, latent_dim: int = 256, base_ch: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, base_ch, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(base_ch, base_ch * 2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(base_ch * 2, base_ch * 4, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(base_ch * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        h = h.mean(dim=[2, 3, 4])
        return self.fc(h)


class LegacyDecoder3D(nn.Module):
    """Compatibility model for older checkpoints without residual blocks."""

    def __init__(self, latent_dim: int = 256, base_ch: int = 32):
        super().__init__()
        self.base_ch = base_ch
        self.fc = nn.Linear(latent_dim, (base_ch * 4) * 1 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose3d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(base_ch, base_ch // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(base_ch // 2, base_ch // 2, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_ch // 2, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(z.size(0), self.base_ch * 4, 1, 4, 4)
        return self.net(h)


class LegacyGenerator2D(nn.Module):
    """Compatibility model for older checkpoints without residual blocks."""

    def __init__(self, enc_dim: int = 1056, base_ch: int = 64):
        super().__init__()
        self.base_ch = base_ch
        self.fc = nn.Linear(enc_dim, base_ch * 4 * 8 * 8)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch, base_ch // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, enc_vec: torch.Tensor) -> torch.Tensor:
        h = self.fc(enc_vec)
        h = h.view(enc_vec.size(0), self.base_ch * 4, 8, 8)
        return self.net(h)


class LegacyHider2D(nn.Module):
    """Compatibility model for older checkpoints without residual blocks."""

    def __init__(self, enc_dim: int = 1056, base_ch: int = 64):
        super().__init__()
        self.enc_fc = nn.Linear(enc_dim, 32 * 64 * 64)
        self.net = nn.Sequential(
            nn.Conv2d(35, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, cover: torch.Tensor, enc_vec: torch.Tensor) -> torch.Tensor:
        enc_map = self.enc_fc(enc_vec).view(enc_vec.size(0), 32, 64, 64)
        x = torch.cat([cover, enc_map], dim=1)
        return self.net(x)


class LegacyRevealer2D(nn.Module):
    """Compatibility model for older checkpoints without residual blocks."""

    def __init__(self, enc_dim: int = 1056):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128, enc_dim)
        self.out = nn.Sigmoid()

    def forward(self, steg: torch.Tensor) -> torch.Tensor:
        h = self.net(steg)
        h = h.mean(dim=[2, 3])
        return self.out(self.fc(h))
