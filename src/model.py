"""TruthScan model architecture: EfficientNet-B0 (CNN) + ViT-Tiny + FFT branch."""

import timm
import torch
import torch.nn as nn


class FreqBranch(nn.Module):
    """Frequency-domain branch: 2D FFT log-magnitude spectrum -> lightweight CNN."""

    def __init__(self, out: int = 64):
        super().__init__()

        def blk(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
            )

        self.net = nn.Sequential(
            blk(1, 16),
            blk(16, 32),
            blk(32, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, out),
            nn.ReLU(),
        )

    @staticmethod
    def spectrum(x: torch.Tensor) -> torch.Tensor:
        """Compute normalized centered log-magnitude 2D FFT spectrum from RGB tensor in [0, 1]."""
        gray = x.float().mean(1, keepdim=True)
        fft = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
        mag = torch.log1p(fft.abs())
        return (mag - mag.mean((-2, -1), keepdim=True)) / (
            mag.std((-2, -1), keepdim=True) + 1e-6
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.spectrum(x))


class TruthScan(nn.Module):
    """Tri-branch fusion network combining CNN, Vision Transformer, and FFT features."""

    def __init__(self, mode: str = "fusion", pretrained: bool = True):
        super().__init__()
        self.mode = mode
        dims = {}
        if mode in ("fusion", "cnn"):
            self.cnn = timm.create_model(
                "efficientnet_b0", pretrained=pretrained, num_classes=0
            )
            dims["cnn"] = self.cnn.num_features
        if mode in ("fusion", "vit"):
            self.vit = timm.create_model(
                "vit_tiny_patch16_224", pretrained=pretrained, num_classes=0
            )
            dims["vit"] = self.vit.num_features
        if mode in ("fusion", "freq"):
            self.freq = FreqBranch(64)
            dims["freq"] = 64

        self.proj = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU())
                for k, d in dims.items()
            }
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 * len(dims), 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass expecting float RGB tensor x in [0, 1] of shape (B, 3, 224, 224)."""
        xn = (x - self.mean) / self.std
        features = []
        for branch_name in self.proj:
            feat = (
                self.freq(x)
                if branch_name == "freq"
                else getattr(self, branch_name)(xn)
            )
            features.append(self.proj[branch_name](feat))
        return self.head(torch.cat(features, dim=1))
