
import torch
import torch.nn as nn


class HologramReconstructionCNN(nn.Module):
    """
    Lightweight CNN for synthetic hologram-to-amplitude reconstruction.

    Input:  Single-channel hologram intensity image
    Output: Reconstructed normalized amplitude image
    """

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2)
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.encoder(x)
        features = self.bottleneck(features)
        reconstruction = self.decoder(features)

        return reconstruction


if __name__ == "__main__":
    model = HologramReconstructionCNN()

    sample = torch.randn(1, 1, 128, 128)
    output = model(sample)

    print("HoloAI-3D CNN initialized successfully.")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters()
              if p.requires_grad))
