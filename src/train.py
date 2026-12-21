
import os
import sys
import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# Allow imports from the src directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import HologramReconstructionCNN
from hologram_generator import generate_hologram_sample


class HologramDataset(Dataset):
    def __init__(self, samples=1000, size=128, noise_level=0.02):
        self.holograms = []
        self.targets = []

        rng = np.random.default_rng(42)

        print(f"Generating {samples} synthetic samples...")

        for _ in range(samples):
            hologram, target = generate_hologram_sample(
                size=size,
                noise_level=noise_level,
                rng=rng
            )

            self.holograms.append(hologram)
            self.targets.append(target)

        self.holograms = np.array(self.holograms)
        self.targets = np.array(self.targets)

    def __len__(self):
        return len(self.holograms)

    def __getitem__(self, index):
        hologram = torch.from_numpy(
            self.holograms[index]
        ).unsqueeze(0)

        target = torch.from_numpy(
            self.targets[index]
        ).unsqueeze(0)

        return hologram, target


def train_model(
    samples=1000,
    epochs=10,
    batch_size=16,
    learning_rate=0.001
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    dataset = HologramDataset(samples=samples)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    model = HologramReconstructionCNN().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    os.makedirs("outputs", exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for hologram, target in loader:
            hologram = hologram.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            prediction = model(hologram)
            loss = criterion(prediction, target)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.6f}"
        )

    model_path = "outputs/holoai3d_model.pth"

    torch.save(model.state_dict(), model_path)

    print("\nTraining completed!")
    print("Model saved to:", model_path)

    return model


if __name__ == "__main__":
    train_model()
