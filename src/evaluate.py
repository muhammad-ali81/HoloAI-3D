
import sys
import torch
import numpy as np

from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import HologramReconstructionCNN
from hologram_generator import generate_hologram_sample


def evaluate_model(
    model_path="outputs/holoai3d_model.pth",
    test_samples=100,
    size=128,
    noise_level=0.02
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_file = Path(model_path)

    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_file}. "
            "Run src/train.py first."
        )

    model = HologramReconstructionCNN().to(device)

    state_dict = torch.load(
        model_file,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    rng = np.random.default_rng(2026)

    psnr_scores = []
    ssim_scores = []

    print("Evaluating on unseen synthetic samples...")
    print("Test samples:", test_samples)

    with torch.no_grad():
        for index in range(test_samples):
            hologram, target = generate_hologram_sample(
                size=size,
                noise_level=noise_level,
                rng=rng
            )

            input_tensor = torch.from_numpy(
                hologram
            ).unsqueeze(0).unsqueeze(0).to(device)

            prediction = model(input_tensor)

            reconstructed = (
                prediction.squeeze().cpu().numpy()
            )

            psnr = peak_signal_noise_ratio(
                target,
                reconstructed,
                data_range=1.0
            )

            ssim = structural_similarity(
                target,
                reconstructed,
                data_range=1.0
            )

            psnr_scores.append(psnr)
            ssim_scores.append(ssim)

    print("\nHOLOAI-3D EVALUATION RESULTS")
    print("=" * 40)
    print(f"Mean PSNR: {np.mean(psnr_scores):.4f} dB")
    print(f"Mean SSIM: {np.mean(ssim_scores):.4f}")
    print(f"PSNR Std:  {np.std(psnr_scores):.4f}")
    print(f"SSIM Std:  {np.std(ssim_scores):.4f}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate_model()
