
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import TensorDataset, DataLoader

from src.model import HologramReconstructionCNN
from src.hologram_generator import generate_hologram_sample


st.set_page_config(
    page_title="HoloAI-3D",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 HoloAI-3D")
st.subheader("Deep Learning-Based Hologram Reconstruction")

st.markdown("""
An interactive research prototype exploring CNN-based reconstruction
of synthetic digital holograms and 3D amplitude visualization.
""")

st.info(
    "This application uses simulated holographic data. "
    "It does not represent experimental optical measurements."
)

# Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.sidebar.header("Simulation Settings")

noise_level = st.sidebar.slider(
    "Hologram Noise Level",
    min_value=0.0,
    max_value=0.10,
    value=0.02,
    step=0.01
)

training_samples = st.sidebar.select_slider(
    "Training Samples",
    options=[100, 200, 300, 500],
    value=300
)

epochs = st.sidebar.select_slider(
    "Training Epochs",
    options=[3, 5, 8, 10],
    value=5
)

if "model" not in st.session_state:
    st.session_state.model = None

if "sample" not in st.session_state:
    st.session_state.sample = None

if "training_loss" not in st.session_state:
    st.session_state.training_loss = []


def train_cnn(samples, epoch_count):
    rng = np.random.default_rng(42)

    inputs = []
    targets = []

    progress = st.progress(0)
    status = st.empty()

    status.write("Generating synthetic training dataset...")

    for i in range(samples):
        hologram, target = generate_hologram_sample(
            size=128,
            noise_level=noise_level,
            rng=rng
        )

        inputs.append(hologram)
        targets.append(target)

        if i % 20 == 0:
            progress.progress((i + 1) / samples)

    x = torch.tensor(
        np.array(inputs),
        dtype=torch.float32
    ).unsqueeze(1)

    y = torch.tensor(
        np.array(targets),
        dtype=torch.float32
    ).unsqueeze(1)

    dataset = TensorDataset(x, y)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True
    )

    model = HologramReconstructionCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.MSELoss()

    losses = []

    for epoch in range(epoch_count):
        model.train()
        total_loss = 0.0

        for hologram, target in loader:
            hologram = hologram.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            prediction = model(hologram)
            loss = criterion(prediction, target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        losses.append(average_loss)

        status.write(
            f"Training epoch {epoch + 1}/{epoch_count} "
            f"| Loss: {average_loss:.6f}"
        )

        progress.progress((epoch + 1) / epoch_count)

    status.success("CNN training completed!")

    return model, losses


col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 Train CNN Model", use_container_width=True):
        with st.spinner("Training the reconstruction model..."):
            model, losses = train_cnn(
                training_samples,
                epochs
            )

            st.session_state.model = model
            st.session_state.training_loss = losses

        st.success("Model is ready for reconstruction!")

with col2:
    if st.button("Generate Test Hologram", use_container_width=True):
        hologram, target = generate_hologram_sample(
            size=128,
            noise_level=noise_level,
            rng=np.random.default_rng()
        )

        st.session_state.sample = (hologram, target)


if st.session_state.training_loss:
    st.markdown("### Training Performance")

    fig, ax = plt.subplots()
    ax.plot(
        range(1, len(st.session_state.training_loss) + 1),
        st.session_state.training_loss,
        marker="o"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("CNN Training Loss")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


if st.session_state.sample is not None:
    hologram, target = st.session_state.sample

    st.markdown("---")
    st.markdown("### Hologram Reconstruction")

    if st.session_state.model is not None:
        model = st.session_state.model
        model.eval()

        with torch.no_grad():
            input_tensor = torch.tensor(
                hologram,
                dtype=torch.float32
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

        c1, c2, c3 = st.columns(3)

        c1.metric("PSNR", f"{psnr:.2f} dB")
        c2.metric("SSIM", f"{ssim:.4f}")
        c3.metric("Noise Level", f"{noise_level:.2f}")

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        images = [
            (hologram, "Input Hologram"),
            (target, "Ground Truth Amplitude"),
            (reconstructed, "CNN Reconstruction")
        ]

        for ax, (image, title) in zip(axes, images):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### 3D Reconstructed Amplitude")

        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")

        y, x = np.mgrid[
            0:reconstructed.shape[0],
            0:reconstructed.shape[1]
        ]

        ax.plot_surface(
            x, y, reconstructed,
            cmap="viridis",
            linewidth=0,
            antialiased=True
        )

        ax.set_title("CNN Reconstructed Amplitude Surface")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Amplitude")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning(
            "Please train the CNN model before reconstructing "
            "the test hologram."
        )

st.markdown("---")
st.caption(
    "HoloAI-3D | Independent simulation-based research prototype"
)
