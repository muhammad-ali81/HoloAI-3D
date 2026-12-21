# HoloAI-3D
### Deep Learning-Based Hologram Reconstruction for 3D Imaging

A simulation-based research prototype exploring convolutional neural networks (CNNs) for reconstructing object amplitude images from synthetic digital holograms.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-success)

---

## Overview

HoloAI-3D investigates a learning-based approach to computational holographic reconstruction.

The prototype generates synthetic optical object fields, simulates their propagation using the Angular Spectrum Method, and produces holographic intensity measurements through interference with a reference wave.

A lightweight encoder-decoder convolutional neural network is trained to estimate the corresponding object amplitude from a single synthetic hologram.

The project provides an interactive environment for training, reconstruction, visualization, and quantitative evaluation.

## Research Motivation

Digital holography offers computational approaches to recovering optical information from interference patterns.

Combining computational imaging with deep learning provides an interesting research direction for investigating data-driven reconstruction methods.

HoloAI-3D explores this direction through a controlled synthetic simulation pipeline.

## Methodology

The system follows five main stages.

### 1. Synthetic Object Generation

A complex optical field is generated with spatially varying amplitude and phase patterns.

### 2. Optical Wave Propagation

The Angular Spectrum Method simulates propagation of the object field toward a virtual sensor plane.

### 3. Hologram Formation

A reference wave is combined with the propagated object field. The resulting interference intensity is used as the hologram input.

Controlled Gaussian noise can be added to simulate measurement imperfections.

### 4. CNN-Based Reconstruction

A lightweight encoder-decoder CNN learns the mapping between:

- Input: Single-channel synthetic hologram intensity.
- Target: Corresponding normalized object amplitude.

The model uses convolutional layers, ReLU activations, downsampling, upsampling, and a sigmoid output layer.

Mean Squared Error (MSE) is used as the training objective, with the Adam optimizer.

### 5. Evaluation and Visualization

The model is evaluated on independently generated synthetic samples using:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Training loss

The application also displays input holograms, ground-truth amplitude, CNN predictions, and a 3D amplitude surface.

## System Architecture

```text
Synthetic Object Field
         |
         v
Angular Spectrum Propagation
         |
         v
Reference Wave Interference
         |
         v
Synthetic Hologram
         |
         v
Encoder-Decoder CNN
         |
         v
Reconstructed Amplitude
         |
         v
PSNR / SSIM Evaluation
         |
         v
3D Amplitude Visualization
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | CNN architecture and training |
| NumPy | Numerical computation |
| SciPy | Signal processing |
| scikit-image | Image quality metrics |
| Matplotlib | Visualization |
| Streamlit | Interactive application |

## Repository Structure

```text
HoloAI-3D/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── model.py
│   ├── hologram_generator.py
│   ├── train.py
│   └── evaluate.py
│
└── outputs/
    └── holoai3d_model.pth
```

The trained checkpoint is generated locally and is not committed to the repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/muhammad-ali81/HoloAI-3D.git
cd HoloAI-3D
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Training

Run the CNN training script:

```bash
python src/train.py
```

The script generates synthetic training samples, trains the reconstruction network, and saves the model checkpoint under `outputs/`.

## Evaluation

After training:

```bash
python src/evaluate.py
```

The evaluation script generates separate synthetic test samples and reports mean PSNR, SSIM, and their standard deviations.

## Run the Interactive Application

```bash
streamlit run app.py
```

The application provides controls for:

- Synthetic hologram noise level
- Number of training samples
- Training epochs
- CNN training
- Test hologram generation
- Reconstruction visualization
- Quality evaluation

## Research Limitations

This is an early-stage simulation-based prototype.

- The dataset is synthetically generated.
- Training and evaluation use the same underlying simulation framework.
- The CNN estimates object amplitude; it does not recover the complete complex optical field.
- No physical holographic hardware or experimental optical measurements are used.
- The 3D visualization represents an amplitude surface, not verified physical object depth.
- Generalization to real-world holographic measurements has not been established.

## Future Research Directions

Potential extensions include:

- Training with more diverse synthetic holographic datasets.
- Evaluating robustness across different noise levels.
- Comparing CNN reconstruction with conventional numerical methods.
- Exploring phase-aware and complex-valued neural networks.
- Investigating reconstruction using experimental holographic measurements.
- Exploring more advanced learning-based computational imaging methods.

These extensions are proposed research directions and are not claimed as completed features.

## Research Relevance

HoloAI-3D explores the intersection of deep learning, computational imaging, digital holography, and optical reconstruction.

The prototype
