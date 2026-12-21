# HoloAI-3D: Deep Learning-Based Hologram Reconstruction

**A CNN-Based Research Prototype for Synthetic Digital Hologram Reconstruction and 3D Amplitude Visualization**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://holoai-3d.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🚀 Live Application

**Explore the interactive research prototype:**

### [🔬 Launch HoloAI-3D](https://holoai-3d.streamlit.app/)

HoloAI-3D is an independent, simulation-based research prototype investigating the use of convolutional neural networks (CNNs) for reconstructing object amplitude from synthetic digital holograms.

The project combines computational hologram generation, numerical wave propagation, deep learning, quantitative image evaluation, and interactive 3D visualization in a single application.

> **Research scope:** The application uses synthetically generated holographic data. It does not use experimental optical measurements or claim validated real-world holographic reconstruction.

---

## 🎯 Project Objectives

The main objectives are to:

- Generate synthetic digital holograms using numerical wave propagation.
- Investigate CNN-based reconstruction of object amplitude from holographic intensity patterns.
- Explore deep learning for computational imaging.
- Evaluate reconstruction quality using PSNR and SSIM.
- Visualize reconstructed amplitude distributions as interactive 3D surfaces.

## ✨ Key Features

- **Synthetic Hologram Generation:** Creates simulated holographic intensity patterns from complex object fields.
- **Angular Spectrum Propagation:** Numerically models optical wave propagation.
- **CNN-Based Reconstruction:** Uses an encoder-decoder convolutional neural network to estimate object amplitude.
- **Model Training:** Trains the network using synthetic input-target pairs and mean squared error loss.
- **Image Quality Evaluation:** Reports Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM).
- **Noise Simulation:** Supports controlled Gaussian noise in generated holograms.
- **3D Visualization:** Displays reconstructed amplitude as a three-dimensional surface.
- **Interactive Interface:** Provides an accessible Streamlit application for running the simulation and inspecting outputs.

## 🧠 Methodology

The prototype follows a simulation-to-reconstruction workflow:

```text
Synthetic Object Field
        |
        v
Amplitude and Phase Generation
        |
        v
Angular Spectrum Propagation
        |
        v
Reference Wave Interference
        |
        v
Synthetic Hologram Generation
        |
        v
CNN-Based Reconstruction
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

### 1. Synthetic Object Field Generation

Synthetic object fields are generated using amplitude patterns and phase distributions. The resulting complex-valued field provides the input for numerical hologram simulation.

### 2. Numerical Wave Propagation

The Angular Spectrum Method is used to simulate the propagation of the complex optical field to a sensor plane.

### 3. Hologram Formation

The propagated object wave is combined with a tilted reference wave. Their interference produces a synthetic intensity hologram. Controlled Gaussian noise can also be introduced.

### 4. CNN-Based Reconstruction

An encoder-decoder CNN learns a mapping from synthetic holographic intensity patterns to their corresponding object amplitude distributions.

The architecture uses convolutional layers, downsampling, feature extraction, upsampling, and a sigmoid output layer.

### 5. Quantitative Evaluation

Reconstruction quality is assessed using:

- **PSNR:** Measures pixel-level reconstruction error.
- **SSIM:** Evaluates structural similarity between the reconstructed and reference amplitude images.

### 6. 3D Visualization

The estimated amplitude distribution is visualized as a 3D surface to provide an additional perspective on reconstruction output.

## 🏗️ CNN Architecture

The model follows an encoder-decoder design:

| Component | Configuration |
|---|---|
| Input | Single-channel hologram |
| Encoder | Convolutional feature extraction |
| Downsampling | Max pooling |
| Bottleneck | Deeper convolutional features |
| Decoder | Upsampling and convolution |
| Output | Single-channel amplitude estimate |
| Activation | Sigmoid |
| Loss Function | Mean Squared Error (MSE) |
| Optimizer | Adam |

The network is designed to preserve the spatial dimensions of the input and output images.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Numerical Computing | NumPy, SciPy |
| Image Processing | scikit-image, Pillow |
| Visualization | Matplotlib |
| Web Interface | Streamlit |
| Evaluation | PSNR, SSIM |

## 📂 Project Structure

```text
HoloAI-3D/
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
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

*Note: The trained checkpoint is generated locally and is not required to be committed to the repository. The Streamlit application performs training within its session.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/muhammad-ali81/HoloAI-3D.git
cd HoloAI-3D
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 🧪 Training and Evaluation

To train the model locally:

```bash
python src/train.py
```

To evaluate a saved model checkpoint:

```bash
python src/evaluate.py
```

The training and evaluation scripts use synthetically generated holographic samples. Training time depends on the selected configuration and available hardware.

## 📊 Preliminary Demonstration Results

The deployed application has produced the following example output:

| Metric | Observed Value |
|---|---:|
| PSNR | 16.60 dB |
| SSIM | 0.4837 |
| Noise Level | 0.02 |
| Training Samples | 300 |
| Training Epochs | 5 |

**Important:** These values represent one preliminary application run, not a comprehensive benchmark or a claim of state-of-the-art performance. Reconstruction quality requires further investigation across different noise levels, datasets, model configurations, and evaluation settings.

## 🔬 Research Scope and Limitations

This project is an exploratory computational imaging prototype. Its current limitations include:

- Training and evaluation use synthetically generated data.
- No experimental optical setup or measured holograms are included.
- The network estimates object amplitude rather than recovering the complete complex optical field.
- The 3D surface represents amplitude values, not physical object depth.
- Generalization to real-world holographic measurements has not been established.
- Further quantitative benchmarking and comparison with conventional reconstruction methods are needed.

## 🔭 Future Research Directions

Potential extensions include:

- Testing on experimentally acquired digital holograms.
- Improving reconstruction quality under different noise conditions.
- Exploring deeper CNN architectures and alternative learning strategies.
- Comparing CNN reconstruction with conventional numerical reconstruction methods.
- Investigating phase-aware and complex-valued neural networks.
- Evaluating generalization across different optical configurations.

## 🎓 Research Relevance

HoloAI-3D explores the intersection of:

- Digital Holography
- Computational Imaging
- Deep Learning
- Optical Wave Propagation
- Image Reconstruction
- 3D Visualization

The project provides a practical starting point for investigating learning-based approaches to computational holographic imaging.

## 👨‍💻 Author

**Muhammad Ali**

GitHub: [@muhammad-ali81](https://github.com/muhammad-ali81)

## 📜 License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.

---

**HoloAI-3D — Exploring CNN-Based Reconstruction of Synthetic Digital Holograms.**
