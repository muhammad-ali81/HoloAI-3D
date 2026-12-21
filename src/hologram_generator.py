
import numpy as np
from scipy.ndimage import gaussian_filter


def create_object_field(size=128, rng=None):
    """Generate a synthetic complex optical object field."""

    if rng is None:
        rng = np.random.default_rng()

    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]

    amplitude = np.zeros((size, size), dtype=np.float64)

    # Generate random smooth object structures.
    for _ in range(rng.integers(4, 10)):
        cx, cy = rng.uniform(-0.7, 0.7, 2)
        sx, sy = rng.uniform(0.08, 0.3, 2)
        strength = rng.uniform(0.3, 1.0)

        blob = strength * np.exp(
            -(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)
        )
        amplitude += blob

    # Add smooth structural variations.
    texture = gaussian_filter(
        rng.random((size, size)), sigma=4
    )

    amplitude += 0.25 * texture
    amplitude = np.clip(amplitude, 0, None)

    if amplitude.max() > 0:
        amplitude /= amplitude.max()

    # Generate a spatially varying phase.
    random_phase = gaussian_filter(
        rng.normal(size=(size, size)), sigma=5
    )

    phase = np.pi * random_phase / (
        np.std(random_phase) + 1e-8
    )

    return amplitude * np.exp(1j * phase), amplitude


def angular_spectrum_propagation(
    field,
    wavelength=633e-9,
    pixel_size=8e-6,
    distance=0.03
):
    """Propagate a complex optical field using the Angular Spectrum Method."""

    height, width = field.shape

    fx = np.fft.fftfreq(width, d=pixel_size)
    fy = np.fft.fftfreq(height, d=pixel_size)

    FX, FY = np.meshgrid(fx, fy)

    k = 2 * np.pi / wavelength

    kz_squared = k**2 - (2 * np.pi * FX)**2 - (
        2 * np.pi * FY
    )**2

    kz = np.sqrt(kz_squared.astype(np.complex128))

    transfer_function = np.exp(1j * kz * distance)

    spectrum = np.fft.fft2(field)

    propagated = np.fft.ifft2(
        spectrum * transfer_function
    )

    return propagated


def generate_hologram_sample(
    size=128,
    noise_level=0.01,
    rng=None
):
    """
    Generate a synthetic hologram and its target object amplitude.

    Returns:
        hologram: Normalized single-channel intensity image.
        target: Normalized object amplitude image.
    """

    if rng is None:
        rng = np.random.default_rng()

    object_field, target = create_object_field(
        size=size,
        rng=rng
    )

    sensor_field = angular_spectrum_propagation(
        object_field,
        distance=0.03
    )

    y, x = np.mgrid[0:size, 0:size]

    # Slightly tilted reference wave.
    reference = np.exp(
        1j * 2 * np.pi * (
            0.08 * x / size + 0.05 * y / size
        )
    )

    # Interference intensity at the sensor.
    intensity = np.abs(
        sensor_field + reference
    ) ** 2

    # Normalize hologram intensity.
    intensity = intensity / (intensity.max() + 1e-8)

    # Add controlled measurement noise.
    noisy_hologram = intensity + rng.normal(
        0, noise_level, intensity.shape
    )

    noisy_hologram = np.clip(
        noisy_hologram, 0, 1
    )

    return (
        noisy_hologram.astype(np.float32),
        target.astype(np.float32)
    )


if __name__ == "__main__":
    hologram, target = generate_hologram_sample()

    print("Synthetic hologram generated successfully.")
    print("Hologram shape:", hologram.shape)
    print("Target shape:", target.shape)
    print("Hologram range:", hologram.min(), hologram.max())
    print("Target range:", target.min(), target.max())
