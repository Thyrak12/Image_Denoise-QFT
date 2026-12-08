## AI Use Disclosure

We used AI tools to help us understand project concepts, improve code quality, diagnose and fix bugs, and generate test cases and experimental code. This included generating the optional isolated-speck removal step to experiment with salt-and-pepper noise. We also used AI to generate illustrative output images that help explain the concepts.

# Image Denoising with the Quantum Fourier Transform

This project compares a simulated 2D Quantum Fourier Transform (QFT) with a classical Fast Fourier Transform (FFT) for grayscale image denoising. The QFT pipeline divides the image into 8 × 8 patches, encodes each patch into a six-qubit state, applies a low-pass filter in the frequency domain, and reconstructs the image with the inverse 2D QFT.

The Streamlit app lets you try a sample image or upload your own, add Gaussian or salt-and-pepper noise, and compare the FFT and QFT outputs side by side.

## Experiments

Run each study from the repository root. Each command writes its own CSV to `outputs/project_experiments/`.

- Primary comparison — `python -B -m experiments.benchmark_primary`
- Image-size quality study — `python -B -m experiments.benchmark_image_size`
- Classical FFT vs. simulated QFT timing — `python -B -m experiments.benchmark_fft_qft_timing`

## Demo

- [Watch the demo video on YouTube](https://youtu.be/o9IJbH6I6IY)
- [Try the live Streamlit app](https://thyrak12-image-denoise-qft-app-bvee65.streamlit.app/)
