# Image Denoising with the Quantum Fourier Transform

This project compares a simulated 2D Quantum Fourier Transform (QFT) with a classical Fast Fourier Transform (FFT) for grayscale image denoising. The QFT pipeline divides the image into 8 × 8 patches, encodes each patch into a six-qubit state, applies a low-pass filter in the frequency domain, and reconstructs the image with the inverse 2D QFT.

The Streamlit app lets you try a sample image or upload your own, add Gaussian or salt-and-pepper noise, and compare the FFT and QFT outputs side by side.

## Demo

- [Watch the demo video on YouTube](https://youtu.be/o9IJbH6I6IY)
- [Try the live Streamlit app](https://thyrak12-image-denoise-qft-app-bvee65.streamlit.app/)
