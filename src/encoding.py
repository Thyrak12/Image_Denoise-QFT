"""
Module: encoding.py
Milestone 3 — Quantum Image Amplitude Encoding
Team 03 - Quantum Image Denoising Using QFT

This module provides functions to:
1. Normalize a 64-element patch vector into valid quantum state amplitudes:
   |psi> = sum_{i=0}^{63} a_i |i>  where  sum |a_i|^2 = 1
2. Store the patch Euclidean norm N = ||v||_2 to enable exact spatial reconstruction.
3. Handle edge cases (such as all-zero / pure black patches).
4. Construct valid Qiskit Statevector objects and initialize QuantumCircuit objects.
5. Validate quantum state validity, normalization, and phase constraints.
6. Decode quantum state amplitudes back to spatial pixel values:
   v_i = N * a_i
"""

from typing import Tuple, Optional, Union
import numpy as np
from qiskit.quantum_info import Statevector
from qiskit import QuantumCircuit


def calculate_patch_norm(vector: np.ndarray) -> float:
    """
    Compute the Euclidean L2 norm of a vector:
    ||v||_2 = sqrt(sum(v_i^2))
    
    Args:
        vector: 1D array of pixel values.
        
    Returns:
        float: L2 norm.
    """
    return float(np.linalg.norm(vector))


def normalize_patch_amplitudes(vector: np.ndarray,
                               epsilon: float = 1e-12) -> Tuple[np.ndarray, float]:
    """
    Normalize a 64-element pixel intensity vector into valid quantum state amplitudes.
    
    Mathematical formula:
    a_i = v_i / ||v||_2
    
    Edge-case handling for zero-norm (all black / zero) patches:
    If ||v||_2 < epsilon, returns a default ground state amplitude vector
    [1.0, 0, ..., 0] with norm = 0.0, so that decoding (0.0 * a_i) cleanly
    reconstructs the exact zero patch without divide-by-zero errors.
    
    Args:
        vector: 1D array of 64 pixel values.
        epsilon: Threshold for detecting all-zero patches.
        
    Returns:
        Tuple[np.ndarray, float]:
            - amplitudes: 64-element 1D array satisfying sum(|a_i|^2) = 1.0.
            - norm: The scalar norm ||v||_2 needed for classical reconstruction.
    """
    norm = calculate_patch_norm(vector)
    
    if norm < epsilon:
        # Uniform ground state |000000>
        amplitudes = np.zeros(len(vector), dtype=np.complex128)
        amplitudes[0] = 1.0 + 0.0j
        return amplitudes, 0.0
        
    amplitudes = (vector / norm).astype(np.complex128)
    return amplitudes, norm


def decode_patch_amplitudes(amplitudes: Union[np.ndarray, Statevector],
                            norm: float) -> np.ndarray:
    """
    Reconstruct spatial pixel values from quantum amplitudes and the stored norm:
    v_i = norm * Re(a_i)
    
    Args:
        amplitudes: 64-element array of quantum amplitudes (or Qiskit Statevector).
        norm: The scalar L2 norm preserved from the encoding stage.
        
    Returns:
        np.ndarray: 64-element reconstructed spatial vector.
    """
    if isinstance(amplitudes, Statevector):
        amps = np.array(amplitudes.data)
    else:
        amps = np.asarray(amplitudes)
        
    # In amplitude encoding, physical pixel intensities correspond to the real part
    reconstructed_vector = norm * np.real(amps)
    return reconstructed_vector


def create_quantum_state(amplitudes: np.ndarray) -> Statevector:
    """
    Construct a verified Qiskit Statevector object from normalized amplitudes.
    
    Args:
        amplitudes: 64-element complex or float array satisfying sum(|a_i|^2) = 1.
        
    Returns:
        Statevector: Qiskit Statevector object for 6 qubits.
        
    Raises:
        ValueError: If length is not 64 (2^6) or normalization is invalid.
    """
    if len(amplitudes) != 64:
        raise ValueError(f"Expected 64 amplitudes for 6 qubits, got {len(amplitudes)}.")
        
    # Verify normalization within numerical tolerance
    norm_sq = np.sum(np.abs(amplitudes)**2)
    if not np.isclose(norm_sq, 1.0, atol=1e-6):
        raise ValueError(f"Invalid quantum state: sum of squared amplitudes is {norm_sq:.6f} != 1.0")
        
    return Statevector(amplitudes)


def create_encoding_circuit(amplitudes: np.ndarray, num_qubits: int = 6) -> QuantumCircuit:
    """
    Construct a Qiskit QuantumCircuit initialized with the given amplitudes.
    
    Args:
        amplitudes: 64-element normalized amplitude vector.
        num_qubits: Number of qubits (default: 6 for 2^6 = 64 pixels).
        
    Returns:
        QuantumCircuit: Initialized 6-qubit quantum circuit.
    """
    qc = QuantumCircuit(num_qubits, name="AmpEncoding")
    qc.initialize(amplitudes, range(num_qubits))
    return qc


def encode_image_patches(patches: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batch encodes all patches of an image into normalized quantum amplitude vectors.
    
    Args:
        patches: Array of shape (num_patches, 8, 8).
        
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - amplitudes_batch: Array of shape (num_patches, 64) with sum(|a_i|^2) = 1.
            - norms_batch: Array of shape (num_patches,) storing each patch's L2 norm.
    """
    num_patches = len(patches)
    amplitudes_batch = np.zeros((num_patches, 64), dtype=np.complex128)
    norms_batch = np.zeros(num_patches, dtype=np.float64)
    
    for i in range(num_patches):
        flat_vec = patches[i].flatten(order='C')
        amps, norm = normalize_patch_amplitudes(flat_vec)
        amplitudes_batch[i] = amps
        norms_batch[i] = norm
        
    return amplitudes_batch, norms_batch


def decode_image_patches(amplitudes_batch: np.ndarray,
                         norms_batch: np.ndarray,
                         patch_size: int = 8) -> np.ndarray:
    """
    Batch decodes quantum amplitude vectors back into an array of 2D patches.
    
    Args:
        amplitudes_batch: Array of shape (num_patches, 64).
        norms_batch: Array of shape (num_patches,).
        patch_size: Square patch dimension (default: 8).
        
    Returns:
        np.ndarray: Array of shape (num_patches, patch_size, patch_size).
    """
    num_patches = len(amplitudes_batch)
    patches = np.zeros((num_patches, patch_size, patch_size), dtype=np.float64)
    
    for i in range(num_patches):
        vec = decode_patch_amplitudes(amplitudes_batch[i], norms_batch[i])
        patches[i] = vec.reshape((patch_size, patch_size), order='C')
        
    return patches
