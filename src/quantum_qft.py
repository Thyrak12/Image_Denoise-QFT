"""
Module: quantum_qft.py
Milestone 4 — Quantum Fourier Transform (QFT) Circuits & Simulation
Team 03 - Quantum Image Denoising Using QFT

This module implements:
1. Native gate-level Quantum Fourier Transform (QFT) circuit builder using
   Hadamard (H) and Controlled Phase (CP) rotation gates.
2. Bit-reversal handling via final SWAP gates.
3. 2D Separable QFT circuit for (8x8) image patches:
   Separates 6 qubits into 3 row qubits and 3 column qubits:
   QFT_2D = QFT_rows (3 qubits) (x) QFT_cols (3 qubits)
4. 1D QFT circuit (6 qubits) for mathematical contrast and comparison.
5. Inverse QFT (IQFT) circuit generation.
6. Statevector simulation and amplitude inspection utilities.
"""

from typing import Tuple, Optional, Union
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT as QiskitLibraryQFT
from qiskit.quantum_info import Statevector


def build_qft_circuit(num_qubits: int,
                      do_swaps: bool = True,
                      name: str = "QFT") -> QuantumCircuit:
    """
    Construct a native gate-level Quantum Fourier Transform (QFT) circuit.
    
    Mathematical Formulation:
    For basis state |j>:
    QFT |j> = (1 / sqrt(2^n)) sum_{k=0}^{2^n-1} exp(2*pi*i*j*k / 2^n) |k>
    
    Circuit Structure:
    - For target qubit i (from n-1 down to 0):
      1. Apply Hadamard gate H to qubit i.
      2. For each control qubit j (from i-1 down to 0):
         Apply controlled-phase rotation CP(theta), where:
         theta = 2*pi / 2^(i - j + 1) = pi / 2^(i - j)
    - Apply SWAP gates between qubit k and qubit (n - 1 - k) for k < n // 2
      to reverse the output bit order.
      
    Args:
        num_qubits: Number of qubits in the register (e.g. 3 for rows/cols, 6 for patch).
        do_swaps: Whether to apply output SWAP gates for standard bit ordering.
        name: Circuit name string.
        
    Returns:
        QuantumCircuit: The constructed QFT circuit.
    """
    qc = QuantumCircuit(num_qubits, name=name)
    
    for i in range(num_qubits - 1, -1, -1):
        qc.h(i)
        for j in range(i - 1, -1, -1):
            # Phase angle theta = 2*pi / 2^(distance + 1) = pi / 2^distance
            distance = i - j
            theta = np.pi / (2 ** distance)
            # Qiskit cp(theta, control_qubit, target_qubit)
            qc.cp(theta, j, i)
            
    if do_swaps:
        for k in range(num_qubits // 2):
            qc.swap(k, num_qubits - 1 - k)
            
    return qc


def build_iqft_circuit(num_qubits: int,
                       do_swaps: bool = True,
                       name: str = "IQFT") -> QuantumCircuit:
    """
    Construct the Inverse Quantum Fourier Transform (IQFT) circuit.
    
    Since QFT is unitary (QFT^dagger * QFT = I), IQFT is the exact
    adjoint (inverse) of the QFT circuit.
    
    Args:
        num_qubits: Number of qubits.
        do_swaps: Whether SWAP gates were included in forward QFT.
        name: Circuit name.
        
    Returns:
        QuantumCircuit: The inverse QFT circuit.
    """
    forward_qft = build_qft_circuit(num_qubits, do_swaps=do_swaps, name=name)
    return forward_qft.inverse()


def build_2d_qft_circuit(qubits_per_dim: int = 3,
                         do_swaps: bool = True) -> QuantumCircuit:
    """
    Construct a true 2D Separable Quantum Fourier Transform circuit for an 8x8 patch.
    
    Mathematical Formulation:
    An 8x8 image patch has 6 qubits:
    - 3 qubits for rows (q5, q4, q3): 2^3 = 8 rows
    - 3 qubits for columns (q2, q1, q0): 2^3 = 8 columns
    
    Because the 2D Fourier transform is separable:
    FFT2D(f(x, y)) = FFT_x(FFT_y(f(x, y)))
    
    The quantum circuit applies:
    QFT_2D = QFT_rows (qubits 3..5) (x) QFT_cols (qubits 0..2)
    
    This preserves the 2D spatial frequency structure, unlike a naive 1D 6-qubit QFT.
    
    Args:
        qubits_per_dim: Number of qubits per spatial axis (default: 3 for 8 pixels).
        do_swaps: Whether to apply bit-reversal SWAP gates.
        
    Returns:
        QuantumCircuit: 6-qubit 2D separable QFT circuit.
    """
    total_qubits = 2 * qubits_per_dim
    qc = QuantumCircuit(total_qubits, name="2D_QFT_8x8")
    
    # 1. 3-qubit QFT for column coordinates (qubits 0, 1, 2)
    qft_cols = build_qft_circuit(qubits_per_dim, do_swaps=do_swaps, name="QFT_cols")
    qc.compose(qft_cols, qubits=list(range(qubits_per_dim)), inplace=True)
    
    # 2. 3-qubit QFT for row coordinates (qubits 3, 4, 5)
    qft_rows = build_qft_circuit(qubits_per_dim, do_swaps=do_swaps, name="QFT_rows")
    qc.compose(qft_rows, qubits=list(range(qubits_per_dim, total_qubits)), inplace=True)
    
    return qc


def build_2d_iqft_circuit(qubits_per_dim: int = 3,
                          do_swaps: bool = True) -> QuantumCircuit:
    """
    Construct the 2D Separable Inverse Quantum Fourier Transform (2D IQFT) circuit.
    
    Args:
        qubits_per_dim: Number of qubits per dimension (3 for 8x8 patch).
        do_swaps: Bit-reversal swap flag.
        
    Returns:
        QuantumCircuit: 6-qubit 2D IQFT circuit.
    """
    forward_2d = build_2d_qft_circuit(qubits_per_dim=qubits_per_dim, do_swaps=do_swaps)
    return forward_2d.inverse()


def build_1d_qft_circuit(num_qubits: int = 6,
                         do_swaps: bool = True) -> QuantumCircuit:
    """
    Construct a 1D QFT circuit over all 6 qubits.
    Used for mathematical contrast against the proper 2D separable transform.
    """
    return build_qft_circuit(num_qubits, do_swaps=do_swaps, name="1D_QFT_6qubits")


def apply_qft_to_amplitudes(amplitudes: np.ndarray,
                            circuit: QuantumCircuit) -> np.ndarray:
    """
    Apply a QFT (or IQFT) circuit to an amplitude vector using statevector simulation:
    |psi_transformed> = U_circuit |psi_input>
    
    Args:
        amplitudes: 64-element complex normalized amplitude array.
        circuit: Qiskit QuantumCircuit.
        
    Returns:
        np.ndarray: 64-element complex array of transformed amplitudes.
    """
    state = Statevector(amplitudes)
    transformed_state = state.evolve(circuit)
    return np.array(transformed_state.data, dtype=np.complex128)


def batch_apply_qft(amplitudes_batch: np.ndarray,
                    circuit: QuantumCircuit) -> np.ndarray:
    """
    Batch applies a QFT circuit across all patches of an image.
    
    Args:
        amplitudes_batch: Array of shape (num_patches, 64).
        circuit: Qiskit QuantumCircuit.
        
    Returns:
        np.ndarray: Array of shape (num_patches, 64) of transformed amplitudes.
    """
    num_patches = len(amplitudes_batch)
    transformed_batch = np.zeros_like(amplitudes_batch, dtype=np.complex128)
    
    for i in range(num_patches):
        transformed_batch[i] = apply_qft_to_amplitudes(amplitudes_batch[i], circuit)
        
    return transformed_batch


def qft_amplitudes_to_2d_spectrum(amplitudes: np.ndarray,
                                  patch_size: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshape 64 transformed QFT amplitudes into an (8x8) frequency matrix and compute
    both the raw and centered magnitude spectrum.
    
    Args:
        amplitudes: 64-element complex QFT amplitudes.
        patch_size: Patch dimension (default: 8).
        
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - complex_spectrum: (8x8) complex frequency components.
            - centered_log_mag: (8x8) centered log-magnitude spectrum log(1 + |F|).
    """
    complex_spectrum = amplitudes.reshape((patch_size, patch_size), order='C')
    centered_spectrum = np.fft.fftshift(complex_spectrum)
    centered_log_mag = np.log1p(np.abs(centered_spectrum))
    return complex_spectrum, centered_log_mag
