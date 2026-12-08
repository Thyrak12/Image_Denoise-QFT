""" Quantum Fourier Transform (QFT) Circuits & Simulation

This module implements:
1. Native gate-level Quantum Fourier Transform (QFT) circuit builder using Hadamard (H) and Controlled Phase (CP) rotation gates.
2. Bit-reversal handling via final SWAP gates.
3. 2D Separable QFT circuit for (8x8) image patches:
   - Separates 6 qubits into 3 row qubits and 3 column qubits:
   - QFT_2D = QFT_rows (3 qubits) (x) QFT_cols (3 qubits)
4. 1D QFT circuit (6 qubits) for mathematical contrast and comparison.
5. Inverse QFT (IQFT) circuit generation.
6. Statevector simulation and amplitude inspection utilities.
"""

from typing import Tuple, Optional, Union
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT as QiskitLibraryQFT
from qiskit.quantum_info import Statevector


def build_qft_circuit(num_qubits: int, do_swaps: bool = True, name: str = "QFT") -> QuantumCircuit:
    """ Construct a native gate-level Quantum Fourier Transform (QFT) circuit. """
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


def build_iqft_circuit(num_qubits: int, do_swaps: bool = True, name: str = "IQFT") -> QuantumCircuit:
    """ Construct the Inverse Quantum Fourier Transform (IQFT) circuit. """
    forward_qft = build_qft_circuit(num_qubits, do_swaps=do_swaps, name=name)
    return forward_qft.inverse()


def build_2d_qft_circuit(qubits_per_dim: int = 3,
                         do_swaps: bool = True) -> QuantumCircuit:
    """ Construct a true 2D Separable Quantum Fourier Transform circuit for an 8x8 patch. """
    total_qubits = 2 * qubits_per_dim
    qc = QuantumCircuit(total_qubits, name="2D_QFT_8x8")
    
    # 1. 3-qubit QFT for column coordinates (qubits 0, 1, 2)
    qft_cols = build_qft_circuit(qubits_per_dim, do_swaps=do_swaps, name="QFT_cols")
    qc.compose(qft_cols, qubits=list(range(qubits_per_dim)), inplace=True)
    
    # 2. 3-qubit QFT for row coordinates (qubits 3, 4, 5)
    qft_rows = build_qft_circuit(qubits_per_dim, do_swaps=do_swaps, name="QFT_rows")
    qc.compose(qft_rows, qubits=list(range(qubits_per_dim, total_qubits)), inplace=True)
    
    return qc


def build_2d_iqft_circuit(qubits_per_dim: int = 3, do_swaps: bool = True) -> QuantumCircuit:
    """ Construct the 2D Separable Inverse Quantum Fourier Transform (2D IQFT) circuit. """
    forward_2d = build_2d_qft_circuit(qubits_per_dim=qubits_per_dim, do_swaps=do_swaps)
    return forward_2d.inverse()


def build_1d_qft_circuit(num_qubits: int = 6, do_swaps: bool = True) -> QuantumCircuit:
    """ Construct a 1D QFT circuit over all 6 qubits.
        Used for mathematical contrast against the proper 2D separable transform.
    """
    return build_qft_circuit(num_qubits, do_swaps=do_swaps, name="1D_QFT_6qubits")


def apply_qft_to_amplitudes(amplitudes: np.ndarray, circuit: QuantumCircuit) -> np.ndarray:
    """ Apply a QFT (or IQFT) circuit to an amplitude vector using statevector simulation """
    state = Statevector(amplitudes)
    transformed_state = state.evolve(circuit)
    return np.array(transformed_state.data, dtype=np.complex128)


def batch_apply_qft(amplitudes_batch: np.ndarray, circuit: QuantumCircuit) -> np.ndarray:
    """ Batch applies a QFT circuit across all patches of an image. """
    num_patches = len(amplitudes_batch)
    transformed_batch = np.zeros_like(amplitudes_batch, dtype=np.complex128)
    
    for i in range(num_patches):
        transformed_batch[i] = apply_qft_to_amplitudes(amplitudes_batch[i], circuit)
        
    return transformed_batch


def qft_amplitudes_to_2d_spectrum(amplitudes: np.ndarray, patch_size: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """ Reshape 64 transformed QFT amplitudes into an (8x8) frequency matrix and compute both the raw and centered magnitude spectrum. """
    complex_spectrum = amplitudes.reshape((patch_size, patch_size), order='C')
    centered_spectrum = np.fft.fftshift(complex_spectrum)
    centered_log_mag = np.log1p(np.abs(centered_spectrum))
    return complex_spectrum, centered_log_mag
