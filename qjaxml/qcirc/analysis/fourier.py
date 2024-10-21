"""
Module providing fourier expressivity funcitonalities.
"""
from functools import partial
from itertools import product

from typing import Tuple
from typing import Optional
from typing import Union
from typing import Callable

import jax
import numpy as np
import pennylane as qml
from qjaxml.core.parameters import ModuleParams


def _coefficients_no_filter(
    func: Callable,
    degree: Union[int, Tuple[int]],
) -> np.ndarray:
    """
    Compute the Fourier coefficients of a function without applying
    a lowpass filter.

    Parameters
    ----------
    func : Callable
        The function to discretize. It should accept an array of inputs
        and return a scalar output.
    degree : int or tuple of int
        The degree(s) of the Fourier expansion. If a single integer is
        provided, it is applied to all dimensions.

    Returns
    -------
    np.ndarray
        The Fourier coefficients of the function as a NumPy array.
    """
    degree = np.array(degree)

    # Number of integer values for the indices
    # n_i = -degree_i,...,0,...,degree_i
    k = 2 * degree + 1

    # Create generator for indices nvec = (n1, ..., nN),
    # ranging from (-d1,...,-dN) to (d1,...,dN)
    n_ranges = [np.arange(-d, d + 1) for d in degree]
    nvecs = product(*(n_ranges))

    # Now we will collect the discretized values of function f
    spacing = (2 * np.pi) / k
    f_discrete = np.zeros(shape=tuple(k))
    for nvec in nvecs:
        sampling_point = spacing * np.array(nvec)
        # Fill discretized function array with value of f at inputs
        f_discrete[nvec] = func(sampling_point)

    return np.fft.fftn(f_discrete) / f_discrete.size


def coefficients(
    func: Callable,
    n_inputs: int,
    degree: Union[int, Tuple[int]],
    lowpass_filter: Optional[bool] = False
) -> np.ndarray:
    """
    Compute the Fourier coefficients of a function with optional
    lowpass filtering.

    Parameters
    ----------
    func : Callable
        The function to discretize. It should accept an array of
        inputs and return a scalar output.
    n_inputs : int
        The number of inputs (dimensions) of the function.
    degree : int or tuple of int
        The degree(s) of the Fourier expansion. If a single integer
        is provided, it is applied to all dimensions.
    lowpass_filter : bool, optional
        If True, applies a lowpass filter by truncating the higher
        frequency components, default is False.

    Returns
    -------
    np.ndarray
        The Fourier coefficients of the function as a NumPy array. The
        shape of the array is determined by the degree(s) specified.
    """
    if isinstance(degree, int):
        degree = (degree,) * n_inputs
    elif len(degree) != n_inputs:
        raise ValueError(
            "If multiple degrees are provided, their number has "
            "to match n_inputs."
        )

    if not lowpass_filter:
        return _coefficients_no_filter(func, degree)

    filter_threshold = tuple(2 * d for d in degree)

    # Compute the fft of the function at 2x the specified degree
    unfiltered_coeffs = _coefficients_no_filter(func, filter_threshold)

    # Shift the frequencies so that the 0s are at the centre
    shifted_unfiltered_coeffs = np.fft.fftshift(unfiltered_coeffs)

    # Prepare slices for filtering
    slices = [slice(None)] * n_inputs
    for axis in range(n_inputs):
        num_excess = filter_threshold[axis] - degree[axis]
        slices[axis] = slice(num_excess, filter_threshold[axis] - num_excess)

    # Apply the slices to get the filtered coefficients
    shifted_filtered_coeffs = shifted_unfiltered_coeffs[tuple(slices)]

    # Shift everything back into "normal" fft ordering
    filtered_coeffs = np.fft.ifftshift(shifted_filtered_coeffs)

    # Compute the FFT of the filtered coefficients directly
    return np.fft.fftn(filtered_coeffs)


def fourier_expressivity(
    q_func: Callable,
    q_params: ModuleParams,
    num_qubits: int
) -> float:
    """
    Compute the Fourier expressivity of a quantum function.

    The Fourier expressivity is defined as the variance of the first-order
    Fourier coefficients of the quantum function. This metric provides insight
    into the expressivity of the quantum function in terms of its ability to
    represent different frequency components.

    Parameters
    ----------
    q_func : Callable
        The quantum function that takes in data and parameters and applies
        quantum operations to a quantum circuit.

    q_params : ModuleParams
        The parameters of the quantum function, which will be passed to
        `q_func`.

    num_qubits : int
        The number of qubits in the quantum circuit.

    Returns
    -------
    float
        The variance of the first-order Fourier coefficients of the quantum
        function, which quantifies the Fourier expressivity.
    """
    dev = qml.device('default.qubit', wires=num_qubits)

    @jax.jit
    @qml.qnode(dev, interface='jax')
    def _q_circ(params, data):
        q_func(data, params)
        return qml.expval(qml.Z(0))

    return np.var(coefficients(
        func=partial(_q_circ, q_params),
        n_inputs=num_qubits,
        degree=1,
        lowpass_filter=False
    ))
