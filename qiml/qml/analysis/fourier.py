from functools import partial
from typing import Callable

import jax.numpy as jnp
import pennylane as qml
from pennylane.fourier import coefficients

from qiml.core.parameters import ModuleParams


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

    @qml.qnode(dev, interface='jax')
    def _q_circ(params, data):
        q_func(data, params)
        return qml.expval(qml.Z(0))

    coeffs = coefficients(
        f=partial(_q_circ, q_params),
        n_inputs=num_qubits,
        degree=1,
        lowpass_filter=True
    )

    return jnp.var(jnp.array(coeffs))
