"""
Module providiing classical model activation functions functionalities.
"""
from typing import Any
from flax import linen as nn


# Dictionary of activation functions
ACT2FN = {
    "relu": nn.relu,
    "leaky_relu": (nn.leaky_relu, {"negative_slope": 0.1}),
    "elu": nn.elu,
    "selu": nn.selu,
    "silu": nn.silu,
    "gelu": nn.gelu,
    "sigmoid": nn.sigmoid,
    "softplus": nn.softplus,
    "tanh": nn.tanh
}


def get_activation(
    activation: str
) -> Any:
    """
    Returns an activation function given a string.

    Parameters
    ----------
    activation : str
        String identifier for the desired activation function.

    Returns
    -------
        Activation function.

    Raises
    ------
    KeyError
        If the specified activation function is not found in the dictionary.
    """
    try:
        module = ACT2FN[activation.lower()]

        if isinstance(module, tuple):
            return module[0](**module[1])
        return module
    except KeyError as e:
        raise KeyError(
            f"Activation function {activation} not found. "
            f"Available options are: {list(ACT2FN.keys())}"
        ) from e
