"""
Module providing functionalities for feature maps encoding classical
data into quantum states.
"""
from abc import abstractmethod
from itertools import combinations

from typing import Union
from typing import Callable
from typing import Optional

import jax
import pennylane as qml
from jax import numpy as jnp

from qiml.qml.circ.utils import validate_function_args


class FeatureMap:
    """
    Abstract base class for quantum feature maps.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    map_func : Optional[Callable], optional
        Custom mapping function, default is None.
    """
    def __init__(
            self,
            n_qubits: int,
            map_func: Optional[Callable] = None
    ):
        self._n_qubits = n_qubits

        if map_func is None:
            self._map_func = self._set_map_func
        else:
            if not validate_function_args(map_func, ['features']):
                raise ValueError(
                    f"The variational_form function must "
                    f"have the arguments: {['features']}"
                )

            self._map_func = map_func

    @abstractmethod
    def _set_map_func(
            self,
            features: jax.Array
    ) -> None:
        """Abstract method to set the custom mapping function."""
        raise NotImplementedError("Subclasses must implement this method.")

    def apply(
            self,
            features: jax.Array
    ) -> None:
        """Applies the feature map to the given classical features."""
        self._map_func(features=features)


class AngleEmbedding(FeatureMap):
    """
    Quantum feature map using the AngleEmbedding scheme.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    rotation : Optional[str]
        Rotation gate type to be used in the embedding, default is 'X'.
    """
    def __init__(
            self,
            n_qubits: int,
            rotation: Optional[str] = 'X'
    ):
        super().__init__(n_qubits=n_qubits)
        self._rotation = rotation

    def _set_map_func(
            self,
            features: jax.Array
    ) -> None:
        """
        Sets the mapping function for AngleEmbedding.

        Parameters
        ----------
        features : jax.Array
            Input features to be used for the angle embedding.
        """
        def map_func():
            qml.AngleEmbedding(
                features=features,
                wires=range(self._n_qubits),
                rotation=self._rotation
            )
        return map_func()


class AmplitudeEmbedding(FeatureMap):
    """
    Quantum feature map using the AmplitudeEmbedding scheme.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    normalize : Optional[bool]
        Whether to normalize the input features, default is True.
    pad_with : Optional[Union[float, complex]]
        Value to pad the input features with if they do not match the
        required size. The default is 0.0.
    """
    def __init__(
            self,
            n_qubits: int,
            normalize: Optional[bool] = True,
            pad_with: Optional[Union[float, complex]] = 0.0
    ):
        super().__init__(n_qubits=n_qubits)
        self._normalize = normalize
        self._pad_with = pad_with

    def _set_map_func(
            self,
            features: jax.Array
    ) -> None:
        """
        Sets the mapping function for AmplitudeEmbedding.

        Parameters
        ----------
        features : jax.Array
            Input features to be used for the amplitude embedding.
        """
        def map_func():
            qml.AmplitudeEmbedding(
                features=features,
                wires=range(self._n_qubits),
                normalize=self._normalize,
                pad_with=self._pad_with
            )
        return map_func()


class IQPEmbedding(FeatureMap):
    """
    Quantum feature map using the IQPEmbedding scheme.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    n_repeats : Optional[int]
        Number of times the embedding circuit is repeated, default is 1.
    """
    def __init__(
            self,
            n_qubits: int,
            n_repeats: Optional[int] = 1
    ):
        super().__init__(n_qubits=n_qubits)
        self._n_repeats = n_repeats

    def _set_map_func(
            self,
            features: jax.Array
    ) -> None:
        """
        Sets the mapping function for IQPEmbedding.

        Parameters
        ----------
        features : jax.Array
            Input features to be used for the IQP embedding.
        """
        def map_func():
            qml.IQPEmbedding(
                features=features,
                wires=range(self._n_qubits),
                n_repeats=self._n_repeats
            )
        return map_func()


class ZZFeatureMap(FeatureMap):
    """
    Quantum feature map using the ZZFeatureMap scheme.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the quantum circuit.
    """
    def __init__(
            self,
            n_qubits: int
    ):
        super().__init__(n_qubits=n_qubits)

    def _verify_data_dims(
            self,
            features: jax.Array
    ) -> None:
        """
        Verifies the dimensions of the input features.

        Parameters
        ----------
        features : jax.Array
            Input features to be verified.

        Raises
        ------
        ValueError
            If the dimensions of the input features are not valid.
        """
        if features.shape[-1] > self._n_qubits:
            raise ValueError(
                f"Features must be of length {self._n_qubits} or "
                f"less, got length {features.shape[-1]}."
            )

    def _set_map_func(
            self,
            features: jax.Array
    ) -> None:
        """
        Sets the mapping function for ZZFeatureMap.

        Parameters
        ----------
        features : jax.Array
            Input features to be used for the ZZ feature map.
        """
        _batched = qml.math.ndim(features) > 1
        self._verify_data_dims(features)

        def map_func():
            n_load = min(features.shape[-1], self._n_qubits)
            for i in range(n_load):
                feature_i = features[:, i] if _batched else features[i]

                qml.Hadamard(wires=[i])
                qml.RZ(2.0 * feature_i, wires=[i])

            for q0, q1 in list(combinations(range(n_load), 2)):
                f_q0 = features[:, q0] if _batched else features[q0]
                f_q1 = features[:, q1] if _batched else features[q1]

                qml.CZ(wires=[q0, q1])
                qml.RZ(2.0 * (jnp.pi - f_q0) * (jnp.pi - f_q1), wires=[q1])
                qml.CZ(wires=[q0, q1])
        return map_func()
