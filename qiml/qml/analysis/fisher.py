"""
Module providing Fisher Information Matrix functionalities.
"""
from functools import partial
from typing import Tuple
from typing import Optional

import jax
import jax.numpy as jnp
from scipy.special import logsumexp

import seaborn as sns
import matplotlib.pyplot as plt

from qiml.core.model import ModelType
from qiml.core.state import QuantumModelState
from qiml.utils.logging import Logger

logger = Logger("fisher.py")


class FisherInformationMatrix:
    """
    Class encapsulating computation of the Fisher Information Matrix (FIM)
    for the quantum models.

    Reference:
        Abbas et al., "The power of quantum neural networks."
        <https://arxiv.org/pdf/2011.00027.pdf>

    Parameters
    ----------
    model_state : QuantumModelState
        The state of the model, containing model type and parameters.
    data : jax.Array
        The data on which to compute the Fisher Information Matrix.
    """
    def __init__(
        self,
        model_state: QuantumModelState,
        data: jax.Array
    ) -> None:
        if model_state.model_type != ModelType.QUANTUM:
            raise ValueError(
                "Currently Fisher Information Matrix can only be "
                "computed for quantum models."
            )

        self._model_state = model_state
        self._data = data
        self._fim = self._compute_fisher_matrix()

    @partial(jax.jit, static_argnums=0)
    def _compute_proba_and_grads(
        self,
        x: jax.Array,
        q_params: jax.Array
    ) -> Tuple[jax.Array]:
        """
        Compute model output probabilities and their gradients.

        Parameters
        ----------
        x : jax.Array
            Input data.
        q_params : jax.Array
            Quantum model parameters.

        Returns
        -------
        proba : jax.Array
            Model output probabilities.
        proba_d : jax.Array
            Derivatives of probabilities with respect to model parameters.
        """
        # Compute model output probabilities
        proba = self._model_state.q_module.forward_pass(
            q_params=q_params,  x=x, return_probs=True)

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d = jax.jacfwd(
            self._model_state.q_module, argnums=(0,)
        )(q_params, x, True)

        return proba, proba_d

    @partial(jax.jit, static_argnums=0)
    def _fisher_matrix(
        self,
        x: jax.Array,
        q_params: jax.Array
    ) -> jax.Array:
        """
        Compute the Fisher Information Matrix for a single data point.

        Parameters
        ----------
        x : jax.Array
            Input data.
        q_params : jax.Array
            Quantum model parameters.

        Returns
        -------
        jax.Array
            The Fisher Information Matrix.
        """
        proba, proba_d = self._compute_proba_and_grads(
            x=x, q_params=q_params)

        # Exclude zero values and calculate 1 / proba
        non_zeros_proba = jnp.where(
            proba > 0, proba, jnp.ones_like(proba))
        one_over_proba = jnp.where(
            proba > 0, jnp.ones_like(proba), jnp.zeros_like(proba))
        one_over_proba = one_over_proba / non_zeros_proba

        # Cast, reshape, and transpose matrix to get (n_params, n_params) array
        proba_d = jnp.asarray(proba_d, dtype=proba.dtype)
        proba_d = jnp.reshape(proba_d, shape=(len(proba), -1))

        # Compute the fisher matrix
        return (proba_d.T * one_over_proba) @ proba_d

    def _compute_fisher_matrix(self) -> jax.Array:
        """
        Compute the Fisher Information Matrix for the entire dataset.

        Returns
        -------
        jax.Array
            The averaged Fisher Information Matrix.
        """
        # Compute the batch of the model parameters
        q_params = []
        for _ in range(self._data.shape[0]):
            self._model_state = self._model_state.sample_parameters()
            q_params.append(self._model_state.q_params)
        q_params = jnp.array(q_params)

        # Apply the computation across batches
        matrices = jax.vmap(
            self._fisher_matrix, in_axes=(0, 0)
        )(self._data, q_params)

        # Return averaged matrix
        return jnp.mean(matrices, axis=0)

    def get_matrix(
        self,
        normalize: Optional[bool] = True
    ) -> jax.Array:
        """
        Retrieve the Fisher Information Matrix.

        Parameters
        ----------
        normalize : Optional[bool]
            Whether to normalize the Fisher Information Matrix,
            default is True.

        Returns
        -------
        jax.Array
            The Fisher Information Matrix, optionally normalized.
        """
        if normalize:
            non_negative = jnp.where(
                self._fim < 0,
                self._fim - jnp.min(self._fim),
                self._fim + jnp.abs(jnp.min(self._fim))
            )
            return non_negative / jnp.sum(non_negative)
        return self._fim

    def get_effective_dimension(self) -> float:
        """
        Compute the effective dimension of the model.

        Reference:
            Abbas et al., "The power of quantum neural networks."
            <https://arxiv.org/pdf/2011.00027.pdf>

        Returns
        -------
        float
            The effective dimension of the model.
        """
        dataset_size = jnp.array(self._data.shape[0])
        norm_matrix = len(self._fim) * self._fim / jnp.trace(self._fim)

        # Matrix of which determinant will be calculated incorporating FIM
        fim_mod = norm_matrix * dataset_size / (
            2 * jnp.pi * jnp.log(dataset_size))
        one_plus_fmod = jnp.eye(len(norm_matrix)) + fim_mod

        # Take logarithm of the determinant
        det_log = jnp.linalg.slogdet(one_plus_fmod)[1] / 2

        # Compute effective dimension
        numerator = logsumexp(det_log, axis=None) - jnp.log(len(norm_matrix))
        denominator = jnp.log(dataset_size / (
            2 * jnp.pi * jnp.log(dataset_size)))

        effective_dims = jnp.squeeze(2 * numerator / denominator)
        effective_dims = effective_dims / self._model_state.num_parameters

        return float(effective_dims)

    def plot_matrix(self) -> None:
        """
        Plots the Fisher Information Matrix (FIM).
        """
        norm_matrix = self.get_matrix(normalize=True)
        sns.heatmap(norm_matrix, cmap="Greens", linewidths=0.8, annot=True)
        plt.show()

    def plot_spectrum(self) -> None:
        """
        Plots a histogram of the eigenvalues of the Fisher Information
        Matrix (FIM). This method calculates the eigenvalues of the FIM
        and displays their distribution as a histogram, providing insight
        into the spectrum of the FIM.
        """
        eigenvalues = jnp.linalg.eigvalsh(self._fim)
        sns.histplot(eigenvalues, bins=len(eigenvalues), kde=False, alpha=0.85)
        plt.title("Histogram of the FIM eigenvalues")
        plt.xlabel("Eigenvalue")
        plt.ylabel("Frequency")
        plt.show()
