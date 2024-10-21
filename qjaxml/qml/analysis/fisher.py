"""
Module providing Fisher Information Matrix functionalities.
"""
from functools import partial

from typing import Tuple
from typing import Optional
from typing import List
from typing import Dict
from typing import Union

import jax
import jax.numpy as jnp
from jaxlib.xla_extension import Device

import seaborn as sns
import matplotlib.pyplot as plt

from qjaxml.core.modules import ModuleType
from qjaxml.core.modules import ClassicalModule
from qjaxml.core.modules import QuantumModule
from qjaxml.core.modules import HybridModule

from qjaxml.core.state import QuantumModuleState as QState
from qjaxml.core.state import HybridModuleState as HState
from qjaxml.core.parameters import ModuleParams
from qjaxml.core.parameters import BatchStats

from qjaxml.utils.mixed_precision import DEFAULT_AMP_POLICY
from qjaxml.utils.logging import Logger

logger = Logger("fisher.py")

# pylint: disable=E1101


class FisherInformationMatrix:
    """
    Class encapsulating computation of the Fisher Information Matrix (FIM)
    for the fully quantum modules and quantum components in hybrid modules.

    Reference:
        Abbas et al., "The power of quantum neural networks."
        <https://arxiv.org/pdf/2011.00027.pdf>

    Parameters
    ----------
    module : Union[QuantumModule, HybridModule]
        The module for which to comput Fisher Information Matrix.
    data : jax.Array
        The data on which to compute the Fisher Information Matrix.
    jax_device : Optional[Device]
        The device on which to run the computations.
    """
    def __init__(
        self,
        module: Union[QuantumModule, HybridModule],
        data: jax.Array,
        jax_device: Optional[Device] = jax.devices("cuda")[0]
    ) -> None:
        if isinstance(module, ClassicalModule):
            raise AttributeError(
                "Fisher Information Matrix can only be  computed for "
                "quantum modules and quantum components of hybrid modules."
            )

        self._module = module
        self._device = jax_device

        # Put data to the target device
        self._data = jax.device_put(data, jax_device)

        # Compute the FIM and its statistics
        self._fim, self._stats = self._compute_fisher_matrix()

    @partial(jax.jit, static_argnums=0)
    def _compute_q_proba_and_grads(
        self,
        x: jax.Array,
        params: ModuleParams
    ) -> Tuple[jax.Array]:
        """
        Compute quantum module output probabilities and their gradients.

        Parameters
        ----------
        x : jax.Array
            Input data.
        params : ModuleParams
            Quantum model parameters.

        Returns
        -------
        proba : jax.Array
            Model output probabilities.
        proba_d : jax.Array
            Derivatives of probabilities with respect to model parameters.
        """
        # Compute model output probabilities
        proba = self._module(
            params=params,  x=x, return_probs=True)

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d = jax.jacfwd(
            self._module, argnums=(0,)
        )(params, x, True)

        # Ravel gradients and concatenate into a single array
        flat_grads, _ = jax.tree_util.tree_flatten(proba_d)
        proba_d = jnp.concatenate([jnp.ravel(g) for g in flat_grads])

        return proba, proba_d

    @partial(jax.jit, static_argnums=0)
    def _compute_h_proba_and_grads(
        self,
        x: jax.Array,
        params: ModuleParams,
        batch_stats: BatchStats
    ) -> Tuple[jax.Array]:
        """
        Compute hybrid module output probabilities and their gradients.

        Parameters
        ----------
        x : jax.Array
            Input data.
        params : ModuleParams
            Hybrid model parameters.
        batch_stats : BatchStats
            Batch statistics for classical components.

        Returns
        -------
        proba : jax.Array
            Model output probabilities.
        proba_d : jax.Array
            Derivatives of probabilities with respect to model parameters.
        """
        # Compute model output probabilities
        proba, _ = self._module(
            params=params,
            batch_stats=batch_stats,
            x=x,
            c_training=False,
            q_return_probs=True
        )

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d, _ = jax.jacfwd(
            self._module, argnums=(0,)
        )(params, batch_stats, x, False, True)

        # Ravel gradients and concatenate into a single array
        flat_grads, _ = jax.tree_util.tree_flatten(
            proba_d[0][self._module.q_indices])
        proba_d = jnp.concatenate([jnp.ravel(g) for g in flat_grads])

        return proba, proba_d

    @partial(jax.jit, static_argnums=0)
    def _fisher_matrix(
        self,
        x: jax.Array,
        params: ModuleParams,
        batch_stats: BatchStats
    ) -> jax.Array:
        """
        Compute the Fisher Information Matrix for a single data point.

        Parameters
        ----------
        x : jax.Array
            Input data.
        params : ModuleParams
            Module parameters.
        batch_stats : BatchStats
            Batch statistics for classical components in hybrid module.

        Returns
        -------
        jax.Array
            The Fisher Information Matrix.
        """
        if self._module.module_type == ModuleType.QUANTUM:
            proba, proba_d = self._compute_q_proba_and_grads(
                x=x, params=params)
        else:
            proba, proba_d = self._compute_h_proba_and_grads(
                x=x, params=params, batch_stats=batch_stats)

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

    @partial(jax.jit, static_argnums=0)
    def _norm_fisher(
        self,
        matrix: jax.Array,
        epsilon: jax.Array = jnp.array(1e-12)
    ) -> jax.Array:
        """
        Normalize a matrix to be a positive matrix with elements
        summing to 1.

        Parameters
        ----------
        matrix : jax.Array
            The FIM to be normalized.

        Returns
        -------
        jax.Array
            The normalized FIM.

        Notes
        -----
        If any element in FIM is negative, the normalization process shifts the
        entire matrix such that the minimum value becomes non-negative.
        """
        non_negative = jnp.where(
            matrix < 0,
            matrix - jnp.min(matrix),
            matrix + jnp.abs(jnp.min(matrix))
        )
        sum_non_negative = jnp.sum(non_negative)

        # Ensure that sum is not zero
        non_zero_sum = jax.lax.cond(
            sum_non_negative == 0,
            lambda _: sum_non_negative + epsilon,
            lambda _: sum_non_negative,
            None
        )

        return non_negative / non_zero_sum

    def _matrix_statistics(
        self,
        matrices: List[jax.Array]
    ) -> Dict[str, jax.Array]:
        """
        Compute statistics for a list of FIMs.

        Parameters
        ----------
        matrices : List[jax.Array]
            A list of FIMs to compute statistics on.

        Returns
        -------
        Dict[str, jax.Array]
            A dictionary containing the following statistics:
            - 'trace': The mean of the normalized traces.
            - 'diag_var': The mean of the normalized variances of the
                          diagonals.
            - 'entropy': The Shannon entropy of the matrix
        """
        def _scale(arr: jax.Array) -> jax.Array:
            """Normalize an array to the range [0, 1]."""
            arr = jnp.array(arr)
            _min, _max = jnp.min(arr), jnp.max(arr)

            # Check if _min and _max are the same
            if _min == _max:
                return arr

            return (arr - _min) / (_max - _min)

        def _compute_stats(matrix: jax.Array) -> jax.Array:
            """Compute statistics for a single matrix."""
            matrix = self._norm_fisher(matrix)

            # Comput the trace
            t = jnp.trace(matrix)

            # Compute the variance of diagonal
            v = jnp.var(jnp.diagonal(matrix))

            # Compute the entropy
            eigvals = jnp.maximum(
                jax.scipy.linalg.eigh(matrix, eigvals_only=True), 1e-10)
            probas = eigvals / jnp.sum(eigvals)
            e = -jnp.sum(probas * jnp.log(probas))

            return t, v, e

        # Run vectorized computation
        ts, vs, es = jax.vmap(
            _compute_stats, in_axes=(0,))(jnp.stack(matrices))

        return {
            'trace': jnp.nanmean(_scale(ts)),
            'diag_var': jnp.nanmean(_scale(vs)),
            'entropy': jnp.nanmean(_scale(es))
        }

    def _init_parameters(self) -> List[ModuleParams]:
        """
        Initialize parameters for the quantum module for each data set.

        Returns
        -------
        parameters : List[ModuleParams]
            A lists of `ModuleParams` objects and `BatchStats` objects
            containing the initialized parameters and batch statistics
            for each data point in `self._data`.
        """
        random_seed = 0

        parameters = []
        batch_statistics = []
        for _ in range(self._data.shape[0]):
            if self._module.module_type == ModuleType.QUANTUM:
                params, random_seed = QState.init_parameters(
                    module=self._module, random_seed=random_seed)
                batch_statistics.append(BatchStats(params=None))
            else:
                params, batch_stats, random_seed = HState.init_parameters(
                    module=self._module,
                    random_seed=random_seed,
                    amp_policy=DEFAULT_AMP_POLICY
                )
                batch_statistics.append(batch_stats)
            parameters.append(params)

        return parameters, batch_statistics

    def _compute_fisher_matrix(self) -> jax.Array:
        """
        Compute the Fisher Information Matrix for the entire dataset.

        Returns
        -------
        jax.Array
            The averaged Fisher Information Matrix.
        """
        # Initiate the parameters and put them to the target device
        params, batch_stats = self._init_parameters()
        params = jax.device_put(params, self._device)
        batch_stats = jax.device_put(batch_stats, self._device)

        # Compute FIM matrices for each parameters and data sets
        matrices = jnp.array([
            self._fisher_matrix(x, p, bs)
            for x, p, bs in zip(self._data, params, batch_stats)
        ])

        # Compute mean statistics of the matrices
        stats = self._matrix_statistics(matrices)

        # Return averaged matrix and statistics
        return jnp.mean(matrices, axis=0), stats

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
            return self._norm_fisher(self._fim)
        return self._fim

    def get_stats(self):
        """Return the statistics of the FIM."""
        return self._stats

    def plot_matrix(self) -> None:
        """
        Plots the Fisher Information Matrix (FIM).
        """
        norm_matrix = self.get_matrix(normalize=True)
        sns.heatmap(norm_matrix, cmap="Greens", linewidths=0.8, annot=False)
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
