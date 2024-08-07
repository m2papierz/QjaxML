"""
Module providing Fisher Information Matrix functionalities.
"""
from functools import partial
from typing import Tuple
from typing import Optional
from typing import List
from typing import Dict

import jax
import jax.numpy as jnp
from jaxlib.xla_extension import Device
from jax.scipy.special import logsumexp

import seaborn as sns
import matplotlib.pyplot as plt

from qiml.core.state import QuantumModule
from qiml.core.parameters import QuantumParams
from qiml.qml.circ.ansatz import SimplifiedTwoDesign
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
    q_module : QuantumModule
        ...
    data : jax.Array
        The data on which to compute the Fisher Information Matrix.
    """
    def __init__(
        self,
        q_module: QuantumModule,
        data: jax.Array,
        jax_device: Optional[Device] = jax.devices("cuda")[0]
    ) -> None:
        if not isinstance(q_module, QuantumModule):
            raise AttributeError(
                "Currently Fisher Information Matrix can only be "
                "computed for quantum models."
            )

        self._q_module = q_module
        self._device = jax_device

        # Put data to the target device
        self._data = jax.device_put(data, jax_device)

        # Compute the FIM and its statistics
        self._fim, self._stats = self._compute_fisher_matrix()

    @partial(jax.jit, static_argnums=0)
    def _compute_proba_and_grads(
        self,
        x: jax.Array,
        q_params: QuantumParams
    ) -> Tuple[jax.Array]:
        """
        Compute model output probabilities and their gradients.

        Parameters
        ----------
        x : jax.Array
            Input data.
        q_params : QuantumParams
            Quantum model parameters.

        Returns
        -------
        proba : jax.Array
            Model output probabilities.
        proba_d : jax.Array
            Derivatives of probabilities with respect to model parameters.
        """
        # Compute model output probabilities
        proba = self._q_module.forward_pass(
            q_params=q_params,  x=x, return_probs=True)

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d = jax.jacfwd(
            self._q_module, argnums=(0,)
        )(q_params, x, True)

        return proba, proba_d

    @partial(jax.jit, static_argnums=0)
    def _fisher_matrix(
        self,
        x: jax.Array,
        q_params: QuantumParams
    ) -> jax.Array:
        """
        Compute the Fisher Information Matrix for a single data point.

        Parameters
        ----------
        x : jax.Array
            Input data.
        q_params : QuantumParams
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

        # Ravel gradients and concatenate into a single array
        flat_grads, _ = jax.tree_util.tree_flatten(proba_d)
        proba_d = jnp.concatenate([jnp.ravel(g) for g in flat_grads])

        # Cast, reshape, and transpose matrix to get (n_params, n_params) array
        proba_d = jnp.asarray(proba_d, dtype=proba.dtype)
        proba_d = jnp.reshape(proba_d, shape=(len(proba), -1))

        # Compute the fisher matrix
        return (proba_d.T * one_over_proba) @ proba_d

    def _effective_dimension(
        self,
        matrix: jax.Array,
        dataset_size: Optional[int] = None
    ) -> jax.Array:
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
        if dataset_size is None:
            dataset_size = jnp.array(self._data.shape[0])
        norm_matrix = len(matrix) * matrix / jnp.trace(matrix)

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
        effective_dims = effective_dims / jnp.sum(jnp.array([jnp.prod(
            jnp.array(shape)) for shape in self._q_module.params_shape]))

        return effective_dims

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
            - 't': The mean of the normalized traces.
            - 'ti': The mean of the normalized traces of the inverse.
            - 'v': The mean of the normalized variances of the diagonals.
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
            t = jnp.trace(matrix)
            ti = jnp.trace(jnp.linalg.pinv(matrix))
            v = jnp.var(jnp.diagonal(matrix))
            return t, ti, v

        # Run vectorized computation
        ts, tis, vs = jax.vmap(
            _compute_stats, in_axes=(0,))(jnp.stack(matrices))

        return {
            't': jnp.nanmean(_scale(ts)),
            'ti': jnp.nanmean(_scale(tis)),
            'v': jnp.nanmean(_scale(vs))
        }

    def _init_parameters(self) -> List[QuantumParams]:
        """
        Initialize parameters for the quantum module for each data set.

        Returns
        -------
        parameters : List[QuantumParams]
            A list of `QuantumParams` objects containing the initialized
            parameters for each data point in `self._data`.
        """
        random_seed = 0

        parameters = []
        for i in range(self._data.shape[0]):
            q_params = QuantumParams()

            # pylint: disable=W0212
            if isinstance(self._q_module._ansatz, SimplifiedTwoDesign):
                init_rng = jax.random.PRNGKey(random_seed)
                q_params["Layer_0"] = [0.1 * jax.random.normal(
                    init_rng, shape=shape, dtype=jnp.float32)
                    for shape in self._q_module.params_shape[0]
                ]
            else:
                for i, shape in enumerate(self._q_module.params_shape):
                    init_rng = jax.random.PRNGKey(random_seed)
                    q_params[f"Layer_{i}"] = 0.1 * jax.random.normal(
                        init_rng, shape=shape, dtype=jnp.float32)[0]
                    random_seed += 1

            parameters.append(q_params)

        return parameters

    def _compute_fisher_matrix(self) -> jax.Array:
        """
        Compute the Fisher Information Matrix for the entire dataset.

        Returns
        -------
        jax.Array
            The averaged Fisher Information Matrix.
        """
        # Initiate the parameters and put them to the target device
        params = self._init_parameters()
        q_params = jax.device_put(params, self._device)

        # Compute FIM matrices for each parameters and data sets
        matrices = jnp.array([
            self._fisher_matrix(x, p)
            for x, p in zip(self._data, q_params)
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

    def get_effective_dimension(self):
        """Returns the effective dimension of the Fisher Information Matrix."""
        return self._effective_dimension(self._fim)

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
