"""
Module providing Fisher Information Matrix functionalities.
"""
from functools import partial

from typing import Tuple
from typing import Optional
from typing import List
from typing import Union

import jax
import jax.numpy as jnp
from jaxlib.xla_extension import Device
import jmp

import matplotlib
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

from qjaxml.utils.logging import Logger

jax.config.update("jax_enable_x64", True)

AMP_POLICY = jmp.Policy(
    compute_dtype=jnp.float64,
    param_dtype=jnp.float64,
    output_dtype=jnp.float64
)

matplotlib.use('TkAgg')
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
    use_vmap : Optional[bool]
        If True, use `vmap` to vectorize the computation, which is faster for
        larger leading dimensions. If False, use a jax.lax.scan, which may be
        faster for smaller leading dimensions.
    """
    def __init__(
        self,
        module: Union[QuantumModule, HybridModule],
        data: jax.Array,
        jax_device: Optional[Device] = jax.devices("cuda")[0],
        use_vmap: Optional[bool] = True
    ) -> None:
        if isinstance(module, ClassicalModule):
            raise AttributeError(
                "FIM can only be  computed for the quantum modules "
                "or quantum components of the hybrid modules."
            )

        self._module = module
        self._device = jax_device
        self._use_vmap = use_vmap

        # Put data to the target device
        self._data = jax.device_put(data, jax_device)

        # Initialize parameters and batch statistics
        self._params, self._batch_stats = self._init_parameters()

        # Compute the FIMs for all dataset samples
        self._fims = self._compute_fisher_matrices()

        # Compute averaged FIM
        self._fim = jnp.mean(self._fims, axis=0)

    @property
    def matrix(self) -> jax.Array:
        """
        Retrieve the Fisher Information Matrix.

        Returns
        -------
        jax.Array
            The Fisher Information Matrix.
        """
        return self._normalize_matrix(self._fim)

    @property
    def matrices(self) -> jax.Array:
        """
        Retrieve the Fisher Information Matrices.

        Returns
        -------
        jax.Array
            The Fisher Information Matrices.
        """
        return self._fims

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

        params = ModuleParams()
        batch_stats = BatchStats()
        for _ in range(self._data.shape[0]):
            if self._module.module_type == ModuleType.QUANTUM:
                _params, random_seed = QState.init_parameters(
                    module=self._module,
                    random_seed=random_seed,
                    dtype=jnp.float64
                )
                batch_stats = batch_stats.extend(BatchStats(params=None))
            else:
                _params, _batch_stats, random_seed = HState.init_parameters(
                    module=self._module,
                    random_seed=random_seed,
                    amp_policy=AMP_POLICY
                )
                batch_stats = batch_stats.extend(_batch_stats)
            params = params.extend(_params)

        params = jax.device_put(params.params, self._device)
        batch_stats = jax.device_put(batch_stats.params, self._device)

        return params, batch_stats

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
            params=params[0],  x=x, return_probs=True)

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d = jax.jacfwd(
            self._module, argnums=(0,)
        )(params[0], x, True)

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
            params=params[0],
            batch_stats=batch_stats,
            x=x,
            c_training=False,
            q_return_probs=True
        )

        # Compute derivatives of probabilities with respect
        # to model parameters
        proba_d, _ = jax.jacfwd(
            self._module, argnums=(0,)
        )(params[0], batch_stats, x, False, True)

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

        # Clip probabilities to avoid division by zero
        proba = jnp.clip(proba, 1e-12, 1.0)
        one_over_proba = 1.0 / proba

        # Reshape gradients to (n_outcomes, n_params)
        proba_d = jnp.asarray(proba_d, dtype=proba.dtype)
        proba_d = jnp.reshape(proba_d, shape=(len(proba), -1))

        # Compute the Fisher Information Matrix
        _fim = (proba_d.T * one_over_proba) @ proba_d

        # Ensure matrix symetry
        return (_fim + _fim.T) / 2.0

    def _normalize_matrix(
        self,
        matrix: jax.Array
    ) -> jax.Array:
        """
        Normalize the matrix using its Frobenius norm.

        Parameters
        ----------
        matrix : jax.Array
            The FIM to be normalized.

        Returns
        -------
        jax.Array
            The normalized FIM.
        """
        fro_norm = jnp.linalg.norm(matrix, 'fro')
        return matrix / (fro_norm + jnp.array(1e-12))

    def _compute_fisher_matrices(self) -> jax.Array:
        """
        Compute the Fisher Information Matrices for the entire dataset, using
        either vectorized or iterative computation based 'self._use_vmap'.

        Returns
        -------
        jax.Array
            The array of Fisher Information Matrices.
        """
        if self._use_vmap:
            # Vectorize the _fisher_matrix computation over dataset elements
            fisher_matrix_vmap = jax.vmap(
                self._fisher_matrix, in_axes=(0, None, None))
            # Compute FIM matrices in a vectorized manner
            return fisher_matrix_vmap(
                self._data, self._params, self._batch_stats)

        # Use loop for a more efficient loop over smaller leading dimensions
        def compute_single_matrix(carry, inputs):
            x, p, bs = inputs
            matrix = self._fisher_matrix(x, p, bs)
            return carry, matrix

        # Initialize the scan with a None carry
        _, matrices = jax.lax.scan(
            compute_single_matrix,
            None,
            (self._data, self._params.params, self._batch_stats.params)
        )

        return matrices

    def plot_matrix(self) -> None:
        """
        Plots the Fisher Information Matrix (FIM).
        """
        sns.heatmap(self._fim, cmap="Greens", linewidths=0.8, annot=False)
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
