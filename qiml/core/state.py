"""
Module providing classes for handling quantum, calssical and hybrid
models parameters.
"""
from typing import Union
from typing import Any

import jax
import jmp
import jax.numpy as jnp

import optax
from optax import OptState
from optax import GradientTransformation

from flax.core import FrozenDict
from flax.struct import field
from flax.struct import PyTreeNode
from flax.core import FrozenDict
from jax.sharding import NamedSharding
from flax.linen.fp8_ops import OVERWRITE_WITH_GRADIENT as OWG

from qiml.core.model import ModelType
from qiml.core.model import ClassicalModel
from qiml.core.model import QuantumModel
from qiml.core.model import HybridModel

from qiml.core.parameters import ClassicalParams
from qiml.core.parameters import BatchStats
from qiml.core.parameters import QuantumParams

from qiml.utils.mixed_precision import LossScale
from qiml.utils.mixed_precision import set_amp_policy

from qiml.qml.circ.ansatz import SimplifiedTwoDesign


class ClassicalModelState(PyTreeNode):
    """
    Represents the state of a classical model. Handles gradients
    application and storing of ClassicalModel parameters.

    Attributes
    ----------
    model_type : ModelType
        The type of model, fixed to 'CLASSICAL'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    c_module : ClassicalModel
        The classical model module.
    c_params : FrozenDict[str, Any]
        Parameters of the classical model.
    batch_stats : FrozenDict[str, Any]
        Batch statictics for bathc normalization.
    c_optimizer : GradientTransformation
        Optimizer for classical model parameters.
    c_opt_state : OptState
        Optimizer state.
    amp_policy : jmp.Policy
        Automatic mixed-precision training policy.
    loss_scale : LossScale
        Loss scale for mixed-precision training.
    """
    model_type: ModelType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    c_module: ClassicalModel = field(pytree_node=False)
    c_params: FrozenDict[str, Any] = field(pytree_node=True)
    batch_stats: FrozenDict[str, Any] = field(pytree_node=True)
    c_optimizer: GradientTransformation = field(pytree_node=False)
    c_opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = field(pytree_node=False)
    loss_scale: LossScale = field(pytree_node=True)

    @property
    def module_name(self):
        """Return the name of the module class."""
        return self.c_module.name

    @property
    def num_parameters(self):
        """Return the number of trainable classical model parameters."""
        return sum(x.size for x in jax.tree.leaves(self.c_params))

    @staticmethod
    def init_parameters(
        c_module: ClassicalModel,
        random_seed: int,
        amp_policy: jmp.Policy
    ) -> tuple[FrozenDict[str, Any]]:
        """
        Initializes classical model parameters and batch statistics.

        Parameters:
        -----------
        c_module : ClassicalModel
            Module containing the classical model.
        random_seed : int
            Random seed for reproducibility.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        tuple[FrozenDict[str, Any]]
            Tuple containing initialized parameters and batch statistics.
        """
        inp_rng, init_rng = jax.random.split(
            jax.random.PRNGKey(seed=random_seed), num=2)

        aux_inp = jax.random.normal(
            inp_rng, shape=c_module.params_shape, dtype=jnp.float32)

        if c_module.batch_norm:
            variables = c_module.module.init(
                init_rng, aux_inp, train=False)
            params, batch_stats = (
                variables['params'], variables['batch_stats'])
        else:
            variables = c_module.module.init(
                init_rng, aux_inp, train=False)
            params, batch_stats = variables['params'], None

        params = params['params'] if OWG in params else params

        params = amp_policy.cast_to_param(params)
        batch_stats = amp_policy.cast_to_param(batch_stats)

        return params, batch_stats

    @classmethod
    def create(
        cls, *,
        c_module: ClassicalModel,
        c_optimizer: GradientTransformation,
        amp_policy: jmp.Policy = None
    ) -> "ClassicalModelState":
        """
        Creates a new instance of ClassicalModelState.

        Parameters:
        -----------
        c_module : ClassicalModel
            Module containing the classical model.
        c_optimizer : GradientTransformation
            Optimizer for classical model parameters.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        ClassicalModelState
            Initialized instance of ClassicalModelState.
        """
        random_seed = 0

        # Set the mixed-precision policy and loss scalling
        amp_policy, loss_scale = set_amp_policy(
            amp_policy=amp_policy)

        # Initiate the parameters
        c_params, batch_stats = cls.init_parameters(
            c_module=c_module,
            random_seed=random_seed,
            amp_policy=amp_policy
        )

        # Initiate the classical parameters optimizer
        c_opt_state = c_optimizer.init(c_params)

        # Return the initialized model state instance
        return cls(
            model_type=ModelType.CLASSICAL,
            step=0,
            random_seed=random_seed,
            c_module=c_module,
            c_params=c_params,
            batch_stats=batch_stats,
            c_optimizer=c_optimizer,
            c_opt_state=c_opt_state,
            amp_policy=amp_policy,
            loss_scale=loss_scale
        )

    def sample_parameters(self) -> "ClassicalModelState":
        """
        Samples new classical model parameters.

        Returns:
        --------
        ClassicalModelState
            Updated ClassicalModelState instance with sampled
            classical parameters.
        """
        random_seed = self.random_seed + 1

        new_params, _ = self.init_parameters(
            c_module=self.c_module,
            random_seed=random_seed,
            amp_policy=self.amp_policy
        )

        return self.replace(
            c_params=new_params,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        grads: FrozenDict[str, Any]
    ) -> "ClassicalModelState":
        """
        Applies gradients to update classical model parameters.

        Parameters:
        -----------
        grads : FrozenDict[str, Any]
            Gradient dictionary for classical model.

        Returns:
        --------
        ClassicalModelState
            Updated ClassicalModelState instance with applied gradients.
        """
        if OWG in grads:
            grads_with_opt = grads['params']
            params_with_opt = self.c_params['params']
        else:
            grads_with_opt = grads
            params_with_opt = self.c_params

        # Apply grads scalling if valid
        if self.loss_scale is not None:
            grads_with_opt = self.loss_scale.unscale(grads_with_opt)
            grads_finite = jmp.all_finite(grads_with_opt)
            loss_scale = self.loss_scale.adjust(grads_finite)

            # If gradients are finite, apply the updates
            def update_if_finite(_):
                updates, new_opt_state = self.c_optimizer.update(
                    grads_with_opt, self.c_opt_state, params_with_opt)
                params_with_opt = optax.apply_updates(params_with_opt, updates)
                return params_with_opt, new_opt_state

            # If gradients are not finite, skip applying the updates
            def skip_update(_):
                return params_with_opt, self.c_opt_state

            params_with_opt, new_opt_state = jax.lax.cond(
                grads_finite,
                update_if_finite,
                skip_update,
                operand=None
            )
        else:
            loss_scale = None

            # If no loss scale is used, apply gradients directly
            updates, new_opt_state = self.c_optimizer.update(
                grads_with_opt, self.c_opt_state, params_with_opt)
            params_with_opt = optax.apply_updates(params_with_opt, updates)

        if OWG in grads:
            new_params = {'params': params_with_opt, OWG: grads[OWG]}
        else:
            new_params = params_with_opt

        return self.replace(
            step=self.step + 1,
            c_params=new_params,
            c_opt_state=new_opt_state,
            loss_scale=loss_scale
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "ClassicalModelState":
        """
        Shards the current ClassicalModelState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        ClassicalModelState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        c_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        c_state_sharded = jax.device_put(c_state_replicated, sharding)

        return c_state_sharded


class QuantumModelState(PyTreeNode):
    """
    Represents the state of a quantum model. Handles gradients
    application and storing of QuantumModel parameters.

    Attributes
    ----------
    model_type : ModelType
        The type of model, fixed to 'QUANTUM'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    q_module : QuantumModel
        The quantum model module.
    q_params : jax.Array
        Parameters of the quantum model.
    q_optimizer : GradientTransformation
        Optimizer for quantum model parameters.
    q_opt_state : OptState
        Optimizer state.
    loss_scale : LossScale
        Loss scale for mixed-precision training,
        None for quantum model.
    """
    model_type: ModelType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    q_module: QuantumModel = field(pytree_node=False)
    q_params: jax.Array = field(pytree_node=True)
    q_optimizer: GradientTransformation = field(pytree_node=False)
    q_opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = None
    loss_scale: LossScale = None

    @property
    def module_name(self):
        """Return the name of the module class."""
        return self.q_module.name

    @property
    def num_parameters(self):
        """Return the number of quantum model parameters."""
        return len(self.q_params.ravel())

    @staticmethod
    def init_parameters(
        q_module: QuantumModel,
        random_seed: int
    ) -> jax.Array:
        """
        Initializes quantum model parameters.

        Parameters:
        -----------
        q_module : QuantumModel
            Module containing the quantum model.
        random_seed : int
            Random seed for reproducibility.

        Returns:
        --------
        jax.Array
            Initialized quantum model parameters.
        """
        init_rng = jax.random.PRNGKey(random_seed)

        # pylint: disable=W0212
        if isinstance(q_module._ansatz, SimplifiedTwoDesign):
            q_params = [[0.1 * jax.random.normal(
                init_rng, shape=shape, dtype=jnp.float32)
                for shape in q_module.params_shape
            ]]
        else:
            q_params = 0.1 * jax.random.normal(
                init_rng, shape=q_module.params_shape, dtype=jnp.float32)

        return q_params

    @classmethod
    def create(
        cls, *,
        q_module: QuantumModel,
        q_optimizer: GradientTransformation
    ) -> "QuantumModelState":
        """
        Creates a new instance of QuantumModelState.

        Parameters:
        -----------
        q_module : QuantumModel
            Module containing the quantum model.
        q_optimizer : GradientTransformation
            Optimizer for quantum model parameters.

        Returns:
        --------
        QuantumModelState
            Initialized instance of QuantumModelState.
        """
        random_seed = 0

        # Initialize the parameters
        q_params = cls.init_parameters(
            q_module=q_module,
            random_seed=random_seed)

        # Initiate the quantum parameters optimizer
        q_opt_state = q_optimizer.init(q_params)

        # Return the initialized model state instance
        return cls(
            model_type=ModelType.QUANTUM,
            step=0,
            random_seed=random_seed,
            q_module=q_module,
            q_params=q_params,
            q_optimizer=q_optimizer,
            q_opt_state=q_opt_state,
            amp_policy=None,
            loss_scale=None
        )

    def sample_parameters(self) -> "QuantumModelState":
        """
        Samples new quantum model parameters.

        Returns:
        --------
        QuantumModelState
            Updated QuantumModelState instance with sampled
            quantum parameters.
        """
        random_seed = self.random_seed + 1

        new_params = self.init_parameters(
            q_module=self.q_module, random_seed=random_seed)

        return self.replace(
            q_params=new_params,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        grads: jax.Array
    ) -> "QuantumModelState":
        """
        Applies gradients to update quantum model parameters.

        Parameters:
        -----------
        grads : jax.Array
            Gradient array for quantum model.

        Returns:
        --------
        QuantumModelState
            Updated QuantumModelState instance with applied gradients.
        """
        updates, new_opt_state = self.q_optimizer.update(
            grads, self.q_opt_state, self.q_params)

        new_params = optax.apply_updates(
            self.q_params, updates)

        return self.replace(
            step=self.step + 1,
            q_params=new_params,
            q_opt_state=new_opt_state
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "QuantumModelState":
        """
        Shards the current QuantumModelState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        QuantumModelState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        q_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        q_state_sharded = jax.device_put(q_state_replicated, sharding)

        return q_state_sharded


class HybridModelState(PyTreeNode):
    """
    Represents the state of a hybrid model. Handles gradients
    application and storing of HybridModel parameters.

    Attributes
    ----------
    model_type : ModelType
        The type of model, fixed to 'HYBRID'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    h_module : HybridModel
        The hybrid model module.
    c_params : ClassicalParams
        Parameters of the classical components.
    batch_stats : BatchStats
        Batch statistics of the classical components.
    q_params : QuantumParams
        Parameters of the quantum components.
    c_optimizer : GradientTransformation
        Optimizer for classical model parameters.
    q_optimizer : GradientTransformation
        Optimizer for quantum model parameters.
    c_opt_state : OptState
        Classical optimizer state.
    q_opt_state : OptState
        Quantum optimizer state.
    amp_policy : jmp.Policy
        Automatic mixed-precision training policy.
    loss_scale : LossScale
        Loss scale for mixed-precision training.
    """
    model_type: ModelType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    h_module: HybridModel = field(pytree_node=False)
    c_params: ClassicalParams = field(pytree_node=True)
    batch_stats: BatchStats = field(pytree_node=True)
    q_params: QuantumParams = field(pytree_node=True)
    c_optimizer: GradientTransformation = field(pytree_node=False)
    q_optimizer: GradientTransformation = field(pytree_node=False)
    c_opt_state: OptState = field(pytree_node=True)
    q_opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = field(pytree_node=False)
    loss_scale: LossScale = field(pytree_node=True)

    @property
    def module_name(self):
        """Return the name of the module class."""
        return self.h_module.name

    @property
    def num_parameters(self) -> int:
        """Return the number of trainable classical model parameters."""
        num_c_params = 0
        num_q_params = 0

        for _, val in self.c_params:
            num_c_params += sum(
                x.size for x in jax.tree.leaves(val))

        for _, val in self.q_params:
            num_q_params += len(val.ravel())

        return num_c_params + num_q_params

    @staticmethod
    def _init_parameters(
        h_module: HybridModel,
        random_seed: int,
        amp_policy: jmp.Policy
    ) -> tuple[ClassicalParams, BatchStats, QuantumParams, int]:
        """
        Initializes hybrid model parameters.

        Parameters:
        -----------
        h_module : HybridModel
            Module containing the quantum model.
        random_seed : int
            Random seed for reproducibility.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        tuple[ClassicalParams, BatchStats, QuantumParams, int]
            Initialized parameters for all model components.
        """
        q_idx, c_idx = 0, 0

        # Instantiate parameters dataclasses
        c_params = ClassicalParams()
        batch_stats = BatchStats()
        q_params = QuantumParams()

        # Iterate over module components and init parameters
        for m in h_module.components:
            if isinstance(m, ClassicalModel):
                params, stats = ClassicalModelState.init_parameters(
                    c_module=m,
                    random_seed=random_seed,
                    amp_policy=amp_policy
                )
                c_params[f"{ModelType.CLASSICAL}_{c_idx}"] = params
                batch_stats[f"{ModelType.CLASSICAL}_{c_idx}"] = stats
                random_seed += 1
                c_idx += 1

            if isinstance(m, QuantumModel):
                params = QuantumModelState.init_parameters(
                    q_module=m, random_seed=random_seed)
                q_params[f"{ModelType.QUANTUM}_{q_idx}"] = params
                random_seed += 1
                q_idx += 1

        return c_params, batch_stats, q_params, random_seed

    @classmethod
    def create(
        cls, *,
        hybrid_module: HybridModel,
        c_optimizer: GradientTransformation,
        q_optimizer: GradientTransformation,
        amp_policy: jmp.Policy = None
    ) -> "HybridModelState":
        """
        Creates a new instance of HybridModelState.

        Parameters:
        -----------
        hybrid_module : HybridModel
            Module containing the quantum model.
        c_optimizer : GradientTransformation
            Optimizer for classical model parameters.
        q_optimizer : GradientTransformation
            Optimizer for quantum model parameters.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        HybridModelState
            Initialized instance of HybridModelState.
        """
        # Set the mixed-precision policy and loss scalling
        amp_policy, loss_scale = set_amp_policy(
            amp_policy=amp_policy)

        # Initialize the parameters
        (
            c_params,
            batch_stats,
            q_params,
            random_seed
        ) = cls._init_parameters(
            h_module=hybrid_module,
            random_seed=0,
            amp_policy=amp_policy
        )

        # Initiate the parameters optimizers
        c_opt_state = c_optimizer.init(c_params)
        q_opt_state = q_optimizer.init(q_params)

        # Return the initialized model state instance
        return cls(
            model_type=ModelType.HYBRID,
            step=0,
            random_seed=random_seed,
            h_module=hybrid_module,
            c_params=c_params,
            batch_stats=batch_stats,
            q_params=q_params,
            c_optimizer=c_optimizer,
            q_optimizer=q_optimizer,
            c_opt_state=c_opt_state,
            q_opt_state=q_opt_state,
            amp_policy=amp_policy,
            loss_scale=loss_scale
        )

    def sample_parameters(self) -> "HybridModelState":
        """
        Samples new hybrid model parameters.

        Returns:
        --------
        HybridModelState
            Updated HybridModelState instance with sampled parameters.
        """
        random_seed = self.random_seed + 1

        (
            c_params,
            batch_stats,
            q_params,
            random_seed
        ) = self._init_parameters(
            h_module=self.h_module,
            random_seed=random_seed,
            amp_policy=self.amp_policy
        )

        return self.replace(
            c_params=c_params,
            batch_stats=batch_stats,
            q_params=q_params,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        c_grads: ClassicalParams,
        q_grads: QuantumParams
    ) -> "HybridModelState":
        """
        Applies gradients to update hybrid model parameters.

        Parameters:
        -----------
        c_grads : ClassicalParams
            Gradient array for classical models.
        q_grads : QuantumParams
            Gradient array for quantum models.

        Returns:
        --------
        HybridModelState
            Updated HybridModelState instance with applied gradients.
        """
        # Apply classical gradients
        if self.loss_scale is not None:
            c_grads = self.loss_scale.unscale(c_grads)
            grads_finite = jmp.all_finite(c_grads)
            loss_scale = self.loss_scale.adjust(grads_finite)

            # If gradients are finite, apply the updates
            def update_if_finite(_):
                updates, new_c_opt_state = self.c_optimizer.update(
                    c_grads, self.c_opt_state, self.c_params)
                new_c_params = optax.apply_updates(self.c_params, updates)
                return new_c_params, new_c_opt_state

            # If gradients are not finite, skip applying the updates
            def skip_update(_):
                return self.c_params, self.c_opt_state

            new_c_params, new_c_opt_state = jax.lax.cond(
                grads_finite,
                update_if_finite,
                skip_update,
                operand=None
            )
        else:
            loss_scale = None

            # If no loss scale is used, apply gradients directly
            updates, new_c_opt_state = self.c_optimizer.update(
                c_grads, self.c_opt_state, self.c_params)
            new_c_params = optax.apply_updates(self.c_params, updates)

        # Apply quantum gradients
        updates, new_q_opt_state = self.q_optimizer.update(
            q_grads, self.q_opt_state, self.q_params)
        new_q_params = optax.apply_updates(
            self.q_params, updates)

        return self.replace(
            step=self.step + 1,
            c_params=new_c_params,
            q_params=new_q_params,
            c_opt_state=new_c_opt_state,
            q_opt_state=new_q_opt_state,
            loss_scale=loss_scale
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "HybridModelState":
        """
        Shards the current HybridModelState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        HybridModelState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        h_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        h_state_sharded = jax.device_put(h_state_replicated, sharding)

        return h_state_sharded


ModelState = Union[QuantumModelState, ClassicalModelState, HybridModelState]
