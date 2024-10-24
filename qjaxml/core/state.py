"""
Module providing classes for handling quantum, calssical and hybrid
modules parameters.
"""
from typing import Union
from typing import List
from typing import Tuple

import jmp
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

import optax
from optax import OptState
from optax import GradientTransformation

from flax.struct import field
from flax.struct import PyTreeNode

from qjaxml.core.modules import ModuleType
from qjaxml.core.modules import ClassicalModule
from qjaxml.core.modules import QuantumModule
from qjaxml.core.modules import HybridModule

from qjaxml.core.parameters import ModuleParams
from qjaxml.core.parameters import BatchStats

from qjaxml.utils.mixed_precision import LossScale
from qjaxml.utils.mixed_precision import set_amp_policy
from qjaxml.utils.mixed_precision import DEFAULT_AMP_POLICY

from qjaxml.qcirc.ansatz import SimplifiedTwoDesign

# pylint: disable=E1101
# pylint: disable=E1136
# pylint: disable=E1133
# pylint: disable=W0223


class ModuleState(PyTreeNode):
    """
    Represents the state of a module. Handles gradients
    application and storing of module parameters.
    """
    @property
    def module_name(self):
        """Return the name of the module class."""
        return self.module.name

    @property
    def num_params(self):
        """Return the number of trainable classical model parameters."""
        flat_arrs = jax.tree_util.tree_leaves(self.params)
        num_params = jnp.sum(jnp.array([
            x.size for a in flat_arrs for x in jax.tree.leaves(a)
        ]))
        return num_params


class ClassicalModuleState(ModuleState):
    """
    Represents the state of a classical model. Handles gradients
    application and storing of ClassicalModule parameters.

    Attributes
    ----------
    module_type : ModuleType
        The type of model, fixed to 'CLASSICAL'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    module : ClassicalModule
        The classical model module.
    params : ModuleParams
        Parameters of the classical model.
    batch_stats : BatchStats
        Batch statictics for bathc normalization.
    optimizer : GradientTransformation
        Optimizer for classical model parameters.
    opt_state : OptState
        Optimizer state.
    amp_policy : jmp.Policy
        Automatic mixed-precision training policy.
    loss_scale : LossScale
        Loss scale for mixed-precision training.
    """
    module_type: ModuleType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    module: ClassicalModule = field(pytree_node=False)
    params: ModuleParams = field(pytree_node=True)
    batch_stats: BatchStats = field(pytree_node=True)
    optimizer: GradientTransformation = field(pytree_node=False)
    opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = field(pytree_node=False)
    loss_scale: LossScale = field(pytree_node=True)

    @staticmethod
    def init_parameters(
        module: ClassicalModule,
        random_seed: int,
        amp_policy: jmp.Policy
    ) -> tuple[ModuleParams, BatchStats]:
        """
        Initializes classical model parameters and batch statistics.

        Parameters:
        -----------
        module : ClassicalModule
            Module containing the classical model.
        random_seed : int
            Random seed for reproducibility.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        tuple[ModuleParams, BatchStats]
            Tuple containing initialized parameters and batch statistics.
        """
        inp_rng, init_rng = jax.random.split(
            jax.random.PRNGKey(seed=random_seed), num=2)

        aux_inp = jax.random.normal(
            inp_rng, shape=module.params_shape, dtype=jnp.float32)

        if module.batch_norm:
            variables = module.module.init(
                init_rng, aux_inp, train=False)
            params, batch_stats = (
                variables['params'], variables['batch_stats'])
        else:
            variables = module.module.init(
                init_rng, aux_inp, train=False)
            params, batch_stats = variables['params'], None

        params = amp_policy.cast_to_param(params)
        batch_stats = amp_policy.cast_to_param(batch_stats)

        params = ModuleParams().extend(params)
        batch_stats = BatchStats().extend(batch_stats)

        return params, batch_stats

    @classmethod
    def create(
        cls,
        module: ClassicalModule,
        optimizer: GradientTransformation,
        amp_policy: jmp.Policy = None
    ) -> "ClassicalModuleState":
        """
        Creates a new instance of ClassicalModuleState.

        Parameters:
        -----------
        module : ClassicalModule
            Module containing the classical model.
        optimizer : GradientTransformation
            Optimizer for classical model parameters.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        ClassicalModuleState
            Initialized instance of ClassicalModuleState.
        """
        random_seed = 0

        # Set the mixed-precision policy and loss scalling
        amp_policy, loss_scale = set_amp_policy(
            amp_policy=amp_policy)

        # Initiate the parameters
        params, batch_stats = cls.init_parameters(
            module=module,
            random_seed=random_seed,
            amp_policy=amp_policy
        )

        # Initiate the classical parameters optimizer
        opt_state = optimizer.init(params)

        # Return the initialized model state instance
        return cls(
            module_type=ModuleType.CLASSICAL,
            step=0,
            random_seed=random_seed,
            module=module,
            params=params,
            batch_stats=batch_stats,
            optimizer=optimizer,
            opt_state=opt_state,
            amp_policy=amp_policy,
            loss_scale=loss_scale
        )

    def sample_parameters(self) -> "ClassicalModuleState":
        """
        Samples new classical model parameters.

        Returns:
        --------
        ClassicalModuleState
            Updated ClassicalModuleState instance with sampled
            classical parameters.
        """
        random_seed = self.random_seed + 1

        new_params, _ = self.init_parameters(
            module=self.module,
            random_seed=random_seed,
            amp_policy=self.amp_policy
        )

        return self.replace(
            params=new_params,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        grads: ModuleParams
    ) -> "ClassicalModuleState":
        """
        Applies gradients to update classical model parameters.

        Parameters:
        -----------
        grads : ModuleParams
            Gradient dictionary for classical model.

        Returns:
        --------
        ClassicalModuleState
            Updated ClassicalModuleState instance with applied gradients.
        """
        # Apply grads scalling if valid
        if self.loss_scale is not None:
            grads = self.loss_scale.unscale(grads)
            grads_finite = jmp.all_finite(grads)
            loss_scale = self.loss_scale.adjust(grads_finite)

            # If gradients are finite, apply the updates
            def update_if_finite(_):
                updates, new_opt_state = self.optimizer.update(
                    grads, self.opt_state, self.params)
                new_params = optax.apply_updates(self.params, updates)
                return new_params, new_opt_state

            # If gradients are not finite, skip applying the updates
            def skip_update(_):
                return self.params, self.opt_state

            new_params, new_opt_state = jax.lax.cond(
                grads_finite,
                update_if_finite,
                skip_update,
                operand=None
            )
        else:
            loss_scale = None

            # If no loss scale is used, apply gradients directly
            updates, new_opt_state = self.optimizer.update(
                grads, self.opt_state, self.params)
            new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            loss_scale=loss_scale
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "ClassicalModuleState":
        """
        Shards the current ClassicalModuleState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        ClassicalModuleState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        c_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        c_state_sharded = jax.device_put(c_state_replicated, sharding)

        return c_state_sharded


class QuantumModuleState(ModuleState):
    """
    Represents the state of a quantum model. Handles gradients
    application and storing of QuantumModule parameters.

    Attributes
    ----------
    module_type : ModuleType
        The type of model, fixed to 'QUANTUM'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    module : QuantumModule
        The quantum model module.
    params : ModuleParams
        Parameters of the quantum model.
    optimizer : GradientTransformation
        Optimizer for quantum model parameters.
    opt_state : OptState
        Optimizer state.
    loss_scale : LossScale
        Loss scale for mixed-precision training,
        None for quantum model.
    """
    module_type: ModuleType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    module: QuantumModule = field(pytree_node=False)
    params: ModuleParams = field(pytree_node=True)
    optimizer: GradientTransformation = field(pytree_node=False)
    opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = None
    loss_scale: LossScale = None

    @staticmethod
    def init_parameters(
        module: QuantumModule,
        random_seed: int,
        dtype: jax.numpy.dtype = jnp.float32
    ) -> Tuple[ModuleParams, int]:
        """
        Initializes quantum model parameters.

        Parameters:
        -----------
        module : QuantumModule
            Module containing the quantum model.
        random_seed : int
            Random seed for reproducibility.
        dtype : jax.numpy.dtype, optional
            The data type for parameter initialization, by default jnp.float32.

        Returns:
        --------
        Tuple[ModuleParams, int]
            Initialized quantum model parameters and updated random seed.
        """
        depth, shapes = module.params_shape
        q_params_list: List[jnp.ndarray] = []

        for _ in range(depth):
            # pylint: disable=W0212
            if isinstance(module._ansatz, SimplifiedTwoDesign):
                init_rng = jax.random.PRNGKey(random_seed)
                params = tuple(
                    0.01 * jax.random.normal(init_rng, shape, dtype)
                    for shape in shapes[0]
                )
                q_params_list.extend(params)
            else:
                for shape in shapes:
                    init_rng = jax.random.PRNGKey(random_seed)
                    q_params_list.extend(0.01 * jax.random.normal(
                        init_rng, shape, dtype)
                    )
                    random_seed += 1

        q_params = ModuleParams(
            params=tuple(q_params_list))

        return q_params, random_seed

    @classmethod
    def create(
        cls,
        module: QuantumModule,
        optimizer: GradientTransformation
    ) -> "QuantumModuleState":
        """
        Creates a new instance of QuantumModuleState.

        Parameters:
        -----------
        module : QuantumModule
            Module containing the quantum model.
        optimizer : GradientTransformation
            Optimizer for quantum model parameters.

        Returns:
        --------
        QuantumModuleState
            Initialized instance of QuantumModuleState.
        """
        # Initialize the parameters
        params, random_seed = cls.init_parameters(
            module=module, random_seed=0)

        # Initiate the quantum parameters optimizer
        opt_state = optimizer.init(params)

        # Return the initialized model state instance
        return cls(
            module_type=ModuleType.QUANTUM,
            step=0,
            random_seed=random_seed,
            module=module,
            params=params,
            optimizer=optimizer,
            opt_state=opt_state,
            amp_policy=None,
            loss_scale=None
        )

    def sample_parameters(self) -> "QuantumModuleState":
        """
        Samples new quantum model parameters.

        Returns:
        --------
        QuantumModuleState
            Updated QuantumModuleState instance with sampled
            quantum parameters.
        """
        random_seed = self.random_seed + 1

        new_params = self.init_parameters(
            module=self.module, random_seed=random_seed)

        return self.replace(
            params=new_params,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        grads: ModuleParams
    ) -> "QuantumModuleState":
        """
        Applies gradients to update quantum model parameters.

        Parameters:
        -----------
        grads : ModuleParams
            Gradient array for quantum model.

        Returns:
        --------
        QuantumModuleState
            Updated QuantumModuleState instance with applied gradients.
        """
        updates, new_opt_state = self.optimizer.update(
            grads, self.opt_state, self.params)

        new_params = optax.apply_updates(
            self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "QuantumModuleState":
        """
        Shards the current QuantumModuleState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        QuantumModuleState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        q_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        q_state_sharded = jax.device_put(q_state_replicated, sharding)

        return q_state_sharded


class HybridModuleState(ModuleState):
    """
    Represents the state of a hybrid model. Handles gradients
    application and storing of HybridModule parameters.

    Attributes
    ----------
    model_type : ModuleType
        The type of model, fixed to 'HYBRID'.
    step : Union[int, jax.Array]
        Current training step.
    random_seed : Union[int, jax.Array]
        Random seed for reproducibility.
    module : HybridModule
        The hybrid model module.
    params : ClassicalParams
        Parameters of the classical components.
    batch_stats : BatchStats
        Batch statistics of the classical components.
    optimizer : GradientTransformation
        Optimizer for model parameters.
    opt_state : OptState
        Optimizer state.
    amp_policy : jmp.Policy
        Automatic mixed-precision training policy.
    loss_scale : LossScale
        Loss scale for mixed-precision training.
    """
    module_type: ModuleType
    step: Union[int, jax.Array]
    random_seed: Union[int, jax.Array]
    module: HybridModule = field(pytree_node=False)
    params: ModuleParams = field(pytree_node=True)
    batch_stats: BatchStats = field(pytree_node=True)
    optimizer: GradientTransformation = field(pytree_node=False)
    opt_state: OptState = field(pytree_node=True)
    amp_policy: jmp.Policy = None
    loss_scale: LossScale = None

    @staticmethod
    def _init_c_params(
        module: Union[ClassicalModule, QuantumModule],
        params: ModuleParams,
        batch_stats: BatchStats,
        random_seed: int,
        amp_policy: jmp.Policy
    ) -> tuple[ModuleParams, BatchStats, int]:
        """
        Initializes single hybrid module component parameters.

        Parameters:
        -----------
        module : HybridModule
            Module containing the quantum model.
        params : ModuleParams
            List of hybrid module parameters.
        batch_stats : BatchStats
            List of hybrid module batch statistics.
        random_seed : int
            Random seed for reproducibility.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        tuple[ModuleParams, BatchStats, int]
            Initialized parameters for all model components.
        """
        # Initiate classical module parameters
        if isinstance(module, ClassicalModule):
            c_params, stats = ClassicalModuleState.init_parameters(
                module=module,
                random_seed=random_seed,
                amp_policy=amp_policy
            )

            params = params.extend(c_params)
            batch_stats = batch_stats.extend(stats)
            random_seed += 1

        # Initiate qantum module parameters
        if isinstance(module, QuantumModule):
            q_params, _ = QuantumModuleState.init_parameters(
                module=module,
                random_seed=random_seed
            )

            params = params.extend(q_params)
            random_seed += 1

        return params, batch_stats, random_seed

    @classmethod
    def init_parameters(
        cls,
        module: HybridModule,
        random_seed: int,
        amp_policy: jmp.Policy
    ) -> tuple[ModuleParams, BatchStats, int]:
        """
        Initializes hybrid model parameters.

        Parameters:
        -----------
        module : HybridModule
            Module containing the quantum model.
        random_seed : int
            Random seed for reproducibility.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        tuple[ModuleParams, BatchStats, int]
            Initialized parameters for all model components.
        """
        # Instantiate parameters dataclasses
        params = ModuleParams()
        batch_stats = BatchStats()

        # Encapsulate component initialization code
        def initialize_component(component):
            nonlocal params, batch_stats, random_seed
            params, batch_stats, random_seed = cls._init_c_params(
                module=component,
                params=params,
                batch_stats=batch_stats,
                random_seed=random_seed,
                amp_policy=amp_policy
            )

        # Iterate over module components and init parameters
        for component in module.components:
            if isinstance(component, list):
                for sub_component in component:
                    initialize_component(sub_component)
            else:
                initialize_component(component)

        return params, batch_stats, random_seed

    @classmethod
    def create(
        cls,
        module: HybridModule,
        optimizer: GradientTransformation
    ) -> "HybridModuleState":
        """
        Creates a new instance of HybridModuleState.

        Parameters:
        -----------
        module : HybridModule
            Module containing the hybrid model.
        optimizer : GradientTransformation
            Optimizer for model parameters.
        amp_policy : jmp.Policy
            Automatic mixed-precision training policy.

        Returns:
        --------
        HybridModuleState
            Initialized instance of HybridModuleState.
        """
        # Initialize the parameters
        (
            params,
            batch_stats,
            random_seed
        ) = cls.init_parameters(
            module=module,
            random_seed=0,
            amp_policy=DEFAULT_AMP_POLICY
        )

        # Initiate the parameters optimizers
        opt_state = optimizer.init(params)

        # Return the initialized model state instance
        return cls(
            module_type=ModuleType.HYBRID,
            step=0,
            random_seed=random_seed,
            module=module,
            params=params,
            batch_stats=batch_stats,
            optimizer=optimizer,
            opt_state=opt_state,
            amp_policy=None,
            loss_scale=None
        )

    def sample_parameters(self) -> "HybridModuleState":
        """
        Samples new hybrid model parameters.

        Returns:
        --------
        HybridModuleState
            Updated HybridModuleState instance with sampled parameters.
        """
        random_seed = self.random_seed + 1

        (
            new_params,
            batch_stats,
            random_seed
        ) = self.init_parameters(
            module=self.module,
            random_seed=random_seed,
            amp_policy=DEFAULT_AMP_POLICY
        )

        return self.replace(
            params=new_params,
            batch_stats=batch_stats,
            random_seed=random_seed
        )

    def apply_gradients(
        self,
        grads: ModuleParams
    ) -> "HybridModuleState":
        """
        Applies gradients to update hybrid model parameters.

        Parameters:
        -----------
        grads : ModuleParams
            Gradients array for hybrid model.

        Returns:
        --------
        HybridModuleState
            Updated HybridModuleState instance with applied gradients.
        """
        updates, new_opt_state = self.optimizer.update(
            grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state
        )

    def shard(
        self,
        sharding: NamedSharding
    ) -> "HybridModuleState":
        """
        Shards the current HybridModuleState instance across
        specified devices.

        Parameters
        ----------
        sharding : NamedSharding
            The sharding configuration specifying how to distribute
            the state across devices.

        Returns
        -------
        HybridModuleState
            The sharded state distributed according to the provided
            sharding configuration.
        """
        h_state_replicated = jax.device_put_replicated(
            self, list(sharding.device_set))
        h_state_sharded = jax.device_put(h_state_replicated, sharding)

        return h_state_sharded
