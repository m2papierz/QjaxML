"""
Module providing classes for handling quantum, calssical and hybrid
modules parameters.
"""
from typing import Union

import jmp
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

import optax
from optax import OptState
from optax import GradientTransformation

from flax.struct import field
from flax.struct import PyTreeNode

from qiml.core.modules import ModuleType
from qiml.core.modules import ClassicalModule
# from qiml.core.modules import QuantumModule
# from qiml.core.modules import HybridModule

from qiml.core.parameters import ModuleParams
from qiml.core.parameters import BatchStats

from qiml.utils.mixed_precision import LossScale
from qiml.utils.mixed_precision import set_amp_policy

from qiml.qml.circ.ansatz import SimplifiedTwoDesign

# pylint: disable=E1101
# pylint: disable=E1136
# pylint: disable=E1133
# pylint: disable=W0223


class ClassicalModuleState(PyTreeNode):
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

    @property
    def module_name(self):
        """Return the name of the module class."""
        return self.c_module.name

    # TODO : Fix this
    @property
    def num_parameters(self):
        """Return the number of trainable classical model parameters."""
        return sum(x.size for x in jax.tree.leaves(self.c_params))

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

        params = ModuleParams(params)
        batch_stats = BatchStats(batch_stats)

        return params, batch_stats

    @classmethod
    def create(
        cls, *,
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


# class QuantumModuleState(PyTreeNode):
#     """
#     Represents the state of a quantum model. Handles gradients
#     application and storing of QuantumModule parameters.

#     Attributes
#     ----------
#     module_type : ModuleType
#         The type of model, fixed to 'QUANTUM'.
#     step : Union[int, jax.Array]
#         Current training step.
#     random_seed : Union[int, jax.Array]
#         Random seed for reproducibility.
#     q_module : QuantumModule
#         The quantum model module.
#     q_params : jax.Array
#         Parameters of the quantum model.
#     q_optimizer : GradientTransformation
#         Optimizer for quantum model parameters.
#     q_opt_state : OptState
#         Optimizer state.
#     loss_scale : LossScale
#         Loss scale for mixed-precision training,
#         None for quantum model.
#     """
#     module_type: ModuleType
#     step: Union[int, jax.Array]
#     random_seed: Union[int, jax.Array]
#     q_module: QuantumModule = field(pytree_node=False)
#     q_params: QuantumParams = field(pytree_node=True)
#     q_optimizer: GradientTransformation = field(pytree_node=False)
#     q_opt_state: OptState = field(pytree_node=True)
#     amp_policy: jmp.Policy = None
#     loss_scale: LossScale = None

#     @property
#     def module_name(self):
#         """Return the name of the module class."""
#         return self.q_module.name

#     @property
#     def num_parameters(self):
#         """Return the number of quantum model parameters."""
#         return len(self.q_params.ravel())

#     @staticmethod
#     def init_parameters(
#         q_module: QuantumModule,
#         random_seed: int
#     ) -> QuantumParams:
#         """
#         Initializes quantum model parameters.

#         Parameters:
#         -----------
#         q_module : QuantumModule
#             Module containing the quantum model.
#         random_seed : int
#             Random seed for reproducibility.

#         Returns:
#         --------
#         QuantumParams
#             Initialized quantum model parameters.
#         """
#         q_params = QuantumParams()

#         # pylint: disable=W0212
#         if isinstance(q_module._ansatz, SimplifiedTwoDesign):
#             init_rng = jax.random.PRNGKey(random_seed)
#             q_params["Layer_0"] = [0.1 * jax.random.normal(
#                 init_rng, shape=shape, dtype=jnp.float32)
#                 for shape in q_module.params_shape[0]
#             ]
#         else:
#             for i, shape in enumerate(q_module.params_shape):
#                 init_rng = jax.random.PRNGKey(random_seed)
#                 q_params[f"Layer_{i}"] = 0.1 * jax.random.normal(
#                     init_rng, shape=shape, dtype=jnp.float32)[0]
#                 random_seed += 1

#         return q_params, random_seed

#     @classmethod
#     def create(
#         cls, *,
#         q_module: QuantumModule,
#         q_optimizer: GradientTransformation
#     ) -> "QuantumModuleState":
#         """
#         Creates a new instance of QuantumModuleState.

#         Parameters:
#         -----------
#         q_module : QuantumModule
#             Module containing the quantum model.
#         q_optimizer : GradientTransformation
#             Optimizer for quantum model parameters.

#         Returns:
#         --------
#         QuantumModuleState
#             Initialized instance of QuantumModuleState.
#         """
#         random_seed = 0

#         # Initialize the parameters
#         q_params, random_seed = cls.init_parameters(
#             q_module=q_module,
#             random_seed=random_seed)

#         # Initiate the quantum parameters optimizer
#         q_opt_state = q_optimizer.init(q_params)

#         # Return the initialized model state instance
#         return cls(
#             module_type=ModuleType.QUANTUM,
#             step=0,
#             random_seed=random_seed,
#             q_module=q_module,
#             q_params=q_params,
#             q_optimizer=q_optimizer,
#             q_opt_state=q_opt_state,
#             amp_policy=None,
#             loss_scale=None
#         )

#     def sample_parameters(self) -> "QuantumModuleState":
#         """
#         Samples new quantum model parameters.

#         Returns:
#         --------
#         QuantumModuleState
#             Updated QuantumModuleState instance with sampled
#             quantum parameters.
#         """
#         random_seed = self.random_seed + 1

#         new_params = self.init_parameters(
#             q_module=self.q_module, random_seed=random_seed)

#         return self.replace(
#             q_params=new_params,
#             random_seed=random_seed
#         )

#     def apply_gradients(
#         self,
#         grads: QuantumParams
#     ) -> "QuantumModuleState":
#         """
#         Applies gradients to update quantum model parameters.

#         Parameters:
#         -----------
#         grads : QuantumParams
#             Gradient array for quantum model.

#         Returns:
#         --------
#         QuantumModuleState
#             Updated QuantumModuleState instance with applied gradients.
#         """
#         updates, new_opt_state = self.q_optimizer.update(
#             grads, self.q_opt_state, self.q_params)

#         new_params = optax.apply_updates(
#             self.q_params, updates)

#         return self.replace(
#             step=self.step + 1,
#             q_params=new_params,
#             q_opt_state=new_opt_state
#         )

#     def shard(
#         self,
#         sharding: NamedSharding
#     ) -> "QuantumModuleState":
#         """
#         Shards the current QuantumModuleState instance across
#         specified devices.

#         Parameters
#         ----------
#         sharding : NamedSharding
#             The sharding configuration specifying how to distribute
#             the state across devices.

#         Returns
#         -------
#         QuantumModuleState
#             The sharded state distributed according to the provided
#             sharding configuration.
#         """
#         q_state_replicated = jax.device_put_replicated(
#             self, list(sharding.device_set))
#         q_state_sharded = jax.device_put(q_state_replicated, sharding)

#         return q_state_sharded


# class HybridModuleState(PyTreeNode):
#     """
#     Represents the state of a hybrid model. Handles gradients
#     application and storing of HybridModule parameters.

#     Attributes
#     ----------
#     model_type : ModuleType
#         The type of model, fixed to 'HYBRID'.
#     step : Union[int, jax.Array]
#         Current training step.
#     random_seed : Union[int, jax.Array]
#         Random seed for reproducibility.
#     h_module : HybridModule
#         The hybrid model module.
#     c_params : ClassicalParams
#         Parameters of the classical components.
#     batch_stats : BatchStats
#         Batch statistics of the classical components.
#     q_params : QuantumParams
#         Parameters of the quantum components.
#     c_optimizer : GradientTransformation
#         Optimizer for classical model parameters.
#     q_optimizer : GradientTransformation
#         Optimizer for quantum model parameters.
#     c_opt_state : OptState
#         Classical optimizer state.
#     q_opt_state : OptState
#         Quantum optimizer state.
#     amp_policy : jmp.Policy
#         Automatic mixed-precision training policy.
#     loss_scale : LossScale
#         Loss scale for mixed-precision training.
#     """
#     module_type: ModuleType
#     step: Union[int, jax.Array]
#     random_seed: Union[int, jax.Array]
#     h_module: HybridModule = field(pytree_node=False)
#     h_params: ModuleParams = field(pytree_node=True)
#     batch_stats: BatchStats = field(pytree_node=True)
#     optimizer: GradientTransformation = field(pytree_node=False)
#     opt_state: OptState = field(pytree_node=True)
#     amp_policy: jmp.Policy = field(pytree_node=False)
#     loss_scale: LossScale = field(pytree_node=True)

#     @property
#     def module_name(self):
#         """Return the name of the module class."""
#         return self.h_module.name

#     @property
#     def num_parameters(self) -> int:
#         """Return the number of trainable classical model parameters."""
#         num_c_params = 0
#         num_q_params = 0

#         for _, val in self.c_params:
#             num_c_params += sum(
#                 x.size for x in jax.tree.leaves(val))

#         for _, val in self.q_params:
#             num_q_params += len(val.ravel())

#         return num_c_params + num_q_params

#     @staticmethod
#     def _init_parameters(
#         h_module: HybridModule,
#         random_seed: int,
#         amp_policy: jmp.Policy
#     ) -> tuple[ClassicalParams, BatchStats, QuantumParams, int]:
#         """
#         Initializes hybrid model parameters.

#         Parameters:
#         -----------
#         h_module : HybridModule
#             Module containing the quantum model.
#         random_seed : int
#             Random seed for reproducibility.
#         amp_policy : jmp.Policy
#             Automatic mixed-precision training policy.

#         Returns:
#         --------
#         tuple[ClassicalParams, BatchStats, QuantumParams, int]
#             Initialized parameters for all model components.
#         """
#         idx = 0

#         # Instantiate parameters dataclasses
#         h_params = ModuleParams()
#         batch_stats = BatchStats()

#         # Iterate over module components and init parameters
#         for m in h_module.components:
#             if isinstance(m, ClassicalModule):
#                 params, stats = ClassicalModuleState.init_parameters(
#                     c_module=m,
#                     random_seed=random_seed,
#                     amp_policy=amp_policy
#                 )
#                 h_params[f"{ModuleType.CLASSICAL}_{c_idx}"] = params
#                 batch_stats[f"{ModuleType.CLASSICAL}_{c_idx}"] = stats
#                 random_seed += 1
#                 c_idx += 1

#             if isinstance(m, QuantumModule):
#                 params, _ = QuantumModuleState.init_parameters(
#                     q_module=m, random_seed=random_seed)
#                 h_params[f"{ModuleType.QUANTUM}_{q_idx}"] = params
#                 random_seed += 1
#                 q_idx += 1

#         return c_params, batch_stats, q_params, random_seed

#     @classmethod
#     def create(
#         cls, *,
#         hybrid_module: HybridModule,
#         c_optimizer: GradientTransformation,
#         q_optimizer: GradientTransformation,
#         amp_policy: jmp.Policy = None
#     ) -> "HybridModuleState":
#         """
#         Creates a new instance of HybridModuleState.

#         Parameters:
#         -----------
#         hybrid_module : HybridModule
#             Module containing the quantum model.
#         c_optimizer : GradientTransformation
#             Optimizer for classical model parameters.
#         q_optimizer : GradientTransformation
#             Optimizer for quantum model parameters.
#         amp_policy : jmp.Policy
#             Automatic mixed-precision training policy.

#         Returns:
#         --------
#         HybridModuleState
#             Initialized instance of HybridModuleState.
#         """
#         # Set the mixed-precision policy and loss scalling
#         amp_policy, loss_scale = set_amp_policy(
#             amp_policy=amp_policy)

#         # Initialize the parameters
#         (
#             c_params,
#             batch_stats,
#             q_params,
#             random_seed
#         ) = cls._init_parameters(
#             h_module=hybrid_module,
#             random_seed=0,
#             amp_policy=amp_policy
#         )

#         # Initiate the parameters optimizers
#         c_opt_state = c_optimizer.init(c_params)
#         q_opt_state = q_optimizer.init(q_params)

#         # Return the initialized model state instance
#         return cls(
#             module_type=ModuleType.HYBRID,
#             step=0,
#             random_seed=random_seed,
#             h_module=hybrid_module,
#             c_params=c_params,
#             batch_stats=batch_stats,
#             q_params=q_params,
#             c_optimizer=c_optimizer,
#             q_optimizer=q_optimizer,
#             c_opt_state=c_opt_state,
#             q_opt_state=q_opt_state,
#             amp_policy=amp_policy,
#             loss_scale=loss_scale
#         )

#     def sample_parameters(self) -> "HybridModuleState":
#         """
#         Samples new hybrid model parameters.

#         Returns:
#         --------
#         HybridModuleState
#             Updated HybridModuleState instance with sampled parameters.
#         """
#         random_seed = self.random_seed + 1

#         (
#             c_params,
#             batch_stats,
#             q_params,
#             random_seed
#         ) = self._init_parameters(
#             h_module=self.h_module,
#             random_seed=random_seed,
#             amp_policy=self.amp_policy
#         )

#         return self.replace(
#             c_params=c_params,
#             batch_stats=batch_stats,
#             q_params=q_params,
#             random_seed=random_seed
#         )

#     def apply_gradients(
#         self,
#         c_grads: ClassicalParams,
#         q_grads: QuantumParams
#     ) -> "HybridModuleState":
#         """
#         Applies gradients to update hybrid model parameters.

#         Parameters:
#         -----------
#         c_grads : ClassicalParams
#             Gradient array for classical models.
#         q_grads : QuantumParams
#             Gradient array for quantum models.

#         Returns:
#         --------
#         HybridModuleState
#             Updated HybridModuleState instance with applied gradients.
#         """
#         # Apply classical gradients
#         if self.loss_scale is not None:
#             c_grads = self.loss_scale.unscale(c_grads)
#             grads_finite = jmp.all_finite(c_grads)
#             loss_scale = self.loss_scale.adjust(grads_finite)

#             # If gradients are finite, apply the updates
#             def update_if_finite(_):
#                 updates, new_c_opt_state = self.c_optimizer.update(
#                     c_grads, self.c_opt_state, self.c_params)
#                 new_c_params = optax.apply_updates(self.c_params, updates)
#                 return new_c_params, new_c_opt_state

#             # If gradients are not finite, skip applying the updates
#             def skip_update(_):
#                 return self.c_params, self.c_opt_state

#             new_c_params, new_c_opt_state = jax.lax.cond(
#                 grads_finite,
#                 update_if_finite,
#                 skip_update,
#                 operand=None
#             )
#         else:
#             loss_scale = None

#             # If no loss scale is used, apply gradients directly
#             updates, new_c_opt_state = self.c_optimizer.update(
#                 c_grads, self.c_opt_state, self.c_params)
#             new_c_params = optax.apply_updates(self.c_params, updates)

#         # Apply quantum gradients
#         updates, new_q_opt_state = self.q_optimizer.update(
#             q_grads, self.q_opt_state, self.q_params)
#         new_q_params = optax.apply_updates(
#             self.q_params, updates)

#         return self.replace(
#             step=self.step + 1,
#             c_params=new_c_params,
#             q_params=new_q_params,
#             c_opt_state=new_c_opt_state,
#             q_opt_state=new_q_opt_state,
#             loss_scale=loss_scale
#         )

#     def shard(
#         self,
#         sharding: NamedSharding
#     ) -> "HybridModuleState":
#         """
#         Shards the current HybridModuleState instance across
#         specified devices.

#         Parameters
#         ----------
#         sharding : NamedSharding
#             The sharding configuration specifying how to distribute
#             the state across devices.

#         Returns
#         -------
#         HybridModuleState
#             The sharded state distributed according to the provided
#             sharding configuration.
#         """
#         h_state_replicated = jax.device_put_replicated(
#             self, list(sharding.device_set))
#         h_state_sharded = jax.device_put(h_state_replicated, sharding)

#         return h_state_sharded


# ModuleState = Union[
#     QuantumModuleState, ClassicalModuleState, HybridModuleState
# ]

ModuleState = Union[
    ClassicalModuleState
]
