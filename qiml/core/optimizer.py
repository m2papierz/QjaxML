"""
Module providing optimizer classes for classical, quantum, and hybrid models.
"""
import time
from functools import partial
from abc import abstractmethod
from pathlib import Path

from typing import Callable
from typing import Any
from typing import Union
from typing import Tuple
from typing import Dict
from typing import Optional

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from jax.sharding import NamedSharding

from qiml.core.modules import Module
from qiml.core.modules import ModuleType
from qiml.core.modules import ClassicalModule
# from qiml.core.modules import QuantumModule
# from qiml.core.modules import HybridModule

from qiml.core.state import ModuleState
from qiml.core.state import ClassicalModuleState
# from qiml.core.state import QuantumModuleState
# from qiml.core.state import HybridModuleState

from qiml.core.parameters import ModuleParams
from qiml.core.parameters import BatchStats
from qiml.core.parameters import ClassicalUpdates

from qiml.utils.mixed_precision import LossScale
from qiml.utils.dataloading import JaxDataloader
from qiml.utils.checkpoint import save_checkpoint
from qiml.utils.logging import Logger

# pylint: disable=E0202
# pylint: disable=W0221


class OptimizerBase:
    """
    Base optimizer class.

    Parameters
    ----------
    module : Module
        The model to be optimized.
    module_state : ModuleState
        The state of the Module.
    loss_fn : Callable
        Loss function to be used.
    jitted : bool
        Whether to JIT compile the computations.
    logger : Optional[Logger]
        Logger for logging information, by default None.
    ckpt_dir : Optional[Path]
        Directory for saving checkpoints, by default None.
    sharding : Optional[NamedSharding], optional
        Sharding strategy for distributed training, by default None.
    """
    def __init__(
        self,
        module: Module,
        module_state: ModuleState,
        loss_fn: Callable,
        jitted: bool,
        logger: Optional[Logger] = None,
        ckpt_dir: Optional[Path] = None,
        sharding: Optional[NamedSharding] = None
    ) -> None:
        self.module = module
        self.module_state = module_state
        self.jitted = jitted
        self.sharding = sharding

        self._loss_fn = loss_fn
        self._logger = logger
        self._ckpt_dir = ckpt_dir

        if sharding is not None:
            self._train_step = jax.pmap(self._train_step)
            self._val_step = jax.pmap(self._val_step)
            self.module_state = module_state.shard(sharding=sharding)

    def tree_flatten(self):
        """Flatten the object for JAX transformations."""
        return [], {
            'module': self.module,
            'module_state': self.module_state,
            'loss_fn': self._loss_fn,
            'logger': self._logger,
            'ckpt_dir': self._ckpt_dir,
            'jitted': self.jitted
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Unflatten the object for JAX transformations."""
        return cls(*children, **aux_data)

    @abstractmethod
    def _compute_loss(self, *args, **kwargs):
        """Compute the loss for a batch of data."""
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _compute_val_loss(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        module_state: ModuleState
    ) -> float:
        """Compute the validation loss for a batch of data."""
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        module_state: ModuleState
    ) -> Dict[str, Any]:
        """Perform the backward pass and compute gradients"""
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _apply_updates(
        self,
        module_state: ModuleState,
        outputs: Dict[str, Any]
    ) -> ModuleState:
        """Apply updates to the model state."""
        raise NotImplementedError("Subclasses must implement this method.")

    def _train_step(
        self,
        module_state: ModuleState,
        batch_xs: jax.Array,
        batch_ys: jax.Array
    ) -> Tuple[float, ModuleState]:
        """
        Perform a single training step.

        Parameters
        ----------
        module_state : ModuleState
            Current state of the model.
        batch_xs : jax.Array
            Input batch.
        batch_ys : jax.Array
            Target batch.

        Returns
        -------
        Tuple[float, ModuleState]
            Training loss and updated model state.
        """
        outputs = jax.vmap(
            self._backward_pass,
            in_axes=(0, 0, None)
        )(batch_xs, batch_ys, module_state)

        # Compute the mean loss
        train_loss = jnp.mean(outputs['loss'])

        module_state = self._apply_updates(
            module_state=module_state, outputs=outputs)

        return train_loss, module_state

    def _val_step(
        self,
        module_state: ModuleState,
        batch_xs: jax.Array,
        batch_ys: jax.Array
    ) -> float:
        """
        Perform a single validation step.

        Parameters
        ----------
        module_state : ModuleState
            Current state of the model.
        batch_xs : jax.Array
            Input batch.
        batch_ys : jax.Array
            Target batch.

        Returns
        -------
        float
            Validation loss.
        """
        # Apply vmap to vectorize the loss computation over batches
        val_losses = jax.vmap(
            self._compute_val_loss,
            in_axes=(0, 0, None)
        )(batch_xs, batch_ys, module_state)

        # Compute the mean validation loss across all batches
        return jnp.mean(val_losses)

    def fit(
        self,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        epochs: int
    ) -> ModuleState:
        """
        Fit the model to the training data.

        Parameters
        ----------
        train_dataloader : JaxDataloader
            Dataloader for training data.
        val_dataloader : JaxDataloader
            Dataloader for validation data.
        epochs : int
            Number of epochs to train the model.

        Returns
        -------
        ModuleState
            The update state of the model.
        """
        best_val_loss = float('inf')

        # Convert dataloaders to vectorized vmap format
        xs_train, ys_train = train_dataloader.to_vmap()
        xs_val, ys_val = val_dataloader.to_vmap()

        for epoch in range(epochs):
            time_start = time.time()

            # Perform a single train step
            train_loss, self.module_state = self._train_step(
                module_state=self.module_state,
                batch_xs=xs_train,
                batch_ys=ys_train)

            # Perform a single validation step
            val_loss = self._val_step(
                module_state=self.module_state,
                batch_xs=xs_val,
                batch_ys=ys_val)

            # Scale the losses if mixed-precision is used
            if self.module_state.loss_scale is not None:
                scaler = self.module_state.loss_scale
                train_loss = scaler.unscale(train_loss)
                val_loss = scaler.unscale(val_loss)

            # Average losses across devices
            train_loss = jnp.mean(train_loss)
            val_loss = jnp.mean(val_loss)

            # Log epoch training information
            if self._logger:
                self._logger.info(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"train_loss: {train_loss:.5f} - "
                    f"val_loss: {val_loss:.5f} - "
                    f"time/epoch: {time.time() - time_start:.5f} sec"
                )

            # Save the best model checkpoint
            if self._ckpt_dir:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        path=self._ckpt_dir,
                        state=self.module_state,
                        epoch=epoch
                    )

        if self._logger:
            self._logger.success("Training completed!")

        return self.module_state


@register_pytree_node_class
class _ClassicalOptimizer(OptimizerBase):
    """
    Optimizer class for optimization of classical model parameters.

    Parameters
    ----------
    module : ClassicalModule
        The classical model to be optimized.
    module_state : ClassicalModuleState
        The state of the classical model.
    loss_fn : Callable
        Loss function to be used.
    jitted : bool
        Whether to JIT compile the computations.
    logger : Optional[Logger]
        Logger for logging information, by default None.
    ckpt_dir : Optional[Path]
        Directory for saving checkpoints, by default None.
    sharding : Optional[NamedSharding], optional
        Sharding strategy for distributed training, by default None.
    """
    def __init__(
        self,
        module: ClassicalModule,
        module_state: ClassicalModuleState,
        loss_fn: Callable,
        jitted: bool,
        logger: Optional[Logger] = None,
        ckpt_dir: Optional[Path] = None,
        sharding: Optional[NamedSharding] = None
    ) -> None:
        super().__init__(
            module=module,
            module_state=module_state,
            loss_fn=loss_fn,
            jitted=jitted,
            logger=logger,
            ckpt_dir=ckpt_dir,
            sharding=sharding
        )

        if self.jitted:
            self._compute_loss = partial(
                jax.jit(self._compute_loss, static_argnums=(4,)))
            self._compute_val_loss = jax.jit(self._compute_val_loss)
            self._backward_pass = jax.jit(self._backward_pass)
            self._apply_updates = jax.jit(self._apply_updates)

    def _compute_loss(
        self,
        params: ModuleParams,
        batch_stats: BatchStats,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        training: bool,
        loss_scale: LossScale
    ) -> Tuple[float, ClassicalUpdates]:
        """Compute the loss for a batch of data."""
        logits, updates = self.module(
            params=params,
            batch_stats=batch_stats,
            x=batch_xs, training=training
        )

        loss_val = self._loss_fn(logits, batch_ys).mean()

        if loss_scale is not None:
            loss_val = loss_scale.scale(loss_val)

        if training:
            return loss_val, updates
        return loss_val

    def _compute_val_loss(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        module_state: ClassicalModuleState
    ) -> float:
        """Compute the validation loss for a batch of data."""
        return self._compute_loss(
            params=module_state.params,
            batch_stats=module_state.batch_stats,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=False,
            loss_scale=module_state.loss_scale
        )

    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        module_state: ClassicalModuleState
    ) -> Dict[str, Any]:
        """Perform the backward pass and compute gradients"""
        # Define the gradients computation function
        grad_fn = jax.value_and_grad(
            self._compute_loss, argnums=0, has_aux=True)

        # Compute gradients and the loss value for the batch of data
        (loss, updates), grads = grad_fn(
            module_state.params,
            batch_stats=module_state.batch_stats,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=True,
            loss_scale=module_state.loss_scale
        )

        return {
            "loss": loss,
            "updates": updates,
            "grads": grads
        }

    def _apply_updates(
        self,
        module_state: ClassicalModuleState,
        outputs: Dict[str, Any],
    ) -> ClassicalModuleState:
        """Apply updates to the model state."""
        # Compute the mean of the gradients across the batch
        mean_grads = jax.tree.map(
            lambda x: jnp.mean(x, axis=0), outputs['grads'])

        # Update the model state with the mean gradients
        module_state = module_state.apply_gradients(
            grads=mean_grads)

        # If using batch normalization, update the batch statistics
        if self.module.batch_norm:
            mean_updates = jax.tree.map(
                lambda x: jnp.mean(x, axis=0), outputs["updates"])
            batch_stats = BatchStats(params=mean_updates.get(
                    "batch_stats", module_state.batch_stats))
            module_state = module_state.replace(
                batch_stats=batch_stats
            )

        return module_state


# @register_pytree_node_class
# class _QuantumOptimizer(OptimizerBase):
#     """
#     Optimizer class for optimization of quantum model parameters.

#     Parameters
#     ----------
#     module : QuantumModule
#         The quantum model to be optimized.
#     module_state : QuantumModuleState
#         The state of the quantum model.
#     loss_fn : Callable
#         Loss function to be used.
#     jitted : bool
#         Whether to JIT compile the computations.
#     logger : Optional[Logger]
#         Logger for logging information, by default None.
#     ckpt_dir : Optional[Path]
#         Directory for saving checkpoints, by default None.
#     sharding : Optional[NamedSharding], optional
#         Sharding strategy for distributed training, by default None.
#     """
#     def __init__(
#         self,
#         module: QuantumModule,
#         module_state: QuantumModuleState,
#         loss_fn: Callable,
#         jitted: bool,
#         logger: Optional[Logger] = None,
#         ckpt_dir: Optional[Path] = None,
#         sharding: Optional[NamedSharding] = None
#     ) -> None:
#         super().__init__(
#             module=module,
#             module_state=module_state,
#             loss_fn=loss_fn,
#             jitted=jitted,
#             logger=logger,
#             ckpt_dir=ckpt_dir,
#             sharding=sharding
#         )

#         if self.jitted:
#             self._compute_loss = jax.jit(self._compute_loss)
#             self._compute_val_loss = jax.jit(self._compute_val_loss)
#             self._backward_pass = jax.jit(self._backward_pass)
#             self._apply_updates = jax.jit(self._apply_updates)

#     def _compute_loss(
#         self,
#         q_params: QuantumParams,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array
#     ) -> float:
#         """Compute the loss for a batch of data."""
#         logits = self.module(
#             q_params=q_params, x=batch_xs, return_probs=False)

#         return self._loss_fn(logits, batch_ys).mean()

#     def _compute_val_loss(
#         self,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array,
#         module_state: QuantumModuleState
#     ) -> float:
#         """Compute the validation loss for a batch of data."""
#         return self._compute_loss(  # pylint: disable=E1102
#             q_params=module_state.q_params,
#             batch_xs=batch_xs,
#             batch_ys=batch_ys
#         )

#     def _backward_pass(
#         self,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array,
#         module_state: QuantumModuleState
#     ) -> Dict[str, Any]:
#         """Perform the backward pass and compute gradients."""
#         # Define the gradients computation function
#         grad_fn = jax.value_and_grad(
#             self._compute_loss, argnums=0, has_aux=False)

#         # Compute gradients and the loss value for the batch of data
#         loss, grads = grad_fn(
#             module_state.q_params,
#             batch_xs=batch_xs,
#             batch_ys=batch_ys
#         )

#         return {"loss": loss, "grads": grads}

#     def _apply_updates(
#         self,
#         module_state: QuantumModuleState,
#         outputs: dict[str, Any],
#     ) -> QuantumModuleState:
#         """Apply updates to the model state."""
#         # Compute the mean of the gradients across the batch
#         mean_grads = jax.tree.map(
#             lambda x: jnp.mean(x, axis=0), outputs['grads'])

#         # Update the model state with the mean gradients
#         module_state = module_state.apply_gradients(grads=mean_grads)

#         return module_state


# @register_pytree_node_class
# class _HybridOptimizer(OptimizerBase):
#     """
#     Optimizer class for optimization of hybrid model parameters.

#     Parameters
#     ----------
#     module : HybridModule
#         The hybrid model to be optimized.
#     module_state : HybridModuleState
#         The state of the hybrid model.
#     loss_fn : Callable
#         Loss function to be used.
#     jitted : bool
#         Whether to JIT compile the computations.
#     logger : Optional[Logger]
#         Logger for logging information, by default None.
#     ckpt_dir : Optional[Path]
#         Directory for saving checkpoints, by default None.
#     sharding : Optional[NamedSharding], optional
#         Sharding strategy for distributed training, by default None.
#     """
#     def __init__(
#         self,
#         module: HybridModule,
#         module_state: HybridModuleState,
#         loss_fn: Callable,
#         jitted: bool,
#         logger: Optional[Logger] = None,
#         ckpt_dir: Optional[Path] = None,
#         sharding: Optional[NamedSharding] = None
#     ) -> None:
#         super().__init__(
#             module=module,
#             module_state=module_state,
#             loss_fn=loss_fn,
#             jitted=jitted,
#             logger=logger,
#             ckpt_dir=ckpt_dir,
#             sharding=sharding
#         )

#         if self.jitted:
#             self._compute_loss = partial(
#                 jax.jit(self._compute_loss, static_argnums=(5,)))
#             self._compute_val_loss = jax.jit(self._compute_val_loss)
#             self._backward_pass = jax.jit(self._backward_pass)
#             self._apply_updates = jax.jit(self._apply_updates)

#     def _compute_loss(
#         self,
#         c_params: ClassicalParams,
#         q_params: QuantumParams,
#         batch_stats: BatchStats,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array,
#         training: bool,
#         loss_scale: LossScale
#     ) -> Union[float, Tuple[float, ClassicalUpdates]]:
#         """Compute the loss for a batch of data."""
#         logits, updates = self.module(
#             c_params=c_params,
#             q_params=q_params,
#             batch_stats=batch_stats,
#             x=batch_xs,
#             c_training=training,
#             q_return_probs=False
#         )

#         loss_val = self._loss_fn(logits, batch_ys).mean()

#         if loss_scale is not None:
#             loss_val = loss_scale.scale(loss_val)

#         if training:
#             return loss_val, updates
#         return loss_val

#     def _compute_val_loss(
#         self,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array,
#         module_state: HybridModuleState
#     ) -> float:
#         """Compute the validation loss for a batch of data."""
#         return self._compute_loss(
#             c_params=module_state.c_params,
#             batch_stats=module_state.batch_stats,
#             q_params=module_state.q_params,
#             batch_xs=batch_xs,
#             batch_ys=batch_ys,
#             training=False,
#             loss_scale=module_state.loss_scale
#         )

#     def _backward_pass(
#         self,
#         batch_xs: jax.Array,
#         batch_ys: jax.Array,
#         module_state: HybridModuleState,
#     ) -> Dict[str, Any]:
#         """Perform the backward pass and compute gradients."""
#         # Define the gradients computation function
#         grad_fn = jax.value_and_grad(
#             self._compute_loss, argnums=(0, 1), has_aux=True)

#         # Compute gradients and the loss value for the batch of data
#         (loss, updates), (c_grads, q_grads) = grad_fn(
#             module_state.c_params,
#             module_state.q_params,
#             batch_stats=module_state.batch_stats,
#             batch_xs=batch_xs,
#             batch_ys=batch_ys,
#             training=True,
#             loss_scale=module_state.loss_scale
#         )

#         return {
#             "loss": loss,
#             "updates": updates,
#             "c_grads": c_grads,
#             "q_grads": q_grads
#         }

#     def _apply_updates(
#         self,
#         module_state: HybridModuleState,
#         outputs: Dict[str, Any],
#     ) -> HybridModuleState:
#         """Apply updates to the model state."""
#         # Compute the mean of the gradients across the batch
#         mean_c_grads = jax.tree.map(
#             lambda x: jnp.mean(x, axis=0), outputs['c_grads'])
#         mean_q_grads = jax.tree.map(
#             lambda x: jnp.mean(x, axis=0), outputs['q_grads'])

#         # Update the model state with the mean gradients
#         module_state = module_state.apply_gradients(
#             c_grads=mean_c_grads, q_grads=mean_q_grads)

#         # If using batch normalization, update the batch statistics
#         if self.module.batch_norm:
#             mean_updates = jax.tree.map(
#                 lambda x: jnp.mean(x, axis=0), outputs["updates"])
#             batch_stats = BatchStats(params=mean_updates.get(
#                     "batch_stats", module_state.batch_stats))
#             module_state = module_state.replace(
#                 batch_stats=batch_stats
#             )

#         return module_state


# class ParametersOptimizer:
#     """
#     Factory class for selecting the appropriate optimizer based
#     on the model type.

#     Parameters
#     ----------
#     module : Module
#         The model to be optimized.
#     module_state : ModuleState
#         The current state of the model.
#     loss_fn : Callable
#         The loss function used for training.
#     jitted : bool
#         Whether to JIT compile the computations.
#     logger : Optional[Logger]
#         Logger for logging information, by default None.
#     ckpt_dir : Optional[Path]
#         Directory for saving checkpoints, by default None.
#     sharding : Optional[NamedSharding], optional
#         Sharding strategy for distributed training, by default None.

#     Returns
#     -------
#     OptimizerBase
#         An instance of the appropriate optimizer class.
#     """
#     def __new__(
#         cls,
#         module: Module,
#         module_state: ModuleState,
#         loss_fn: Callable,
#         jitted: bool,
#         logger: Optional[Logger] = None,
#         ckpt_dir: Optional[Path] = None,
#         sharding: Optional[NamedSharding] = None
#     ):
#         # Dictionary mapping model types to their respective optimizer classes
#         optimizer_mapping = {
#             ModuleType.CLASSICAL: _ClassicalOptimizer,
#             ModuleType.QUANTUM: _QuantumOptimizer,
#             ModuleType.HYBRID: _HybridOptimizer
#         }

#         # Retrieve the appropriate optimizer class based on the model type
#         optimizer_class = optimizer_mapping.get(module_state.module_type)

#         # Create an instance of the selected optimizer class
#         instance = super(ParametersOptimizer, cls).__new__(optimizer_class)

#         # Initialize the instance with the provided model and model state
#         optimizer_class.__init__(
#             instance,
#             module=module,
#             module_state=module_state,
#             loss_fn=loss_fn,
#             jitted=jitted,
#             logger=logger,
#             ckpt_dir=ckpt_dir,
#             sharding=sharding
#         )

#         # Return the initialized instance
#         return instance
