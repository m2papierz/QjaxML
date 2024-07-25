"""
Module providing optimizer classes for classical, quantum, and hybrid models.
"""
import time
from functools import partial
from collections import OrderedDict
from abc import abstractmethod

from typing import Callable
from typing import Union
from typing import Any

import jax
import jaxlib
import jax.numpy as jnp
from flax.core import FrozenDict
from jax.tree_util import register_pytree_node_class

from qiml.common import ModelType
from qiml.core.model import ClassicalModel
from qiml.core.model import QuantumModel
from qiml.core.model import HybridModel
from qiml.core.state import ClassicalModelState
from qiml.core.state import QuantumModelState
from qiml.core.state import HybridModelState
from qiml.training.loss_scale import LossScale
from qiml.utils.dataloading import JaxDataloader
from qiml.utils.logging import Logger

Model = Union[ClassicalModel, QuantumModel, HybridModel]
ModelState = Union[ClassicalModelState, QuantumModelState, HybridModelState]

# pylint: disable=E0202

# TODO : Add checkpointing


class OptimizerBase:
    def __init__(
        self,
        model: Model,
        model_state: ModelState,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        loss_fn: Callable,
        logger: Logger,
        device: jaxlib.xla_extension.Device,
        jitted: bool
    ) -> None:
        self.model = model
        self.model_state = model_state
        self.device = device
        self.jitted = jitted

        self._train_dataloader = train_dataloader
        self._val_dataloader = val_dataloader
        self._loss_fn = loss_fn
        self._logger = logger

    def tree_flatten(self):
        return [], {
            'model': self.model,
            'model_state': self.model_state,
            'train_dataloader': self._train_dataloader,
            'val_dataloader': self._val_dataloader,
            'loss_fn': self._loss_fn,
            'device': self.device,
            'jitted': self.jitted
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)

    @abstractmethod
    def _compute_loss(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _compute_val_loss(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: ModelState
    ) -> float:
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: ModelState
    ) -> dict[str, Any]:
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def _apply_updates(
        self,
        model_state: ModelState,
        outputs: dict[str, Any]
    ) -> ModelState:
        raise NotImplementedError("Subclasses must implement this method.")

    def _train_step(
        self,
        model_state: ModelState,
        batch_xs: jax.Array,
        batch_ys: jax.Array
    ) -> tuple[float, ModelState]:
        # Apply vmap to vectorize the backward pass over batches
        outputs = jax.vmap(
            self._backward_pass,
            in_axes=(0, 0, None)
        )(batch_xs, batch_ys, model_state)

        # Compute the mean loss
        train_loss = jnp.mean(outputs['loss'])

        model_state = self._apply_updates(
            model_state=model_state, outputs=outputs)

        return train_loss, model_state

    def _val_step(
        self,
        model_state: ModelState,
        batch_xs: jax.Array,
        batch_ys: jax.Array
    ) -> float:
        # Apply vmap to vectorize the loss computation over batches
        val_losses = jax.vmap(
            self._compute_val_loss,
            in_axes=(0, 0, None)
        )(batch_xs, batch_ys, model_state)

        # Compute the mean validation loss across all batches
        return jnp.mean(val_losses)

    def fit(
        self,
        epochs: int
    ) -> None:
        xs_train, ys_train = self._train_dataloader.to_array()
        xs_val, ys_val = self._val_dataloader.to_array()

        with jax.default_device(self.device):
            for epoch in range(epochs):
                time_start = time.time()

                train_loss, self.model_state = self._train_step(
                    model_state=self.model_state,
                    batch_xs=xs_train,
                    batch_ys=ys_train
                )

                val_loss = self._val_step(
                    model_state=self.model_state,
                    batch_xs=xs_val,
                    batch_ys=ys_val
                )

                if self.model_state.loss_scale is not None:
                    scaler = self.model_state.loss_scale
                    train_loss = scaler.unscale(train_loss)
                    val_loss = scaler.unscale(val_loss)

                self._logger.info(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"train_loss: {train_loss:.5f} - "
                    f"val_loss: {val_loss:.5f} - "
                    f"time/epoch: {time.time() - time_start:.5f} sec"
                )

        self._logger.success("Training completed!")


@register_pytree_node_class
class _ClassicalOptimizer(OptimizerBase):
    def __init__(
        self,
        model: Model,
        model_state: ModelState,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        loss_fn: Callable,
        logger: Logger,
        device: jaxlib.xla_extension.Device,
        jitted: bool
    ) -> None:
        super().__init__(
            model=model,
            model_state=model_state,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            jitted=jitted
        )

        if self.jitted:
            self._compute_loss = partial(
                jax.jit(self._compute_loss, static_argnums=(4,)))
            self._compute_val_loss = jax.jit(self._compute_val_loss)
            self._backward_pass = jax.jit(self._backward_pass)
            self._apply_updates = jax.jit(self._apply_updates)

    def _compute_loss(  # pylint: disable=W0221
        self,
        c_params: FrozenDict[str, Any],
        batch_stats: FrozenDict[str, Any],
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        training: bool,
        loss_scale: LossScale
    ):
        logits, updates = self.model(
            c_params=c_params,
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
        model_state: ClassicalModelState
    ) -> float:
        return self._compute_loss(
            c_params=model_state.c_params,
            batch_stats=model_state.batch_stats,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=False,
            loss_scale=model_state.loss_scale
        )

    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: ClassicalModelState
    ) -> dict[str, Any]:
        # Define the gradients computation function
        grad_fn = jax.value_and_grad(
            self._compute_loss, argnums=0, has_aux=True)

        # Compute gradients and the loss value for the batch of data
        (loss, updates), grads = grad_fn(
            model_state.c_params,
            batch_stats=model_state.batch_stats,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=True,
            loss_scale=model_state.loss_scale
        )

        return {
            "loss": loss,
            "updates": updates,
            "grads": grads
        }

    def _apply_updates(
        self,
        model_state: ClassicalModelState,
        outputs: dict[str, Any],
    ) -> ClassicalModelState:
        # Compute the mean of the gradients across the batch
        mean_grads = jax.tree.map(
            lambda x: jnp.mean(x, axis=0), outputs['grads'])

        # Update the model state with the mean gradients
        model_state = model_state.apply_gradients(grads=mean_grads)

        # If using batch normalization, update the batch statistics
        if self.model.batch_norm:
            mean_updates = jax.tree.map(
                lambda x: jnp.mean(x, axis=0), outputs["updates"])
            model_state = model_state.replace(
                batch_stats=mean_updates.get(
                    "batch_stats", model_state.batch_stats)
            )

        return model_state


@register_pytree_node_class
class _QuantumOptimizer(OptimizerBase):
    def __init__(
        self,
        model: Model,
        model_state: ModelState,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        loss_fn: Callable,
        logger: Logger,
        device: jaxlib.xla_extension.Device,
        jitted: bool
    ) -> None:
        super().__init__(
            model=model,
            model_state=model_state,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            jitted=jitted
        )

        if self.jitted:
            self._compute_loss = jax.jit(self._compute_loss)
            self._compute_val_loss = jax.jit(self._compute_val_loss)
            self._backward_pass = jax.jit(self._backward_pass)
            self._apply_updates = jax.jit(self._apply_updates)

    def _compute_loss(  # pylint: disable=W0221
        self,
        q_params: FrozenDict[str, Any],
        batch_xs: jax.Array,
        batch_ys: jax.Array
    ):
        logits = self.model(
            q_params=q_params, x=batch_xs, return_probs=False)

        return self._loss_fn(logits, batch_ys).mean()

    def _compute_val_loss(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: QuantumModelState
    ) -> float:
        return self._compute_loss(
            q_params=model_state.q_params,
            batch_xs=batch_xs,
            batch_ys=batch_ys
        )

    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: QuantumModelState,
    ) -> dict[str, Any]:
        # Define the gradients computation function
        grad_fn = jax.value_and_grad(
            self._compute_loss, argnums=0, has_aux=False)

        # Compute gradients and the loss value for the batch of data
        loss, grads = grad_fn(
            model_state.q_params,
            batch_xs=batch_xs,
            batch_ys=batch_ys
        )

        return {"loss": loss, "grads": grads}

    def _apply_updates(
        self,
        model_state: QuantumModelState,
        outputs: dict[str, Any],
    ) -> QuantumModelState:
        # Compute the mean of the gradients across the batch
        mean_grads = jax.tree.map(
            lambda x: jnp.mean(x, axis=0), outputs['grads'])

        # Update the model state with the mean gradients
        model_state = model_state.apply_gradients(grads=mean_grads)

        return model_state


@register_pytree_node_class
class _HybridOptimizer(OptimizerBase):
    def __init__(
        self,
        model: Model,
        model_state: ModelState,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        loss_fn: Callable,
        logger: Logger,
        device: jaxlib.xla_extension.Device,
        jitted: bool
    ) -> None:
        super().__init__(
            model=model,
            model_state=model_state,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            jitted=jitted
        )

        if self.jitted:
            self._compute_loss = partial(
                jax.jit(self._compute_loss, static_argnums=(5,)))
            self._compute_val_loss = jax.jit(self._compute_val_loss)
            self._backward_pass = jax.jit(self._backward_pass)
            self._apply_updates = jax.jit(self._apply_updates)

    def _compute_loss(  # pylint: disable=W0221
        self,
        c_params: OrderedDict,
        q_params: OrderedDict,
        batch_stats: OrderedDict,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        training: bool,
        loss_scale: LossScale
    ):
        logits, updates = self.model(
            c_params=c_params,
            q_params=q_params,
            batch_stats=batch_stats,
            x=batch_xs,
            c_training=training,
            q_return_probs=False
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
        model_state: HybridModelState
    ) -> float:
        return self._compute_loss(
            c_params=model_state.c_params,
            batch_stats=model_state.batch_stats,
            q_params=model_state.q_params,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=False,
            loss_scale=model_state.loss_scale
        )

    def _backward_pass(
        self,
        batch_xs: jax.Array,
        batch_ys: jax.Array,
        model_state: HybridModelState,
    ) -> dict[str, Any]:
        # Define the gradients computation function
        grad_fn = jax.value_and_grad(
            self._compute_loss, argnums=(0, 1), has_aux=True)

        # Compute gradients and the loss value for the batch of data
        (loss, updates), (c_grads, q_grads) = grad_fn(
            model_state.c_params,
            model_state.q_params,
            batch_stats=model_state.batch_stats,
            batch_xs=batch_xs,
            batch_ys=batch_ys,
            training=True,
            loss_scale=model_state.loss_scale
        )

        return {
            "loss": loss,
            "updates": updates,
            "c_grads": c_grads,
            "q_grads": q_grads
        }

    def _apply_updates(
        self,
        model_state: HybridModelState,
        outputs: dict[str, Any],
    ) -> HybridModelState:
        # Compute the mean of the gradients across the batch
        mean_c_grads = jax.tree.map(
            lambda x: jnp.mean(x, axis=0), outputs['c_grads'])
        mean_q_grads = jax.tree.map(
            lambda x: jnp.mean(x, axis=0), outputs['q_grads'])

        # Update the model state with the mean gradients
        model_state = model_state.apply_gradients(
            c_grads=mean_c_grads, q_grads=mean_q_grads)

        # If using batch normalization, update the batch statistics
        if self.model.batch_norm:
            mean_updates = jax.tree.map(
                lambda x: jnp.mean(x, axis=0), outputs["updates"])
            model_state = model_state.replace(
                batch_stats=mean_updates.get(
                    "batch_stats", model_state.batch_stats)
            )

        return model_state


class ParametersOptimizer:
    """
    Factory class for selecting the appropriate optimizer based
    on the model type.

    Parameters
    ----------
    model : Model
        The model to be optimized.
    model_state : ModelState
        The current state of the model.
    train_dataloader : JaxDataloader
        DataLoader for the training dataset.
    val_dataloader : JaxDataloader
        DataLoader for the validation dataset.
    loss_fn : Callable
        The loss function used for training.

    Returns
    -------
    OptimizerBase
        An instance of the appropriate optimizerclass.
    """
    def __new__(
        cls,
        model: Model,
        model_state: ModelState,
        train_dataloader: JaxDataloader,
        val_dataloader: JaxDataloader,
        loss_fn: Callable,
        logger: Logger,
        device: jaxlib.xla_extension.Device,
        jitted: bool
    ):
        # Dictionary mapping model types to their respective optimizer classes
        optimizer_mapping = {
            ModelType.CLASSICAL: _ClassicalOptimizer,
            ModelType.QUANTUM: _QuantumOptimizer,
            ModelType.HYBRID: _HybridOptimizer
        }

        # Retrieve the appropriate optimizer class based on the model type
        optimizer_class = optimizer_mapping.get(model_state.model_type)

        # Create an instance of the selected optimizer class
        instance = super(ParametersOptimizer, cls).__new__(optimizer_class)

        # Initialize the instance with the provided model and model state
        optimizer_class.__init__(
            instance,
            model=model,
            model_state=model_state,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            jitted=jitted
        )

        # Return the initialized instance
        return instance
