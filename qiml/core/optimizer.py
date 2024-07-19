from functools import partial

from typing import Callable
from typing import Union

import jax
from torch.utils.data import DataLoader

from qiml.constants import ModelType
from qiml.core.model import ClassicalModel
from qiml.core.model import QuantumModel
from qiml.core.model import HybridModel
from qiml.core.state import ClassicalModelState
from qiml.core.state import QuantumModelState
from qiml.core.state import HybridModelState

Model = Union[ClassicalModel, QuantumModel, HybridModel]
ModelState = Union[ClassicalModelState, QuantumModelState, HybridModelState]


class ParametersOptimizer:
    def __init__(
        self,
        model: Model,
        model_state: ModelState
    ) -> None:
        self.model = model
        self.model_state = model_state

    @partial(jax.jit, static_argnums=(0,))
    def _train_step(
        self,
        model_state: ModelState,
        dataloader: DataLoader,
        loss_fn: Callable
    ) -> tuple[float, ModelState]:
        train_loss = 0.0

        for batch_x, batch_y in dataloader:
            outputs = self.model.backward_pass(
                x=batch_x, y=batch_y,
                model_state=model_state,
                loss_fn=loss_fn
            )

            if model_state.model_type == ModelType.CLASSICAL:
                model_state = model_state.apply_gradients(
                    grads=outputs["grads"])

                if self.model.batch_norm:
                    model_state = model_state.replace(
                        batch_state=outputs["batch_stats"])
            elif model_state.model_type == ModelType.QUANTUM:
                model_state = model_state.apply_gradients(
                    grads=outputs["grads"])
            else:
                model_state = model_state.apply_gradients(
                    c_grads=outputs["c_grads"],
                    q_grads=outputs["q_grads"])

                if self.model.batch_norm:
                    model_state = model_state.replace(
                        batch_state=outputs["batch_stats"])

            train_loss += outputs["loss"]

        train_loss = train_loss / len(dataloader)

        return train_loss, model_state

    @partial(jax.jit, static_argnums=(0,))
    def _val_step(
        self,
        model_state: ModelState,
        dataloader: DataLoader,
        loss_fn: Callable
    ) -> float:
        val_loss = 0.0

        for batch_x, batch_y in dataloader:
            if model_state.model_type == ModelType.CLASSICAL:
                logits, _ = self.model.forward_pass(
                    x=batch_x,
                    c_params=model_state.c_params,
                    batch_stats=model_state.batch_stats,
                    training=False
                )
            elif model_state.model_type == ModelType.QUANTUM:
                logits = self.model.forward_pass(
                    x=batch_x,
                    q_params=model_state.q_params,
                    return_probs=False
                )
            else:
                logits, _ = self.model.forward_pass(
                    x=batch_x,
                    c_params=model_state.c_params,
                    q_params=model_state.q_params,
                    batch_stats=model_state.batch_stats,
                    c_training=False,
                    q_return_probs=False
                )

            val_loss += loss_fn(logits, batch_y).mean()

        return val_loss / len(dataloader)

    def fit(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        loss_fn: Callable,
        epochs: int
    ) -> None:
        for epoch in range(epochs):
            train_loss, self.model_state = self._train_step(
                model_state=self.model_state,
                dataloader=train_dataloader,
                loss_fn=loss_fn)

            val_loss = self._val_step(
                model_state=self.model_state,
                dataloader=val_dataloader,
                loss_fn=loss_fn
            )

            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"train_loss: {train_loss:.5f} - "
                f"val_loss: {val_loss:.5f}"
            )
