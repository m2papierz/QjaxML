
"""
Module providing dataclasses for hybrid model parameters.
"""
from typing import Any
from typing import Dict

from flax import struct


def dict_like(cls):
    """
    Decorator that adds dictionary-like behavior to a class.

    Parameters
    ----------
    cls : class
        The class to be decorated.

    Returns
    -------
    class
        The decorated class with dictionary methods.
    """
    def make_method(_method):
        def method(self, *args, **kwargs):
            return getattr(self.params, _method)(*args, **kwargs)
        return method

    for _method in [
        '__getitem__', '__setitem__', '__delitem__', '__contains__',
        'keys', 'values', 'items', 'get', 'pop', 'popitem', 'update'
    ]:
        setattr(cls, _method, make_method(_method))

    return cls


@dict_like
@struct.dataclass
class ClassicalParams:
    """
    Parameters of the classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of classical parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class BatchStats:
    """
    Batch statistics of a classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of batch statistics.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class QuantumParams:
    """
    Parameters of the quantum module(s).

    Attributes
    ----------
    params : dict
        A dictionary of quantum parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


@dict_like
@struct.dataclass
class ClassicalUpdates:
    """
    Updates for the classical module(s).

    Attributes
    ----------
    params : dict
        A dictionary of classical parameters.
    """
    params: Dict[str, Any] = struct.field(default_factory=dict)

    def as_dict(self):
        """Returns the entire params dictionary."""
        return self.params


if __name__ == "__main__":
    import jax
    import optax
    from qiml.core.modules import ClassicalModule
    from qiml.core.state import ClassicalModuleState
    from qiml.models.classical.mlp import FullyConnected
    from qiml.core.optimizer import ParametersOptimizer
    from qiml.utils.dataloading import JaxDataset
    from qiml.utils.dataloading import JaxDataloader
    from qiml.utils.logging import Logger

    init_rng = jax.random.PRNGKey(42)
    x_train = jax.random.normal(init_rng, shape=(10, 5))
    y_train = jax.random.normal(init_rng, shape=(10, 5))
    x_val = jax.random.normal(init_rng, shape=(10, 5))
    y_val = jax.random.normal(init_rng, shape=(10, 5))

    train_dataset = JaxDataset(x_train, y_train)
    train_dataloader = JaxDataloader(train_dataset, batch_size=2)
    val_dataset = JaxDataset(x_val, y_val)
    val_dataloader = JaxDataloader(val_dataset, batch_size=2)

    mlp = FullyConnected(
        in_features=5,
        out_features=5,
        num_layers=2,
        layer_size=5,
        batch_norm=True
    )

    c_m = ClassicalModule(
        input_shape=x_train.shape,
        flax_module=mlp,
        batch_norm=True
    )

    c_state = ClassicalModuleState.create(
        c_module=c_m,
        c_optimizer=optax.adam(1e-3)
    )

    optimizer = ParametersOptimizer(
        module=c_m,
        module_state=c_state,
        loss_fn=optax.l2_loss,
        jitted=True,
        logger=Logger("A")
    )

    optimizer.fit(
        train_dataloader,
        val_dataloader,
        10
    )
