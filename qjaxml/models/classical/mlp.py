"""
Fully Connected Neural Network implementation.
"""
from typing import Union
from typing import List
from typing import Callable

import jmp
from flax import linen as nn
from qjaxml.models.activations import get_activation
from qjaxml.utils.mixed_precision import DEFAULT_AMP_POLICY


class FCLayer(nn.Module):
    """
    A fully connected (dense) layer with optional batch normalization.

    Parameters
    ----------
    in_features : int
        Number of input features to the dense layer.
    out_features : int
        Number of output features from the dense layer.
    activation_fn : Callable
        Activation function to apply after the dense layer.
        If None, no activation is applied.
    batch_norm : bool
        Whether to apply batch normalization after the dense layer.
    train : bool
        Whether the model is in training mode.
    amp_policy : jmp.Policy
        Mixed precision policy for casting tensors.
    """
    in_features: int
    out_features: int
    activation_fn: Callable
    batch_norm: bool
    train: bool
    amp_policy: jmp.Policy

    @nn.compact
    def __call__(self, x):
        x = self.amp_policy.cast_to_compute(x)
        x = nn.Dense(
            self.out_features,
            use_bias=not self.batch_norm,
            dtype=self.amp_policy.compute_dtype
        )(x)

        if self.batch_norm:
            x = nn.BatchNorm(
                use_running_average=not self.train,
                dtype=self.amp_policy.compute_dtype
            )(x)

        if self.activation_fn:
            x = self.activation_fn(x)

        return x


class FullyConnected(nn.Module):
    """
    A fully connected network consisting of multiple dense layers
    with optional skip connections and batch normalization.

    Parameters
    ----------
    in_features : int, optional
        Number of input features for the first layer (default is 512).
    out_features : int, optional
        Number of output features for the final layer (default is 512).
    layer_size : int, optional
        Number of units in each hidden layer (default is 512).
    num_layers : int, optional
        Number of hidden layers in the network (default is 6).
    activation_fn : Union[str, List[str]], optional
        Activation functions for each layer. If a single string is provided,
        it is used for all layers. If a list of strings is provided, it should
        match the number of layers or be padded. Default is 'relu'.
    skip_connections : bool, optional
        Whether to apply skip connections between layers (default is False).
    batch_norm : bool, optional
        Whether to apply batch normalization to each layer (default is False).
    amp_policy : jmp.Policy, optional
        Mixed precision policy for casting tensors.
    """
    in_features: int = 512
    out_features: int = 512
    layer_size: int = 512
    num_layers: int = 6
    activation_fn: Union[str, List[str]] = "relu"
    skip_connections: bool = False
    batch_norm: bool = False
    amp_policy: jmp.Policy = DEFAULT_AMP_POLICY

    @nn.compact
    def __call__(self, x, train):
        # Ensure the activation functions list matches the number of layers
        if isinstance(self.activation_fn, str):
            activation_fn = [self.activation_fn] * self.num_layers
        elif len(self.activation_fn) < self.num_layers:
            activation_fn = self.activation_fn + [self.activation_fn[-1]] * (
                self.num_layers - len(self.activation_fn)
            )
        else:
            activation_fn = self.activation_fn

        # Convert activation function names to actual functions
        activation_fn = [get_activation(a) for a in activation_fn]

        layers = []
        layer_in_features = self.in_features

        # Create hidden layers
        for i in range(self.num_layers):
            layers.append(
                FCLayer(
                    in_features=layer_in_features,
                    out_features=self.layer_size,
                    activation_fn=activation_fn[i],
                    batch_norm=self.batch_norm,
                    train=train,
                    amp_policy=self.amp_policy
                )
            )
            layer_in_features = self.layer_size

        # Create final layer
        final_layer = FCLayer(
            in_features=self.layer_size,
            out_features=self.out_features,
            activation_fn=None,
            batch_norm=False,
            train=train,
            amp_policy=self.amp_policy
        )

        # Apply layers with optional skip connections
        x_skip = None
        for i, layer in enumerate(layers):
            x = layer(x)
            if self.skip_connections and i % 2 == 0:
                if x_skip is not None:
                    x, x_skip = x + x_skip, x
                else:
                    x_skip = x

        # Apply final layer
        x = final_layer(x)

        return self.amp_policy.cast_to_output(x)
