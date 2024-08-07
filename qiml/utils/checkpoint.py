"""
Module providing checkpoint utilities.
"""
import re
import json
import glob
import importlib
from pathlib import Path
from typing import Optional

import optax
from jmp import get_policy
from flax.serialization import to_bytes
from flax.serialization import from_bytes

from qiml.core.modules import ModuleType
from qiml.core.state import ModuleState
from qiml.core.state import ClassicalModuleState
from qiml.core.state import QuantumModuleState
from qiml.core.state import HybridModuleState
from qiml.utils.logging import Logger

checkpoint_logging = Logger("checkpoint")

NO_PYTREE_LENGTH_BYTES = 4
STATES_MODULE = "qiml.core.state"


def _get_checkpoint_filename(
    path: str,
    base_name: str,
    index: Optional[int] = None,
    saving: bool = False,
    extension: Optional[str] = "qiml"
) -> str:
    """
    Generate a filename for saving or loading model checkpoints.

    Parameters
    ----------
    path : str
        The directory path where the file is located or to be saved.
    base_name : str
        The base name of the file.
    index : Optional[int], optional
        The epoch or version index of the file, by default None.
    saving : bool, optional
        If True, generates the next available filename for saving,
        by default False.
    extension : Optional[str], optional
        The file extension, by default "qiml".

    Returns
    -------
    str
        The complete file path with the appropriate filename and extension.
    """
    # Resolve the directory and base file name
    filename = str(Path(path).resolve() / base_name)
    extension = f".{extension}"

    # If an index is provided, generate the specific file name
    if index is not None:
        return f"{filename}.{index}{extension}"

    # Get all files matching the base name and extension
    file_names = [
        Path(fname).name
        for fname in glob.glob(f"{filename}*{extension}", recursive=False)
    ]

    if file_names:
        try:
            # Extract indices from file names and sort them
            file_indices = sorted(
                int(re.sub(f"^{base_name}.|{extension}$", "", fname))
                for fname in file_names
            )
        except ValueError as e:
            raise ValueError(
                "Invalid checkpoint name format detected."
            ) from e

        # Determine the next file name based on the highest index
        if saving:
            new_index = file_indices[-1] + 1
        else:
            new_index = file_indices[-1]

        return f"{filename}.{new_index}{extension}"

    # If no files are found
    if not saving:
        raise FileNotFoundError(
            f"No checkpoints found at {path} with base name {base_name}."
        )

    # If no files are found, start with index 0
    return f"{filename}.0{extension}"


def save_checkpoint(
    path: Path,
    state: ModuleState,
    epoch: int,
) -> None:
    """
    Save a model checkpoint.

    Parameters
    ----------
    path : Path
        The directory path where the checkpoint will be saved.
    state : ModuleState
        The current model state to be saved.
    epoch : int
        The specific epoch or checkpoint index to save.
    """
    # Create checkpoint directory if it does not exist
    if not path.is_dir():
        checkpoint_logging.warning(
            f"Output directory {path} does not exist, "
            f"will attempt to create it."
        )
        path.mkdir(parents=True, exist_ok=True)

    # Prepare non-pytree data for serialization
    non_pytree = {
        "model_name": state.module_name,
        "amp_policy": str(state.amp_policy)
    }

    # Get the checkpoint filename
    file_path = path / _get_checkpoint_filename(
        path=path, base_name=state.module_name, index=epoch, saving=True)

    # Save the model state file
    try:
        # Serialize the non pytree data dictionary
        non_pytree_json = json.dumps(
            non_pytree).encode('utf-8')
        non_pytree_length = len(non_pytree_json)

        # Serialize the model state
        serialized_state = to_bytes(state)

        with open(file_path, 'wb') as f:
            # Save the length of non pytree dicttionary for
            # later use in loading
            f.write(non_pytree_length.to_bytes(
                NO_PYTREE_LENGTH_BYTES, 'little'))

            # Save the dictionary with non pytree data
            f.write(non_pytree_json)

            # Save the serialized model state
            f.write(serialized_state)
    except Exception as e:
        raise RuntimeError(
            "An error occurred while saving the checkpoint."
        ) from e

    # Log the successs
    checkpoint_logging.success(f"Saved model state: {file_path}")


def load_checkpoint(
    path: Path,
    state: ModuleState,
    c_optimizer: Optional[optax.GradientTransformation] = None,
    q_optimizer: Optional[optax.GradientTransformation] = None,
    epoch: Optional[int] = None
):
    """
    Load a model checkpoint.

    Parameters
    ----------
    path : Path
        The directory path where the checkpoint is stored.
    state : ModuleState
        The current model state.
    c_optimizer : Optional[optax.GradientTransformation], optional
        Optimizer for the classical model, by default None.
    q_optimizer : Optional[optax.GradientTransformation], optional
        Optimizer for the quantum model, by default None.
    epoch : Optional[int], optional
        The specific epoch or checkpoint index to load, by default None.

    Returns
    -------
    ModuleState
        The loaded model state.
    """
    # Check if checkpoint directory exists
    if not Path(path).is_dir():
        checkpoint_logging.warning(
            f"Provided checkpoint directory {path} "
            f"does not exist, skipping load."
        )
        return 0

    # Get the checkpoint filename
    file_path = path / _get_checkpoint_filename(
        path=path, base_name=state.module_name, index=epoch, saving=False)

    with open(file_path, 'rb') as f:
        # Read non-pytree data length
        non_pytree_length = int.from_bytes(
            f.read(NO_PYTREE_LENGTH_BYTES), 'little')
        non_pytree_json = f.read(non_pytree_length)
        non_pytree = json.loads(non_pytree_json.decode('utf-8'))

        # Read the model state
        s_state = f.read()

    # Deserialize the model state
    module = importlib.import_module(STATES_MODULE)
    d_state = from_bytes(
        getattr(module, non_pytree["model_name"]), s_state)

    if d_state["model_type"] != state.model_type:
        raise ValueError(
            "Loaded model type does not match the current model type."
        )

    # Load classical model state
    if d_state["model_type"] == ModuleType.CLASSICAL:
        if c_optimizer is None:
            raise ValueError("Optimizer for the classical model is required.")

        model_state = ClassicalModuleState(
            c_module=state.c_module,
            c_optimizer=c_optimizer,
            amp_policy=get_policy(non_pytree["amp_policy"]),
            **d_state
        )

    # Load quantum model state
    if d_state["model_type"] == ModuleType.QUANTUM:
        if q_optimizer is None:
            raise ValueError("Optimizer for the quantum model is required.")

        model_state = QuantumModuleState(
            q_module=state.q_module,
            q_optimizer=q_optimizer,
            **d_state
        )

    # Load hybrid model state
    if d_state["model_type"] == ModuleType.HYBRID:
        if c_optimizer is None or q_optimizer is None:
            raise ValueError(
                "Optimizers for both classical and quantum modules "
                "are required."
            )

        model_state = HybridModuleState(
            h_module=state.h_module,
            c_optimizer=c_optimizer,
            q_optimizer=q_optimizer,
            amp_policy=get_policy(non_pytree["amp_policy"]),
            **d_state
        )

    checkpoint_logging.success(f"Loaded checkpoint file {file_path}.")

    return model_state
