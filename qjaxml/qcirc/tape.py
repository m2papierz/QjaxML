"""
Module providing helper class OperationsTape for QuantAOpt.
"""
from typing import Tuple

import numpy as np
from flax import struct

OpTape = Tuple[Tuple[str, Tuple[int]]]

R_GATES = ('RX', 'RY', 'RZ')
C_GATES = ('CNOT', 'CRX', 'CRZ', 'CRY')


@struct.dataclass
class OperationsTape:
    """
    A class to represent a quantum operation tape for a given number of qubits.

    Attributes
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    c_gates_ratio : Optional[float]
        The ratio of controlled gates to be used in the circuit,
        default is 0.35.
    r_gates_factor : Optional[float]
        The factor to determine the number of rotation gates, default is 2.0.
    mutation_rate : Optional[float]
        The rate at which mutations occur in the tape, default is 0.2.
    num_r_gates : Optional[int]
        The number of rotation gates in the circuit, default is 0.
    num_c_gates : Optional[int]
        The number of controlled gates in the circuit, default is 0.
    num_params : Optional[int]
        The number of parameters in the circuit,default is 0.
    op_tape : Optional[OpTape]
        The list of operations in the circuit (default is an empty list).
    """
    num_qubits: int = struct.field(pytree_node=False)
    c_gates_ratio: float = struct.field(pytree_node=False, default=0.35)
    r_gates_factor: float = struct.field(pytree_node=False, default=2.0)
    mutation_rate: float = struct.field(pytree_node=False, default=0.2)

    num_r_gates: int = struct.field(pytree_node=False, default=0)
    num_c_gates: int = struct.field(pytree_node=False, default=0)
    num_params: int = struct.field(pytree_node=False, default=0)

    op_tape: OpTape = struct.field(default_factory=tuple)

    def __post_init__(self):
        # Initialize random tape only if op_tape was not provided
        if not self.op_tape:
            num_r_gates = int(np.ceil(
                self.num_qubits * self.r_gates_factor))

            # Generate random tape and get counts
            op_tape, num_c_gates, num_params = self._random_tape(
                num_r_gates=num_r_gates)

            # Set the fields using object.__setattr__
            object.__setattr__(self, 'num_r_gates', num_r_gates)
            object.__setattr__(self, 'op_tape', op_tape)
            object.__setattr__(self, 'num_c_gates', num_c_gates)
            object.__setattr__(self, 'num_params', num_params)

    def _random_r_gate(self) -> Tuple[str, Tuple[int]]:
        """
        Generates a random rotation gate with its target wire.

        Returns
        -------
        Tuple[str, Tuple[int]]
            A tuple containing the rotation gate name and a tuple with
            the target wire.
        """
        gate_name = np.random.choice(R_GATES)
        wire = np.random.randint(0, self.num_qubits)
        return gate_name, (wire,)

    def _random_c_gate(self) -> Tuple[str, Tuple[int, int]]:
        """
        Generates a random controlled gate with its target wires.

        Returns
        -------
        Tuple[str, Tuple[int, int]]
            A tuple containing the controlled gate name and a tuple with
            the target wires.
        """
        gate_name = np.random.choice(C_GATES)
        wires = np.random.choice(
            self.num_qubits, size=2, replace=False)
        return gate_name, tuple(wires)

    def _random_tape(
        self,
        num_r_gates: int
    ) -> Tuple[OpTape, int, int]:
        """
        Creates a random operation tape with the specified number
        of rotation and controlled gates.

        Parameters
        ----------
        num_r_gates : int
            The number of rotation gates to include in the tape.

        Returns
        -------
        Tuple[OpTape, int, int]
            A tuple containing the operation tape, number of controlled gates,
            and number of parameters.
        """
        r_count = 0
        op_tape_list = []
        num_c_gates = 0
        num_params = 0

        # Generate a random layer with given number of rotations
        while r_count < num_r_gates:
            if np.random.rand() > self.c_gates_ratio:
                # Apply a random rotation gate to a random wire
                op_tape_list.append(self._random_r_gate())
                num_params += 1
                r_count += 1
            else:
                # Apply a random controlled gate to random wires
                op_tape_list.append(self._random_c_gate())
                num_c_gates += 1
                if op_tape_list[-1][0] != 'CNOT':
                    num_params += 1

        # Add controlled gates at the end if no controlled
        # gate appears in the circuit
        if num_c_gates == 0:
            for _ in range(self.num_qubits - 1):
                op_tape_list.append(self._random_c_gate())
                num_c_gates += 1
                if op_tape_list[-1][0] != 'CNOT':
                    num_params += 1

        # Convert op_tape_list to tuple
        op_tape = tuple(op_tape_list)

        return op_tape, num_c_gates, num_params

    def mutate_tape(self) -> "OperationsTape":
        """
        Mutates the current operation tape based on the mutation rate.

        Returns
        -------
        OperationsTape
            The mutated operations tape.
        """
        num_ops = len(self.op_tape)
        num_qubits = self.num_qubits
        mutation_rate = self.mutation_rate

        # Precompute random values
        rands_mutation = np.random.rand(len(self.op_tape))
        rands_cgate = np.random.rand(len(self.op_tape))

        # Convert op_tape to a list for mutation
        new_op_tape = list(self.op_tape)
        num_r_gates = self.num_r_gates
        num_c_gates = self.num_c_gates

        # Randomly mutate
        for i in range(num_ops):
            op_name, _ = new_op_tape[i]
            rand_mut = rands_mutation[i]
            rand_gate_type = rands_cgate[i]

            if rand_mut < mutation_rate:
                if rand_gate_type < 0.5:
                    if op_name in C_GATES:
                        # Ensure that there is at least one controlled gate
                        if num_c_gates - 1 == 0:
                            continue
                        num_c_gates -= 1
                        num_r_gates += 1

                    # Generate a random rotation gate
                    new_op_name, new_wires = self._random_r_gate()
                    new_op_tape[i] = (new_op_name, new_wires)
                else:
                    # Mutate to a controlled gate
                    if op_name not in C_GATES:
                        # Ensure rotation gates are not fewer than qubits
                        if num_r_gates <= num_qubits:
                            continue
                        num_r_gates -= 1
                        num_c_gates += 1

                    # Generate a random controlled gate
                    new_op_name, new_wires = self._random_c_gate()
                    new_op_tape[i] = (new_op_name, new_wires)

        # Recalculate num_params based on the mutated tape
        parametric_gates = R_GATES + ('CRX', 'CRY', 'CRZ')
        num_params = sum(
            1 for op_name, _ in new_op_tape
            if op_name in parametric_gates
        )

        # Return a new OperationsTape instance with the mutated tape
        return OperationsTape(
            num_qubits=self.num_qubits,
            c_gates_ratio=self.c_gates_ratio,
            r_gates_factor=self.r_gates_factor,
            mutation_rate=self.mutation_rate,
            num_r_gates=num_r_gates,
            num_c_gates=num_c_gates,
            num_params=num_params,
            op_tape=tuple(new_op_tape)
        )

    @classmethod
    def from_op_list(
        cls,
        num_qubits: int,
        mutation_rate: float,
        op_tape: OpTape
    ) -> "OperationsTape":
        """
        Creates an OperationsTape instance from a given list of operations.

        Parameters
        ----------
        num_qubits : int
            The number of qubits in the quantum circuit.
        mutation_rate : float
            The rate at which mutations occur in the tape.
        op_tape : OpTape
            The list of operations to initialize the OperationsTape with.

        Returns
        -------
        OperationsTape
            A new instance of OperationsTape initialized with the
            provided operations.
        """
        num_params = 0
        num_r_gates = 0
        num_c_gates = 0

        # Calculate the parameters and gate numbers for the
        # new set of operations
        for op_name, _ in op_tape:
            if op_name in R_GATES:
                num_params += 1
                num_r_gates += 1
            elif op_name in C_GATES:
                if op_name != 'CNOT':
                    num_params += 1
                num_c_gates += 1

        # Create and return a new OperationsTape instance
        return cls(
            num_qubits=num_qubits,
            mutation_rate=mutation_rate,
            num_r_gates=num_r_gates,
            num_c_gates=num_c_gates,
            num_params=num_params,
            op_tape=tuple(op_tape)
        )
