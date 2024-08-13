"""
Module providing helper class OperationsTape for ansatz SPEA algorithm.
"""
from dataclasses import field
from dataclasses import dataclass

from typing import List
from typing import Tuple
from typing import Optional

import numpy as np
import pennylane as qml
from pennylane.operation import Operator
from pennylane.ops.op_math.controlled import ControlledOp

OpTape = List[Tuple[Operator, List[int]]]

R_GATES = (qml.RX, qml.RY, qml.RZ)
C_GATES = (qml.CNOT, qml.CRX, qml.CRZ, qml.CRY)


@dataclass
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
        The factor to determine the number of rotation gates, default is 1.5.
    mutation_rate : Optional[float]
        The rate at which mutations occur in the tape, default is 0.15.
    num_r_gates : Optional[int]
        The number of rotation gates in the circuit, default is 0.
    num_c_gates : Optional[int]
        The number of controlled gates in the circuit, default is 0.
    num_params : Optional[int]
        The number of parameters in the circuit,default is 0.
    op_tape : Optional[OpTape]
        The list of operations in the circuit (default is an empty list).
    """
    num_qubits: int
    c_gates_ratio: Optional[float] = 0.35
    r_gates_factor: Optional[float] = 1.5
    mutation_rate: Optional[float] = 0.15

    num_r_gates: Optional[int] = 0
    num_c_gates: Optional[int] = 0
    num_params: Optional[int] = 0

    op_tape: Optional[OpTape] = field(default_factory=list)

    def __post_init__(self):
        # Initialize random tape only if op_tape was not provided
        if not self.op_tape:
            self.num_r_gates = int(np.ceil(
                self.num_qubits * self.r_gates_factor))
            self.op_tape = self._random_tape()

    def _random_r_gate(self) -> Tuple[Operator, List[int]]:
        """
        Generates a random rotation gate with its target wire.

        Returns
        -------
        Tuple[Operator, List[int]]
            A tuple containing the rotation gate and a list with
            the target wire.
        """
        gate = np.random.choice(R_GATES)
        wire = np.random.randint(0, self.num_qubits)
        return gate, [wire]

    def _random_c_gate(self) -> Tuple[Operator, List[int]]:
        """
        Generates a random controlled gate with its target wires.

        Returns
        -------
        Tuple[Operator, List[int]]
            A tuple containing the controlled gate and a list with
            the target wires.
        """
        gate = np.random.choice(C_GATES)
        wires = np.random.choice(
            self.num_qubits, size=2, replace=False)
        return gate, list(wires)

    def _random_tape(self) -> OpTape:
        """
        Creates a random operation tape with the specified number
        of rotation and controlled gates.

        Returns
        -------
        OpTape
            A list of operations representing the random operation tape.
        """
        r_count = 0
        op_tape = []

        # Generate a random layer with given number of rotations
        while r_count < self.num_r_gates:
            if np.random.rand() > self.c_gates_ratio:
                # Apply a random rotation gate to a random wire
                op_tape.append(self._random_r_gate())
                self.num_params += 1
                r_count += 1
            else:
                # Apply a random controlled gate to random wires
                op_tape.append(self._random_c_gate())
                self.num_c_gates += 1
                if op_tape[-1][0] != C_GATES[0]:
                    self.num_params += 1

        # Add controlled gates at the and if no controlled
        # gate appears in the circuit
        if self.num_c_gates == 0:
            for _ in range(self.num_qubits - 1):
                op_tape.append(self._random_c_gate())
                self.num_c_gates += 1
                if op_tape[-1][0] != C_GATES[0]:
                    self.num_params += 1

        return op_tape

    def mutate_tape(self) -> "OperationsTape":
        """
        Mutates the current operation tape based on the mutation rate.

        Returns
        -------
        OperationsTape
            The mutated operations tape.
        """
        # Precompute random values
        rands_mutation = np.random.rand(len(self.op_tape))
        rands_cgate = np.random.rand(len(self.op_tape))

        # Randomly mutate
        for i, (op, _) in enumerate(self.op_tape):
            if rands_mutation[i] < self.mutation_rate:
                if rands_cgate[i] < 0.5:
                    if issubclass(op, ControlledOp):
                        # Ensure that there is at least one controlled gate
                        if self.num_c_gates - 1 == 0:
                            continue
                        self.num_r_gates += 1
                        self.num_c_gates -= 1
                        if op == C_GATES[0]:
                            self.num_params += 1

                    # Replace the current gate with the new random r-gate
                    self.op_tape[i] = self._random_r_gate()
                else:
                    new_c_gate = self._random_c_gate()

                    if not issubclass(op, ControlledOp):
                        # Ensure no less of rotation gates than qubits
                        if self.num_r_gates <= self.num_qubits:
                            continue
                        self.num_r_gates -= 1
                        self.num_c_gates += 1

                        if new_c_gate[0] == C_GATES[0]:
                            self.num_params -= 1
                    else:
                        if op == C_GATES[0] and new_c_gate[0] != C_GATES[0]:
                            self.num_params += 1

                    # Replace the current gate with the new random c-gate
                    self.op_tape[i] = new_c_gate

        # Return mutated tape
        return self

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

        # Calculate the parameters and gate numbers for the new
        # set of operations
        for op, _ in op_tape:
            if not issubclass(op, ControlledOp):
                num_params += 1
                num_r_gates += 1
            else:
                if not op == C_GATES[0]:
                    num_params += 1
                num_c_gates += 1
                continue

        # Create and return a new OperationsTape instance
        return cls(
            num_qubits=num_qubits,
            mutation_rate=mutation_rate,
            num_r_gates=num_r_gates,
            num_c_gates=num_c_gates,
            num_params=num_params,
            op_tape=op_tape
        )
