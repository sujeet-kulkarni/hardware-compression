from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class LinearLayer:
    name: str
    weights: list[list[float]]
    bias: list[float] = field(default_factory=list)

    @property
    def out_features(self) -> int:
        return len(self.weights)

    @property
    def in_features(self) -> int:
        return len(self.weights[0]) if self.weights else 0

    def l1_scores(self) -> list[float]:
        return [sum(abs(value) for value in row) for row in self.weights]

    def prune_outputs(self, keep_indices: Iterable[int]) -> None:
        indices = list(keep_indices)
        self.weights = [self.weights[index] for index in indices]
        if self.bias:
            self.bias = [self.bias[index] for index in indices]

    def prune_inputs(self, keep_indices: Iterable[int]) -> None:
        indices = list(keep_indices)
        self.weights = [[row[index] for index in indices] for row in self.weights]

    def parameter_count(self) -> int:
        return self.out_features * self.in_features + len(self.bias)


@dataclass
class TinySequentialModel:
    layers: list[LinearLayer]

    def clone(self) -> "TinySequentialModel":
        return TinySequentialModel(
            [
                LinearLayer(layer.name, [row[:] for row in layer.weights], layer.bias[:])
                for layer in self.layers
            ]
        )

    def parameter_count(self) -> int:
        return sum(layer.parameter_count() for layer in self.layers)

    def memory_mb(self, bits_per_weight: int = 32) -> float:
        bits = self.parameter_count() * bits_per_weight
        return bits / 8 / 1024 / 1024

    def validate_graph(self) -> None:
        for previous, current in zip(self.layers, self.layers[1:]):
            if previous.out_features != current.in_features:
                raise ValueError(
                    f"Graph mismatch: {previous.name} outputs {previous.out_features}, "
                    f"but {current.name} expects {current.in_features}"
                )

    @classmethod
    def demo(cls) -> "TinySequentialModel":
        return cls(
            [
                LinearLayer("encoder", [[0.1 * (row + 1) * (col + 1) for col in range(8)] for row in range(12)], [0.01] * 12),
                LinearLayer("projection", [[0.08 * (row + 2) * (col + 1) for col in range(12)] for row in range(6)], [0.02] * 6),
                LinearLayer("head", [[0.05 * (row + 1) * (col + 1) for col in range(6)] for row in range(4)], [0.03] * 4),
            ]
        )
