"""Compatibility exports for the original demonstration agents."""

from dataclasses import dataclass, field

from ..config import CompressionConfig, HardwareProfile
from ..model import TinySequentialModel
from ..quantization import QuantizedTensor, quantize_4bit


@dataclass
class CompressionState:
    model: TinySequentialModel
    original_parameters: int
    requested_sparsity: float
    iteration: int = 0
    accuracy_loss: float = 0.0
    quantized: dict[str, QuantizedTensor] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    status: str = "analyzing"


class AnalystAgent:
    def __init__(self, config: CompressionConfig, hardware: HardwareProfile):
        self.config = config
        self.hardware = hardware

    def run(self, state: CompressionState) -> CompressionState:
        state.requested_sparsity = min(0.9, self.config.target_sparsity / state.iteration)
        state.events.append(
            f"analyst: target sparsity {state.requested_sparsity:.0%} for {self.hardware.cpu_arch}"
        )
        return state


class MechanicAgent:
    def run(self, state: CompressionState) -> CompressionState:
        model = state.model
        for layer_index, layer in enumerate(model.layers):
            scores = layer.l1_scores()
            remove_count = min(int(len(scores) * state.requested_sparsity), max(0, len(scores) - 1))
            ranked = sorted(range(len(scores)), key=scores.__getitem__)
            keep = sorted(ranked[remove_count:])
            layer.prune_outputs(keep)
            if layer_index + 1 < len(model.layers):
                model.layers[layer_index + 1].prune_inputs(keep)
            state.quantized[layer.name] = quantize_4bit(layer.weights)
        model.validate_graph()
        state.accuracy_loss = min(0.95, state.requested_sparsity * 0.11 + state.iteration * 0.004)
        state.events.append(
            f"mechanic: structurally pruned and quantized {len(model.layers)} layers"
        )
        return state


class JudgeAgent:
    def __init__(self, config: CompressionConfig, hardware: HardwareProfile):
        self.config = config
        self.hardware = hardware

    def run(self, state: CompressionState) -> CompressionState:
        quantized_mb = sum(tensor.storage_bytes for tensor in state.quantized.values()) / 1024 / 1024
        within_budget = quantized_mb <= self.hardware.usable_ram_mb * self.config.target_ram_fraction / 1024
        accepted = state.accuracy_loss <= self.config.max_accuracy_loss and within_budget
        state.status = "accepted" if accepted else "retry"
        reason = "accepted" if accepted else "accuracy or memory budget exceeded"
        state.events.append(f"judge: {reason} ({quantized_mb:.3f} MB estimated)")
        return state
