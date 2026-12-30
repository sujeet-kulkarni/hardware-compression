from dataclasses import dataclass

from .agents import AnalystAgent, CompressionState, JudgeAgent, MechanicAgent
from .config import CompressionConfig, HardwareProfile
from .model import TinySequentialModel


@dataclass(frozen=True)
class CompressionReport:
    status: str
    iterations: int
    original_parameters: int
    final_parameters: int
    original_fp32_mb: float
    final_int4_mb: float
    estimated_memory_reduction: float
    accuracy_loss: float
    events: list[str]


class CompressionPipeline:
    def __init__(
        self,
        config: CompressionConfig | None = None,
        hardware: HardwareProfile | None = None,
    ):
        self.config = config or CompressionConfig()
        self.hardware = hardware or HardwareProfile()

    def run(self, model: TinySequentialModel | None = None) -> CompressionReport:
        source = model or TinySequentialModel.demo()
        original_parameters = source.parameter_count()
        original_fp32_mb = source.memory_mb(32)
        state = CompressionState(source.clone(), original_parameters, self.config.target_sparsity)
        analyst = AnalystAgent(self.config, self.hardware)
        mechanic = MechanicAgent()
        judge = JudgeAgent(self.config, self.hardware)

        for iteration in range(1, self.config.max_iterations + 1):
            state.iteration = iteration
            analyst.run(state)
            mechanic.run(state)
            judge.run(state)
            if state.status == "accepted":
                break
            if state.requested_sparsity <= self.config.min_sparsity_step:
                break
            state.model = source.clone()
            state.quantized.clear()

        final_int4_mb = sum(tensor.storage_bytes for tensor in state.quantized.values()) / 1024 / 1024
        reduction = 1 - (final_int4_mb / original_fp32_mb) if original_fp32_mb else 0.0
        return CompressionReport(
            status=state.status,
            iterations=state.iteration,
            original_parameters=original_parameters,
            final_parameters=state.model.parameter_count(),
            original_fp32_mb=original_fp32_mb,
            final_int4_mb=final_int4_mb,
            estimated_memory_reduction=reduction,
            accuracy_loss=state.accuracy_loss,
            events=state.events,
        )
