from dataclasses import dataclass, field
import os
import platform
import sys


def _detect_ram_mb() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().total / 1024 / 1024)
    except ImportError:
        if platform.system() == "Windows":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("pagefile_total", ctypes.c_ulonglong), ("pagefile_available", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total / 1024 / 1024)
    return 8 * 1024


@dataclass(frozen=True)
class HardwareProfile:
    """Memory and CPU constraints used by the planner."""

    ram_mb: int = field(default_factory=_detect_ram_mb)
    reserved_ram_mb: int = field(default_factory=lambda: min(2 * 1024, max(512, _detect_ram_mb() // 4)))
    cpu_arch: str = field(default_factory=lambda: platform.machine() or "unknown")
    cores: int = field(default_factory=lambda: os.cpu_count() or 1)
    cpu_model: str = field(default_factory=lambda: platform.processor() or "unknown")
    python_version: str = field(default_factory=lambda: sys.version.split()[0])

    @property
    def usable_ram_mb(self) -> int:
        return max(0, self.ram_mb - self.reserved_ram_mb)


@dataclass(frozen=True)
class CompressionConfig:
    target_sparsity: float = 0.10
    quantization_bits: int = 4
    max_accuracy_loss: float = 0.01
    max_iterations: int = 5
    min_sparsity_step: float = 0.02
    target_ram_fraction: float = 0.8
    target_ram_mb: int = 6144
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    model_type: str = "sequence-classification"
    device: str = "cpu"
    benchmark_iterations: int = 20
    warmup_iterations: int = 3
    evaluation_samples: int = 500
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 <= self.target_sparsity < 1:
            raise ValueError("target_sparsity must be in [0, 1)")
        if self.quantization_bits not in (4, 8):
            raise ValueError("quantization_bits must be 4 or 8")
        if not 0 <= self.max_accuracy_loss < 1:
            raise ValueError("max_accuracy_loss must be in [0, 1)")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not 0 < self.target_ram_fraction <= 1:
            raise ValueError("target_ram_fraction must be in (0, 1]")
        if self.target_ram_mb < 1:
            raise ValueError("target_ram_mb must be positive")
        if self.benchmark_iterations < 1 or self.warmup_iterations < 0:
            raise ValueError("benchmark iterations must be non-negative/positive")
        if self.evaluation_samples < 1:
            raise ValueError("evaluation_samples must be positive")
