import gc
import math
import statistics
import time
from typing import Any


def benchmark_model(model: Any, inputs: dict[str, Any], warmup: int = 3, iterations: int = 20) -> dict[str, float | str]:
    """Measure actual CPU forward latency; no result is returned if torch is absent."""
    try:
        import torch
    except ImportError as error:
        return {"status": "NOT AVAILABLE", "reason": str(error)}
    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)
        start = time.perf_counter()
        for _ in range(iterations):
            model(**inputs)
    gc.collect()
    return {"status": "ok", "latency_ms": (time.perf_counter() - start) * 1000 / iterations}


def benchmark_torch_model(model: Any, inputs: dict[str, Any], warmup: int = 3, iterations: int = 20) -> dict[str, Any]:
    """Measure per-inference latency statistics for a PyTorch model."""
    try:
        import torch
    except ImportError as error:
        return {"status": "NOT_AVAILABLE", "reason": str(error)}
    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)
        samples = []
        for _ in range(iterations):
            start = time.perf_counter()
            model(**inputs)
            samples.append((time.perf_counter() - start) * 1000)
    gc.collect()
    return _latency_statistics(samples)


def benchmark_openvino(compiled_model: Any, inputs: dict[str, Any], warmup: int = 3, iterations: int = 20) -> dict[str, Any]:
    """Measure per-inference latency statistics for an OpenVINO CPU model."""
    try:
        request = compiled_model.create_infer_request()
    except Exception as error:
        return {"status": "NOT_AVAILABLE", "reason": str(error)}
    input_map = {compiled_input.any_name: value for compiled_input, value in zip(compiled_model.inputs, inputs.values())}
    try:
        for _ in range(warmup):
            request.infer(input_map)
        samples = []
        for _ in range(iterations):
            start = time.perf_counter()
            outputs = request.infer(input_map)
            samples.append((time.perf_counter() - start) * 1000)
        output_values = [value.reshape(-1)[:4].tolist() for value in outputs.values()]
        if not all(math.isfinite(float(item)) for output in output_values for item in output):
            return {"status": "NOT_AVAILABLE", "reason": "OpenVINO output contains NaN or Inf"}
        return {**_latency_statistics(samples), "output_shapes": [list(value.shape) for value in outputs.values()],
            "output_sample": output_values}
    except Exception as error:
        return {"status": "NOT_AVAILABLE", "reason": str(error)}


def _latency_statistics(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"status": "NOT_AVAILABLE", "reason": "no latency samples collected"}
    return {
        "status": "ok",
        "latency_ms": statistics.mean(samples),
        "mean_latency_ms": statistics.mean(samples),
        "median_latency_ms": statistics.median(samples),
        "std_latency_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "min_latency_ms": min(samples),
        "max_latency_ms": max(samples),
        "iterations": len(samples),
    }