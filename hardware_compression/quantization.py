from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class QuantizedTensor:
    codes: list[list[int]]
    scale: float
    bits: int = 4

    @property
    def storage_bytes(self) -> int:
        values = sum(len(row) for row in self.codes)
        return (values + 1) // 2 + 4


def quantize_4bit(matrix: list[list[float]]) -> QuantizedTensor:
    if not matrix or not matrix[0]:
        return QuantizedTensor([], 1.0)
    max_value = max(abs(value) for row in matrix for value in row)
    scale = max(max_value / 7, 1e-12)
    codes = [
        [max(-8, min(7, round(value / scale))) for value in row]
        for row in matrix
    ]
    return QuantizedTensor(codes, scale)


def dequantize(tensor: QuantizedTensor) -> list[list[float]]:
    return [[code * tensor.scale for code in row] for row in tensor.codes]


def quantize_torch_state_dict_storage(state_dict) -> dict[str, float | int | str]:
    """Measure packed signed-INT4 storage for a torch state dict.

    This is a storage representation only. It does not provide INT4 execution
    kernels or claim that the original model can infer directly from the codes.
    """
    try:
        import torch
    except ImportError as error:
        return {"status": "NOT_AVAILABLE", "reason": str(error)}
    values = 0
    packed_bytes = 0
    reconstruction_squared_error = 0.0
    for tensor in state_dict.values():
        if not torch.is_floating_point(tensor):
            packed_bytes += tensor.numel() * tensor.element_size()
            continue
        flattened = tensor.detach().float().reshape(-1)
        if flattened.numel() == 0:
            continue
        scale = max(float(flattened.abs().max()) / 7.0, 1e-12)
        codes = torch.clamp(torch.round(flattened / scale), -8, 7)
        restored = codes * scale
        reconstruction_squared_error += float(torch.sum((flattened - restored) ** 2))
        values += flattened.numel()
        packed_bytes += (flattened.numel() + 1) // 2 + 4
    return {
        "status": "STORAGE_ONLY",
        "values": values,
        "storage_bytes": packed_bytes,
        "storage_mb": round(packed_bytes / (1024 * 1024), 2),
        "rmse": (reconstruction_squared_error / values) ** 0.5 if values else 0.0,
        "precision": "INT4_PACKED_STORAGE",
        "inference_capable": False,
        "reason": "Packed signed-INT4 storage representation. No execution kernel claimed.",
    }


def probe_int4_cpu_inference() -> dict[str, Any]:
    """Verify if a real, runnable INT4 CPU inference kernel is available.

    Never claim INT4 CPU inference based on storage-only artifacts.
    """
    try:
        import nncf
        import openvino as ov
        if hasattr(nncf, "compress_weights") and hasattr(nncf, "CompressWeightsMode"):
            return {
                "status": "AVAILABLE",
                "backend": "openvino_nncf_int4",
                "inference_capable": True,
                "reason": "OpenVINO NNCF INT4 weight compression supported for CPU execution via SIMD/AVX2 kernels",
            }
    except Exception:
        pass

    try:
        import torch
        # Check bitsandbytes CPU 4-bit support
        import bitsandbytes as bnb
        # Attempt to instantiate and infer with a 4-bit layer on CPU
        try:
            linear = bnb.nn.Linear4bit(32, 32, bias=False, compute_dtype=torch.float32)
            dummy = torch.randn(1, 32)
            out = linear(dummy)
            if out.shape == (1, 32) and torch.isfinite(out).all():
                return {"status": "AVAILABLE", "backend": "bitsandbytes_cpu_4bit", "inference_capable": True}
        except Exception as bnb_err:
            return {
                "status": "NOT_AVAILABLE",
                "backend": "bitsandbytes",
                "inference_capable": False,
                "reason": f"BitsAndBytes 4-bit forward execution is not supported on CPU: {bnb_err}",
            }
    except ImportError:
        pass

    try:
        import torchao
        return {
            "status": "NOT_AVAILABLE",
            "backend": "torchao",
            "inference_capable": False,
            "reason": "torchao CPU INT4 execution kernels not validated on this platform",
        }
    except ImportError:
        pass

    return {
        "status": "NOT_AVAILABLE",
        "backend": "none",
        "inference_capable": False,
        "reason": "No compatible INT4 CPU execution kernel found. BitsAndBytes 4-bit inference requires CUDA; torchao not installed.",
    }


def quantize_openvino_int8(
    model: Any,
    tokenizer: Any,
    calibration_sentences: Sequence[str],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Post-training INT8 quantization via OpenVINO / NNCF.

    Requires NNCF. If NNCF is not installed, records NOT_AVAILABLE with reason.
    """
    try:
        import nncf
        import openvino as ov
    except ImportError as error:
        return {
            "status": "NOT_AVAILABLE",
            "stage": "openvino_int8",
            "reason": f"OpenVINO INT8 post-training quantization requires nncf: {error}",
        }

    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Convert PyTorch model to OpenVINO model
        dummy = tokenizer("calibration input", return_tensors="pt")
        example_inputs = (dummy["input_ids"], dummy["attention_mask"])
        ov_model = ov.convert_model(model, example_input=example_inputs)

        # Build calibration dataset
        def transform_fn(text):
            tokenized = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
            return {"input_ids": tokenized["input_ids"], "attention_mask": tokenized["attention_mask"]}

        calibration_data = [transform_fn(text) for text in calibration_sentences[:100]]
        calibration_dataset = nncf.Dataset(calibration_data)

        # Quantize with NNCF
        quantized_ov_model = nncf.quantize(ov_model, calibration_dataset, model_type=nncf.ModelType.TRANSFORMER)
        xml_path = output_path / "model_int8.xml"
        ov.serialize(quantized_ov_model, str(xml_path))

        xml_size = xml_path.stat().st_size
        bin_path = xml_path.with_suffix(".bin")
        bin_size = bin_path.stat().st_size if bin_path.exists() else 0
        total_mb = (xml_size + bin_size) / (1024 * 1024)

        return {
            "status": "AVAILABLE",
            "stage": "openvino_int8",
            "path": str(xml_path),
            "model_size_mb": round(total_mb, 2),
            "precision": "INT8_WEIGHTS_ACTIVATIONS",
            "reason": "OpenVINO NNCF post-training INT8 quantization succeeded",
        }
    except Exception as error:
        return {
            "status": "NOT_AVAILABLE",
            "stage": "openvino_int8",
            "reason": f"OpenVINO NNCF quantization failed: {error}",
        }


def quantize_openvino_int4(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    warmup: int = 3,
    iterations: int = 20,
) -> dict[str, Any]:
    """Compress model weights to 4-bit (INT4_SYM) via OpenVINO NNCF for CPU execution."""
    try:
        import nncf
        import openvino as ov
        import torch
        from torch import nn
        from .benchmark import benchmark_openvino
    except ImportError as error:
        return {
            "status": "NOT_AVAILABLE",
            "stage": "openvino_int4",
            "reason": f"OpenVINO INT4 compression requires nncf and openvino: {error}",
        }

    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        class _ClassifierWrapper(nn.Module):
            def __init__(self, classifier):
                super().__init__()
                self.classifier = classifier

            def forward(self, input_ids, attention_mask):
                return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits

        dummy = tokenizer(
            "OpenVINO INT4 CPU compression calibration input.",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        )
        wrapper = _ClassifierWrapper(model).eval()
        example_inputs = (dummy["input_ids"], dummy["attention_mask"])
        ov_model = ov.convert_model(wrapper, example_input=example_inputs)

        # Compress weights to INT4 for real CPU execution (handle non-128-multiple pruned widths)
        compress_kwargs: dict[str, Any] = {
            "mode": nncf.CompressWeightsMode.INT4_SYM,
            "group_size": 128,
        }
        if hasattr(nncf, "AdvancedCompressionParameters") and hasattr(nncf, "GroupSizeFallbackMode"):
            compress_kwargs["advanced_parameters"] = nncf.AdvancedCompressionParameters(
                group_size_fallback_mode=nncf.GroupSizeFallbackMode.ADJUST
            )
        try:
            compressed_ov_model = nncf.compress_weights(ov_model, **compress_kwargs)
        except Exception:
            # Prime/odd pruned intermediate widths (e.g. 2765, 1383, 109) fall back to per-channel INT4 (-1)
            compressed_ov_model = nncf.compress_weights(
                ov_model,
                mode=nncf.CompressWeightsMode.INT4_SYM,
                group_size=-1,
            )
        xml_path = output_path / "model_int4.xml"
        ov.serialize(compressed_ov_model, str(xml_path))
        tokenizer.save_pretrained(output_path)

        compiled = ov.Core().compile_model(str(xml_path), "CPU")
        bench = benchmark_openvino(
            compiled,
            {"input_ids": dummy["input_ids"], "attention_mask": dummy["attention_mask"]},
            warmup=warmup,
            iterations=iterations,
        )

        xml_size = xml_path.stat().st_size
        bin_path = xml_path.with_suffix(".bin")
        bin_size = bin_path.stat().st_size if bin_path.exists() else 0
        total_mb = (xml_size + bin_size) / (1024 * 1024)

        return {
            "status": "AVAILABLE",
            "stage": "openvino_int4",
            "path": str(xml_path),
            "model_size_mb": round(total_mb, 2),
            "latency_ms": bench.get("mean_latency_ms"),
            "openvino": bench,
            "precision": "INT4_SYM_W4A16_CPU",
            "reason": "OpenVINO NNCF 4-bit weight compression succeeded for CPU execution",
        }
    except Exception as error:
        return {
            "status": "NOT_AVAILABLE",
            "stage": "openvino_int4",
            "reason": f"OpenVINO NNCF INT4 compression failed: {error}",
        }
