from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LayerProfile:
    name: str
    layer_type: str
    parameter_count: int
    shape: list[int] = field(default_factory=list)
    dtype: str = "unknown"
    supported_for_pruning: bool = False


@dataclass
class ModelProfile:
    model_name: str
    parameter_count: int
    trainable_parameter_count: int
    memory_mb: float
    layers: list[LayerProfile]
    estimated_flops: int | None = None
    latency_ms: float | None = None
    peak_ram_mb: float | None = None
    available: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_torch_model(model: Any, model_name: str = "local") -> ModelProfile:
    """Collect measurements from a torch.nn.Module without fabricating values."""
    try:
        import torch
    except ImportError as error:
        return ModelProfile(model_name, 0, 0, 0.0, [], available=False, error=str(error))

    layers = []
    parameters = list(model.parameters())
    for name, module in model.named_modules():
        own = list(module.parameters(recurse=False))
        if not own:
            continue
        layers.append(LayerProfile(
            name=name or "model",
            layer_type=type(module).__name__,
            parameter_count=sum(parameter.numel() for parameter in own),
            shape=list(own[0].shape),
            dtype=str(own[0].dtype),
            supported_for_pruning=type(module).__name__ in {"Linear", "Conv1d", "Conv2d"},
        ))
    bytes_used = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    
    # Process memory RSS
    peak_ram_mb = None
    try:
        import psutil
        peak_ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        pass

    return ModelProfile(
        model_name=model_name,
        parameter_count=sum(parameter.numel() for parameter in parameters),
        trainable_parameter_count=sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
        memory_mb=round(bytes_used / (1024 * 1024), 2),
        layers=layers,
        peak_ram_mb=peak_ram_mb,
    )


def load_huggingface_model(model_name: str, model_type: str = "sequence-classification", device: str = "cpu", local_files_only: bool = False) -> tuple[Any, Any]:
    """Load and validate a fine-tuned sequence classifier checkpoint."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("PyTorch and Transformers are required to load sequence classifiers") from error
    if model_type != "sequence-classification":
        raise ValueError(f"Unsupported model_type: {model_type}")

    from pathlib import Path
    if Path(model_name).is_dir():
        local_files_only = True

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        model_name, output_loading_info=True, local_files_only=local_files_only
    )
    
    missing_classifier = [
        name for name in loading_info.get("missing_keys", [])
        if "classifier" in name or "pre_classifier" in name
    ]
    unexpected_classifier = [
        name for name in loading_info.get("unexpected_keys", [])
        if "classifier" in name or "pre_classifier" in name
    ]
    if missing_classifier or unexpected_classifier:
        raise RuntimeError(
            "Checkpoint classifier weights are invalid: "
            f"missing={missing_classifier}, unexpected={unexpected_classifier}"
        )
    if getattr(model.config, "num_labels", None) != 2:
        raise RuntimeError(f"SST-2 requires exactly 2 classifier labels, got {getattr(model.config, 'num_labels', None)}")
    classifier = getattr(model, "classifier", None)
    has_classifier_weights = False
    if classifier is not None:
        if hasattr(classifier, "weight"):
            has_classifier_weights = True
        elif hasattr(classifier, "out_proj") and hasattr(classifier.out_proj, "weight"):
            has_classifier_weights = True
        elif any(p.numel() > 0 for p in classifier.parameters()):
            has_classifier_weights = True
    elif hasattr(model, "score") or hasattr(model, "logits_proj"):
        has_classifier_weights = True
    if not has_classifier_weights:
        raise RuntimeError("Checkpoint has no classifier weights")
    
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    # Pre-flight forward pass verification
    with torch.inference_mode():
        dummy_inputs = tokenizer(["Validation sentence one", "Validation sentence two"], return_tensors="pt", padding=True)
        dummy_inputs = {k: v.to(target_device) for k, v in dummy_inputs.items()}
        output = model(**dummy_inputs)
        logits = getattr(output, "logits", None)
        if logits is None:
            raise RuntimeError("Model forward pass did not return logits")
        if logits.shape != (2, 2):
            raise RuntimeError(f"Expected logits shape [2, 2], got {list(logits.shape)}")
        if not torch.isfinite(logits).all():
            raise RuntimeError("Forward pass logits contain NaN or Inf values")

    return model, tokenizer
