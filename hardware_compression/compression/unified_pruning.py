"""Universal structural pruning engine for transformer sequence classifiers.

Supports:
- DistilBERT (transformer.layer[i].ffn.lin1 / lin2)
- BERT / MiniLM (bert.encoder.layer[i].intermediate.dense / output.dense)
- RoBERTa / XLM-RoBERTa (roberta.encoder.layer[i].intermediate.dense / output.dense)
- Electra / MobileBERT / DeBERTa (encoder.layer[i] FFN blocks)
- Universal heuristic fallback for arbitrary transformer encoder classifiers
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PruningSummary:
    ratio: float
    layers_pruned: int
    original_parameters: int
    final_parameters: int
    removed_parameters: int
    intermediate_dimensions: dict[str, tuple[int, int]]
    architecture: str = "unknown"


def _detect_transformer_layers(model: Any) -> tuple[Any, str]:
    """Find the list of transformer layer blocks and identify the architecture family."""
    # 1. DistilBERT
    if hasattr(model, "distilbert") and hasattr(model.distilbert, "transformer"):
        return model.distilbert.transformer.layer, "distilbert"
    
    # 2. BERT / MiniLM
    if hasattr(model, "bert") and hasattr(model.bert, "encoder") and hasattr(model.bert.encoder, "layer"):
        return model.bert.encoder.layer, "bert"

    # 3. RoBERTa / XLM-RoBERTa
    if hasattr(model, "roberta") and hasattr(model.roberta, "encoder") and hasattr(model.roberta.encoder, "layer"):
        return model.roberta.encoder.layer, "roberta"

    # 4. Electra
    if hasattr(model, "electra") and hasattr(model.electra, "encoder") and hasattr(model.electra.encoder, "layer"):
        return model.electra.encoder.layer, "electra"

    # 5. MobileBERT / DeBERTa / Generic fallback
    for name, module in model.named_modules():
        if type(module).__name__ in ("ModuleList", "TransformerEncoder") and len(module) > 0:
            sample = module[0]
            if hasattr(sample, "attention") or hasattr(sample, "intermediate"):
                return module, "generic_transformer"

    raise ValueError(
        f"Unsupported or unrecognized model architecture: {type(model).__name__}. "
        "Expected transformer layers under distilbert, bert, roberta, or electra."
    )


def _extract_ffn_pair(block: Any, arch_type: str) -> tuple[Any, Any, Any, str]:
    """Extract (lin1, lin2, parent_container, assignment_mode)."""
    try:
        from torch import nn
    except ImportError as error:
        raise RuntimeError("PyTorch is required for pruning") from error

    if arch_type == "distilbert":
        ffn = getattr(block, "ffn", None)
        if ffn is None or not isinstance(ffn.lin1, nn.Linear) or not isinstance(ffn.lin2, nn.Linear):
            raise ValueError("DistilBERT block does not expose ffn.lin1 and ffn.lin2")
        return ffn.lin1, ffn.lin2, ffn, "distilbert"

    if arch_type in ("bert", "roberta", "electra"):
        inter = getattr(block, "intermediate", None)
        out = getattr(block, "output", None)
        if inter is None or out is None:
            raise ValueError(f"Block in {arch_type} does not expose intermediate and output modules")
        lin1 = getattr(inter, "dense", None)
        lin2 = getattr(out, "dense", None)
        if not isinstance(lin1, nn.Linear) or not isinstance(lin2, nn.Linear):
            raise ValueError(f"Block in {arch_type} intermediate.dense/output.dense must be nn.Linear")
        return lin1, lin2, (inter, out), "bert_style"

    # Generic search for matching expansion/projection pair
    linears = [m for m in block.modules() if isinstance(m, nn.Linear)]
    for i in range(len(linears) - 1):
        l1, l2 = linears[i], linears[i + 1]
        if l1.out_features == l2.in_features and l1.out_features > l1.in_features:
            return l1, l2, (l1, l2), "generic"

    raise ValueError(f"Could not identify feed-forward linear pair in block {type(block).__name__}")


def prune_model_ffn(model: Any, ratio: float) -> PruningSummary:
    """Structurally prune transformer FFN intermediate neurons using L1-norm scoring across model architectures.
    
    Physically removes neurons using torch.index_select (not zero-masking), updating layer dimensions and weights.
    """
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("Model pruning requires PyTorch") from error

    if not 0 < ratio < 1:
        raise ValueError("ratio must be strictly between 0 and 1")

    layers, arch_type = _detect_transformer_layers(model)
    original_parameters = sum(parameter.numel() for parameter in model.parameters())
    dimensions: dict[str, tuple[int, int]] = {}

    last_new_width = None

    for index, block in enumerate(layers):
        lin1, lin2, parent, mode = _extract_ffn_pair(block, arch_type)

        if lin1.out_features != lin2.in_features:
            raise ValueError(
                f"Inconsistent FFN dimensions at layer {index}: "
                f"lin1 outputs {lin1.out_features}, but lin2 expects {lin2.in_features}"
            )

        old_width = lin1.out_features
        remove = min(int(old_width * ratio), old_width - 1)
        new_width = old_width - remove
        last_new_width = new_width

        # L1-norm neuron importance along input weights
        importance = lin1.weight.detach().abs().sum(dim=1)
        keep = torch.argsort(importance, descending=True)[:new_width]
        keep, _ = torch.sort(keep)

        # Allocate physically smaller nn.Linear layers
        new_lin1 = nn.Linear(
            lin1.in_features, len(keep), bias=lin1.bias is not None
        ).to(lin1.weight.device, lin1.weight.dtype)
        
        new_lin2 = nn.Linear(
            len(keep), lin2.out_features, bias=lin2.bias is not None
        ).to(lin2.weight.device, lin2.weight.dtype)

        with torch.no_grad():
            new_lin1.weight.copy_(lin1.weight.index_select(0, keep))
            if lin1.bias is not None:
                new_lin1.bias.copy_(lin1.bias.index_select(0, keep))
            new_lin2.weight.copy_(lin2.weight.index_select(1, keep))
            if lin2.bias is not None:
                new_lin2.bias.copy_(lin2.bias)

        # In-place module substitution
        if mode == "distilbert":
            parent.lin1 = new_lin1
            parent.lin2 = new_lin2
        elif mode == "bert_style":
            parent[0].dense = new_lin1
            parent[1].dense = new_lin2
        else:
            # Generic in-place replacement on block
            for name, mod in block.named_children():
                if mod is lin1:
                    setattr(block, name, new_lin1)
                elif mod is lin2:
                    setattr(block, name, new_lin2)

        dimensions[f"layer.{index}"] = (old_width, len(keep))

    # Update config intermediate/hidden dimension
    if hasattr(model, "config") and last_new_width is not None:
        if hasattr(model.config, "intermediate_size"):
            model.config.intermediate_size = last_new_width
        if hasattr(model.config, "hidden_dim"):
            model.config.hidden_dim = last_new_width

    final_parameters = sum(parameter.numel() for parameter in model.parameters())
    return PruningSummary(
        ratio=ratio,
        layers_pruned=len(layers),
        original_parameters=original_parameters,
        final_parameters=final_parameters,
        removed_parameters=original_parameters - final_parameters,
        intermediate_dimensions=dimensions,
        architecture=arch_type,
    )
