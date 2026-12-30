"""DistilBERT FFN intermediate pruning module (Backward compatible interface)."""

from typing import Any
from .unified_pruning import PruningSummary, prune_model_ffn


def prune_distilbert_ffn(model: Any, ratio: float) -> PruningSummary:
    """Structurally prune transformer intermediate neurons using L1 scores."""
    return prune_model_ffn(model, ratio)
