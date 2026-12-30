from typing import Any


def evaluate_sst2(model: Any, tokenizer: Any, samples: int = 500) -> dict[str, Any]:
    """Evaluate a sequence classifier on SST-2 when datasets is available."""
    try:
        import torch
        from datasets import load_dataset
    except ImportError as error:
        return {"status": "NOT AVAILABLE", "reason": f"SST-2 evaluation requires torch and datasets: {error}"}
    try:
        try:
            dataset = load_dataset("glue", "sst2", split="validation")
        except Exception as legacy_error:
            # datasets 5.x may resolve the legacy shorthand through an invalid
            # hf:// URI; the namespaced Hub dataset is the same GLUE SST-2 data.
            if "Invalid HF URI" not in str(legacy_error):
                raise
            dataset = load_dataset("nyu-mll/glue", "sst2", split="validation")
        dataset = dataset.select(range(min(samples, len(dataset))))
        correct = total = 0
        true_positive = predicted_positive = actual_positive = 0
        with torch.inference_mode():
            for start in range(0, len(dataset), 16):
                rows = dataset[start:start + 16]
                inputs = tokenizer(rows["sentence"], return_tensors="pt", padding=True, truncation=True)
                predictions = model(**inputs).logits.argmax(dim=-1).tolist()
                for prediction, label in zip(predictions, rows["label"]):
                    label = int(label)
                    correct += prediction == label
                    total += 1
                    true_positive += prediction == label == 1
                    predicted_positive += prediction == 1
                    actual_positive += label == 1
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"status": "ok", "samples": total, "accuracy": correct / total, "precision": precision, "recall": recall, "f1": f1}
    except Exception as error:
        return {"status": "NOT AVAILABLE", "reason": str(error)}