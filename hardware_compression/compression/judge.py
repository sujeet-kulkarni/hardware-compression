from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class JudgeDecision:
    status: str
    accuracy_loss: float | None
    feedback: str
    threshold: float
    within_ram_budget: bool = True
    size_reduced: bool = True


def judge_candidate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    max_accuracy_loss: float = 0.01,
    target_ram_mb: float | None = None,
    require_size_reduction: bool = True,
) -> JudgeDecision:
    """Make the numerical acceptance decision locally and deterministically.

    Python deterministic code strictly enforces all acceptance/rejection criteria.
    An LLM can never override this gate.
    """
    if candidate.get("status") not in ("ok", "MEASURED", "ACCEPT", "profiled"):
        reason = candidate.get("reason") or candidate.get("status") or "candidate metrics unavailable"
        return JudgeDecision("NOT_AVAILABLE", None, str(reason), threshold=max_accuracy_loss)

    baseline_accuracy = baseline.get("accuracy")
    candidate_accuracy = candidate.get("accuracy")
    if not isinstance(baseline_accuracy, (int, float)) or not isinstance(candidate_accuracy, (int, float)):
        return JudgeDecision("NOT_AVAILABLE", None, "baseline and candidate accuracy are required", threshold=max_accuracy_loss)

    accuracy_loss = baseline_accuracy - candidate_accuracy

    # RAM budget check
    within_ram_budget = True
    candidate_mem = candidate.get("peak_ram_mb") or candidate.get("memory_mb")
    if target_ram_mb is not None and isinstance(candidate_mem, (int, float)) and candidate_mem > target_ram_mb:
        within_ram_budget = False
        return JudgeDecision(
            "REJECT",
            round(accuracy_loss, 4),
            f"candidate memory ({candidate_mem:.1f} MB) exceeds target RAM ({target_ram_mb:.1f} MB)",
            threshold=max_accuracy_loss,
            within_ram_budget=False,
        )

    # Size reduction check
    size_reduced = True
    base_params = baseline.get("parameter_count") or baseline.get("parameters")
    cand_params = candidate.get("parameter_count") or candidate.get("parameters")
    if require_size_reduction and isinstance(base_params, (int, float)) and isinstance(cand_params, (int, float)):
        if cand_params >= base_params:
            size_reduced = False
            return JudgeDecision(
                "REJECT",
                round(accuracy_loss, 4),
                f"candidate does not reduce parameter count ({cand_params} >= {base_params})",
                threshold=max_accuracy_loss,
                size_reduced=False,
            )

    # Strict accuracy threshold check
    # Note: If accuracy_loss is 0.016 and max_accuracy_loss is 0.01, MUST REJECT!
    if accuracy_loss > max_accuracy_loss:
        return JudgeDecision(
            "REJECT",
            round(accuracy_loss, 4),
            f"accuracy loss {accuracy_loss:.4f} exceeds threshold {max_accuracy_loss:.4f}",
            threshold=max_accuracy_loss,
        )

    return JudgeDecision(
        "ACCEPT",
        round(accuracy_loss, 4),
        f"accuracy loss {accuracy_loss:.4f} is within threshold {max_accuracy_loss:.4f}",
        threshold=max_accuracy_loss,
    )
