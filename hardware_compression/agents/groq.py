import json
import os
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class AnalystPlan(BaseModel):
    model_type: str = Field(description="Architecture family, e.g. DistilBERT")
    hardware_constraint: str = Field(description="Detected execution environment, e.g. CPU-only, 8GB RAM")
    recommended_strategy: str = Field(description="Selected compression strategy, e.g. structural_ffn_pruning")
    target_pruning_ratio: float = Field(ge=0.02, le=0.30, description="FFN neuron removal fraction")
    quantization: str = Field(description="OpenVINO INT8 or storage-only 4-bit")
    accuracy_threshold: float = Field(ge=0.0, lt=1.0, description="Maximum permitted accuracy degradation")
    reasoning: str = Field(description="Trade-off justification based on executed benchmarks")
    risks: list[str] = Field(default_factory=list, description="Observed or expected degradation risks")


def groq_analyst_plan(metadata: dict[str, Any], model: str | None = None) -> tuple[dict[str, Any], str]:
    """Call Groq API with sanitized metadata only (no weights or raw data).

    Returns (plan_dict, agent_mode) where agent_mode is either 'LLM_AGENT_MODE'
    or 'LOCAL_FALLBACK'.
    """
    # Load .env if present
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        from pathlib import Path
        for env_path in [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]:
            if env_path.exists():
                try:
                    for line in env_path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            if k.strip() == "GROQ_API_KEY" and v.strip():
                                api_key = v.strip().strip("'\"")
                                os.environ["GROQ_API_KEY"] = api_key
                                break
                except Exception:
                    pass
            if api_key:
                break

    if not api_key or not api_key.strip():
        fallback_plan = _deterministic_analyst_fallback(metadata)
        return fallback_plan, "LOCAL_FALLBACK"

    # Sanitized prompt containing non-sensitive metadata only and exact JSON schema
    schema_str = json.dumps(AnalystPlan.model_json_schema(), indent=2)
    prompt = (
        "You are the Analyst Agent in an autonomous neural network compression framework. "
        "Analyze the following measured hardware constraints, baseline profile, and prior iteration outcomes. "
        "Propose a bounded next compression experiment from supported operations: structural DistilBERT FFN pruning "
        "(ratios: 0.05, 0.10, 0.15, 0.20) and optional OpenVINO post-training INT8 quantization. "
        "Never invent benchmark measurements. Output ONLY a valid JSON object adhering strictly to this JSON Schema:\n"
        f"{schema_str}\n\n"
        f"Experiment Metadata:\n{json.dumps(metadata, indent=2, default=str)}"
    )

    try:
        from groq import Groq
        user_model = model or os.getenv("GROQ_MODEL")
        candidate_models = [user_model] if user_model else ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile"]
        client = Groq(api_key=api_key.strip(), timeout=20.0, max_retries=2)
        response = None
        last_err = None
        for cand in candidate_models:
            if not cand:
                continue
            try:
                response = client.chat.completions.create(
                    model=cand,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert AI system analyst. Return ONLY a valid JSON object matching "
                                "the AnalystPlan schema. Never output shell commands, Python code, or synthetic tensors."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                if response:
                    break
            except Exception as e:
                last_err = e
                continue

        if response is None:
            raise last_err or RuntimeError("No candidate Groq model succeeded")
        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        validated = AnalystPlan(**payload)
        return validated.model_dump(), "LLM_AGENT_MODE"
    except Exception as error:
        fallback_plan = _deterministic_analyst_fallback(metadata, error_note=str(error))
        return fallback_plan, "LOCAL_FALLBACK"


def _deterministic_analyst_fallback(metadata: dict[str, Any], error_note: str | None = None) -> dict[str, Any]:
    """Deterministic local rule engine when Groq API is unavailable or disabled."""
    iteration = int(metadata.get("iteration", 0))
    threshold = float(metadata.get("max_accuracy_loss", 0.01))
    
    # Bounded candidate ratios: 0.05 -> 0.10 -> 0.15 -> 0.20
    candidate_ratios = [0.05, 0.10, 0.15, 0.20]
    selected_ratio = candidate_ratios[min(iteration, len(candidate_ratios) - 1)]

    prior_rejections = metadata.get("rejected_candidates", [])
    if prior_rejections and iteration > 0:
        # If previous was rejected for accuracy loss, choose a more conservative ratio
        selected_ratio = 0.05

    reasoning = (
        f"Deterministic local strategy for CPU deployment with {threshold*100:.1f}% accuracy constraint. "
        f"Selected ratio {selected_ratio:.2f} based on iteration {iteration + 1}."
    )
    if error_note:
        reasoning += f" (Groq call failed with: {error_note}; reverted safely to local fallback)."

    return {
        "model_type": "DistilBERT",
        "hardware_constraint": "CPU-only, ~8GB RAM",
        "recommended_strategy": "distilbert_ffn_structural_pruning",
        "target_pruning_ratio": selected_ratio,
        "quantization": "openvino_int8_or_storage4",
        "accuracy_threshold": threshold,
        "reasoning": reasoning,
        "risks": [
            "FFN capacity reduction may degrade SST-2 classification performance beyond threshold",
            "Non-negligible CPU latency variance under concurrent background load",
        ],
    }
