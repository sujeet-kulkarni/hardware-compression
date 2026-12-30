"""Optional integrations for the production deployment path.

These functions import heavyweight dependencies lazily so the local reference
pipeline remains usable on a clean CPU-only machine.
"""

from pathlib import Path
from collections.abc import Mapping
from typing import Any


def ask_groq(prompt: str, model: str = "llama-3.3-70b-versatile") -> str:
    """Ask Groq for architecture reasoning using GROQ_API_KEY."""
    try:
        from groq import Groq
    except ImportError as error:
        raise RuntimeError("Install the optional 'cloud' extra to use Groq") from error
    client = Groq()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content or ""


def build_langgraph(analyst: Any, mechanic: Any, judge: Any) -> Any:
    """Build the report's analyst -> mechanic -> judge loop with LangGraph."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:
        raise RuntimeError("Install the optional 'cloud' extra to use LangGraph") from error

    graph = StateGraph(dict)
    graph.add_node("analyst", analyst)
    graph.add_node("mechanic", mechanic)
    graph.add_node("judge", judge)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "mechanic")
    graph.add_edge("mechanic", "judge")
    graph.add_conditional_edges("judge", lambda state: "analyst" if state["status"] == "retry" else END)
    return graph.compile()


def export_openvino(
    model: Any,
    example_inputs: dict[str, Any],
    output_dir: str | Path,
    filename: str = "compressed_model.xml",
) -> Path:
    """Convert a loaded PyTorch/Hugging Face model to OpenVINO IR.

    Passing the live torch.nn.Module selects OpenVINO's PyTorch frontend. A
    checkpoint directory is intentionally never passed as the input model.
    """
    try:
        import openvino as ov
    except ImportError as error:
        raise RuntimeError("Install the optional 'openvino' extra to export IR") from error

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if isinstance(example_inputs, Mapping):
        example_inputs = tuple(example_inputs.values())
    if isinstance(model, (str, Path)):
        raise TypeError("export_openvino requires a loaded PyTorch model object, not a checkpoint path")
    converted = ov.convert_model(model, example_input=example_inputs)
    xml_path = output_path / filename
    ov.serialize(converted, str(xml_path))
    return xml_path