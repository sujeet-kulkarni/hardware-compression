import copy
import json
import time
from pathlib import Path
from typing import Any

from hardware_compression.agents.groq import groq_analyst_plan
from hardware_compression.agents.state import AgentLogEntry, AgentState
from hardware_compression.benchmark import benchmark_model
from hardware_compression.compression.distilbert_pruning import prune_distilbert_ffn
from hardware_compression.compression.judge import judge_candidate
from hardware_compression.evaluation import evaluate_sst2
from hardware_compression.hardware import detect_hardware, get_process_memory_mb
from hardware_compression.models import load_huggingface_model, profile_torch_model
from hardware_compression.results import write_benchmark_csv, write_json


def _log_agent_action(
    state: AgentState,
    agent_name: str,
    role_type: str,
    mode: str,
    started_at: float,
    inputs: dict[str, Any],
    output: dict[str, Any],
    status: str = "COMPLETED",
    error: str | None = None,
) -> None:
    ended_at = time.time()
    entry: AgentLogEntry = {
        "agent": agent_name,
        "role_type": role_type,
        "mode": mode,
        "status": status,
        "start_time": started_at,
        "end_time": ended_at,
        "duration_seconds": round(ended_at - started_at, 3),
        "inputs": inputs,
        "output": output,
        "error": error,
    }
    state.setdefault("agent_trace", []).append(entry)
    state.setdefault("agent_logs", {})[agent_name] = entry


def hardware_profiler_node(state: AgentState) -> AgentState:
    """Deterministic tool node that measures hardware constraints and establishes baseline."""
    started = time.time()
    run_dir = Path(state["run_dir"])
    inputs = {"model_name": state["model_name"], "device": state.get("device", "cpu")}
    
    try:
        hardware = detect_hardware()
        state["hardware"] = hardware
        write_json(run_dir / "hardware.json", hardware)

        # Load baseline model and tokenizer
        model, tokenizer = load_huggingface_model(state["model_name"], device=state.get("device", "cpu"))
        state["model"] = model
        state["tokenizer"] = tokenizer

        # Profile model layers and parameter memory
        profile = profile_torch_model(model, state["model_name"])
        state["baseline_profile"] = profile.to_dict()
        write_json(run_dir / "model_profile.json", state["baseline_profile"])

        # Save baseline model to disk to measure serialized size
        original_dir = run_dir / "models" / "original"
        original_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(original_dir)
        tokenizer.save_pretrained(original_dir)
        model_size_mb = sum(p.stat().st_size for p in original_dir.rglob("*") if p.is_file()) / (1024 * 1024)

        # Baseline evaluation
        eval_samples = state.get("evaluation_samples", 500)
        eval_metrics = evaluate_sst2(model, tokenizer, samples=eval_samples)
        if eval_metrics.get("status") != "ok":
            raise RuntimeError(f"Baseline SST-2 evaluation failed: {eval_metrics.get('reason')}")

        # Baseline latency benchmark
        dummy_input = tokenizer("Small benchmark sentence for CPU baseline.", return_tensors="pt")
        warmup = 3
        bench_iters = state.get("benchmark_iterations", 20)
        latency = benchmark_model(model, dummy_input, warmup=warmup, iterations=bench_iters)

        baseline_full = {
            **state["baseline_profile"],
            **latency,
            **eval_metrics,
            "model_size_mb": round(model_size_mb, 2),
            "peak_ram_mb": get_process_memory_mb(),
        }
        state["baseline_metrics"] = baseline_full
        write_json(run_dir / "baseline.json", baseline_full)

        # Initialize benchmark CSV with baseline row
        baseline_row = {
            "stage": "baseline",
            "candidate_id": "original",
            "parameters": baseline_full["parameter_count"],
            "model_size_mb": baseline_full["model_size_mb"],
            "parameter_memory_mb": baseline_full["memory_mb"],
            "process_ram_mb": baseline_full["peak_ram_mb"],
            "accuracy": baseline_full.get("accuracy"),
            "precision": baseline_full.get("precision"),
            "recall": baseline_full.get("recall"),
            "f1": baseline_full.get("f1"),
            "latency_ms": baseline_full.get("latency_ms"),
            "parameter_reduction_percent": 0.0,
            "compression_percent": 0.0,
            "accuracy_loss": 0.0,
            "speedup": 1.0,
            "backend": "PyTorch_CPU",
            "precision_mode": "FP32",
            "status": "MEASURED",
            "reason": "Measured uncompressed baseline on SST-2 validation set",
        }
        state["experiment_history"] = [baseline_row]
        write_benchmark_csv(run_dir / "benchmark.csv", [baseline_row])

        state["status"] = "RUNNING"
        state["iteration"] = 0
        state["accepted_candidates"] = []
        state["rejected_candidates"] = []

        _log_agent_action(
            state,
            agent_name="hardware_profiler",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={"status": "ok", "baseline_accuracy": baseline_full.get("accuracy")},
        )
    except Exception as error:
        state["status"] = "FAILED"
        state["feedback"] = str(error)
        _log_agent_action(
            state,
            agent_name="hardware_profiler",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={},
            status="FAILED",
            error=str(error),
        )
    return state


def analyst_node(state: AgentState) -> AgentState:
    """Analyst Agent: Uses Groq LLM reasoning when configured; otherwise falls back to deterministic rules."""
    started = time.time()
    iteration = state.get("iteration", 0)
    inputs = {
        "iteration": iteration,
        "max_accuracy_loss": state.get("max_accuracy_loss", 0.01),
        "target_ram_mb": state.get("target_ram_mb", 6144),
        "rejected_count": len(state.get("rejected_candidates", [])),
    }

    try:
        metadata = {
            "iteration": iteration,
            "hardware": state.get("hardware", {}),
            "baseline": state.get("baseline_metrics", {}),
            "max_accuracy_loss": state.get("max_accuracy_loss", 0.01),
            "rejected_candidates": state.get("rejected_candidates", []),
            "accepted_candidates": state.get("accepted_candidates", []),
        }

        plan, mode = groq_analyst_plan(metadata)
        state["analyst_output"] = plan
        state["groq_mode"] = mode
        
        # Determine current target pruning ratio (bounded)
        ratio = float(plan.get("target_pruning_ratio", 0.10))
        # Clamp to allowlisted safe values: 0.05, 0.10, 0.15, 0.20
        allowed = [0.05, 0.10, 0.15, 0.20]
        closest_ratio = min(allowed, key=lambda x: abs(x - ratio))
        state["current_ratio"] = closest_ratio

        _log_agent_action(
            state,
            agent_name="analyst",
            role_type="LLM_AGENT",
            mode=mode,
            started_at=started,
            inputs=inputs,
            output={"plan": plan, "selected_pruning_ratio": closest_ratio},
        )
    except Exception as error:
        state["status"] = "FAILED"
        state["feedback"] = str(error)
        _log_agent_action(
            state,
            agent_name="analyst",
            role_type="LLM_AGENT",
            mode="LOCAL_FALLBACK",
            started_at=started,
            inputs=inputs,
            output={},
            status="FAILED",
            error=str(error),
        )
    return state


def mechanic_node(state: AgentState) -> AgentState:
    """Mechanic Agent (Tool Node): Executes physical tensor surgery on FFN layers and saves candidate."""
    started = time.time()
    ratio = state.get("current_ratio", 0.10)
    stage_name = f"pruned_{int(round(ratio * 100))}"
    run_dir = Path(state["run_dir"])
    inputs = {"pruning_ratio": ratio, "stage": stage_name}

    try:
        import torch
        # Start from a clean, non-cumulative copy of the original baseline model
        base_model = state["model"]
        candidate_model = copy.deepcopy(base_model)
        tokenizer = state["tokenizer"]

        # Perform physical tensor surgery on DistilBERT FFN intermediate dimension
        summary = prune_distilbert_ffn(candidate_model, ratio)

        # Pre-flight forward pass verification
        with torch.inference_mode():
            dummy = tokenizer("candidate pre-flight validation", return_tensors="pt")
            out = candidate_model(**dummy)
            if out.logits.shape[-1] != 2 or not torch.isfinite(out.logits).all():
                raise RuntimeError("Candidate forward validation produced invalid logits")

        # Update intermediate/hidden dim in candidate config to reflect pruned intermediate dim
        first_dim = next(iter(summary.intermediate_dimensions.values()))[1]
        if hasattr(candidate_model.config, "intermediate_size"):
            candidate_model.config.intermediate_size = first_dim
        if hasattr(candidate_model.config, "hidden_dim"):
            candidate_model.config.hidden_dim = first_dim

        # Save candidate to isolated directory under results/<run_id>/models/
        candidate_dir = run_dir / "models" / stage_name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_model.save_pretrained(candidate_dir)
        tokenizer.save_pretrained(candidate_dir)

        # Save/reload round-trip verification: load from disk to confirm artifact integrity
        reloaded, _ = load_huggingface_model(str(candidate_dir), local_files_only=True)
        del reloaded

        state["candidate_model_path"] = str(candidate_dir)
        output_data = {
            "stage": stage_name,
            "pruning_summary": summary.__dict__,
            "saved_path": str(candidate_dir),
            "final_parameters": summary.final_parameters,
            "removed_parameters": summary.removed_parameters,
        }
        state["mechanic_output"] = output_data

        _log_agent_action(
            state,
            agent_name="mechanic",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output=output_data,
        )
    except Exception as error:
        state["status"] = "REJECT"
        state["feedback"] = f"Mechanic execution failed: {error}"
        _log_agent_action(
            state,
            agent_name="mechanic",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={},
            status="FAILED",
            error=str(error),
        )
    return state


def evaluator_node(state: AgentState) -> AgentState:
    """Evaluator Agent (Tool Node): Evaluates reloaded candidate on SST-2 validation set and measures CPU latency."""
    started = time.time()
    candidate_path = state.get("candidate_model_path")
    inputs = {"candidate_path": candidate_path}

    if not candidate_path or not Path(candidate_path).is_dir():
        state["status"] = "REJECT"
        state["feedback"] = "No valid candidate model directory was produced by Mechanic"
        _log_agent_action(
            state,
            agent_name="evaluator",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={},
            status="FAILED",
            error=state["feedback"],
        )
        return state

    try:
        # Load reloaded candidate from disk
        candidate_model, tokenizer = load_huggingface_model(candidate_path, local_files_only=True)
        eval_samples = state.get("evaluation_samples", 500)
        
        # Real SST-2 evaluation on validation split
        eval_metrics = evaluate_sst2(candidate_model, tokenizer, samples=eval_samples)
        if eval_metrics.get("status") != "ok":
            raise RuntimeError(f"Candidate SST-2 evaluation failed: {eval_metrics.get('reason')}")

        # Latency benchmark with identical protocol
        dummy_input = tokenizer("Small benchmark sentence for CPU baseline.", return_tensors="pt")
        bench_iters = state.get("benchmark_iterations", 20)
        latency = benchmark_model(candidate_model, dummy_input, warmup=3, iterations=bench_iters)

        # Serialized directory size
        candidate_dir = Path(candidate_path)
        model_size_mb = sum(p.stat().st_size for p in candidate_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        profile = profile_torch_model(candidate_model, candidate_dir.name).to_dict()

        baseline = state["baseline_metrics"]
        base_params = baseline["parameter_count"]
        cand_params = profile["parameter_count"]
        base_size = baseline["model_size_mb"]
        base_latency = baseline.get("latency_ms")
        cand_latency = latency.get("latency_ms")

        candidate_metrics = {
            **profile,
            **eval_metrics,
            **latency,
            "stage": candidate_dir.name,
            "candidate_id": candidate_dir.name,
            "model_size_mb": round(model_size_mb, 2),
            "peak_ram_mb": get_process_memory_mb(),
            "parameter_reduction_percent": round((1 - cand_params / base_params) * 100, 2) if base_params else 0.0,
            "compression_percent": round((1 - model_size_mb / base_size) * 100, 2) if base_size else 0.0,
            "speedup": round(base_latency / cand_latency, 3) if base_latency and cand_latency else None,
            "status": "MEASURED",
        }
        state["candidate_metrics"] = candidate_metrics
        state["evaluator_output"] = candidate_metrics

        _log_agent_action(
            state,
            agent_name="evaluator",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={
                "accuracy": candidate_metrics.get("accuracy"),
                "latency_ms": candidate_metrics.get("latency_ms"),
                "model_size_mb": candidate_metrics.get("model_size_mb"),
            },
        )
    except Exception as error:
        state["status"] = "REJECT"
        state["feedback"] = f"Evaluation failed: {error}"
        _log_agent_action(
            state,
            agent_name="evaluator",
            role_type="TOOL_NODE",
            mode="DETERMINISTIC",
            started_at=started,
            inputs=inputs,
            output={},
            status="FAILED",
            error=str(error),
        )
    return state


def judge_node(state: AgentState) -> AgentState:
    """Judge Agent (Hybrid): Python deterministic gate enforces acceptance; LLM provides explanation."""
    started = time.time()
    baseline = state["baseline_metrics"]
    candidate = state.get("candidate_metrics", {})
    max_accuracy_loss = state.get("max_accuracy_loss", 0.01)
    target_ram = state.get("target_ram_mb")
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 5)
    run_dir = Path(state["run_dir"])

    inputs = {
        "iteration": iteration,
        "max_iterations": max_iterations,
        "max_accuracy_loss": max_accuracy_loss,
        "candidate_accuracy": candidate.get("accuracy"),
        "baseline_accuracy": baseline.get("accuracy"),
    }

    # Deterministic Python numerical check
    decision = judge_candidate(
        baseline=baseline,
        candidate=candidate,
        max_accuracy_loss=max_accuracy_loss,
        target_ram_mb=target_ram,
    )

    decision_data = {
        "status": decision.status,
        "accuracy_loss": decision.accuracy_loss,
        "feedback": decision.feedback,
        "threshold": decision.threshold,
    }
    state["judge_output"] = decision_data
    state["feedback"] = decision.feedback

    # Formulate candidate benchmark row
    candidate_row = {
        "stage": candidate.get("stage", f"candidate_{iteration}"),
        "candidate_id": candidate.get("stage", f"candidate_{iteration}"),
        "parameters": candidate.get("parameter_count"),
        "model_size_mb": candidate.get("model_size_mb"),
        "parameter_memory_mb": candidate.get("memory_mb"),
        "process_ram_mb": candidate.get("peak_ram_mb"),
        "accuracy": candidate.get("accuracy"),
        "precision": candidate.get("precision"),
        "recall": candidate.get("recall"),
        "f1": candidate.get("f1"),
        "latency_ms": candidate.get("latency_ms"),
        "parameter_reduction_percent": candidate.get("parameter_reduction_percent"),
        "compression_percent": candidate.get("compression_percent"),
        "accuracy_loss": decision.accuracy_loss,
        "speedup": candidate.get("speedup"),
        "backend": "PyTorch_CPU",
        "precision_mode": "FP32",
        "status": decision.status,
        "reason": decision.feedback,
    }
    state.setdefault("experiment_history", []).append(candidate_row)

    if decision.status == "ACCEPT":
        state["status"] = "ACCEPT"
        state.setdefault("accepted_candidates", []).append(candidate_row)
        # Check if this is the best accepted candidate
        best = state.get("best_candidate")
        if best is None or (decision.accuracy_loss is not None and decision.accuracy_loss < best.get("accuracy_loss", 999.0)):
            state["best_candidate"] = candidate_row
    else:
        state.setdefault("rejected_candidates", []).append(candidate_row)
        if iteration + 1 < max_iterations:
            state["status"] = "RETRY"
            state["iteration"] = iteration + 1
        else:
            state["status"] = "STOP"
            state["feedback"] = f"Max iterations ({max_iterations}) reached without candidate meeting constraints"

    # Update benchmark.csv and agent_trace.json atomically
    write_benchmark_csv(run_dir / "benchmark.csv", state["experiment_history"])
    write_json(run_dir / "agent_trace.json", state.get("agent_trace", []))

    _log_agent_action(
        state,
        agent_name="judge",
        role_type="HYBRID_JUDGE",
        mode="DETERMINISTIC",
        started_at=started,
        inputs=inputs,
        output=decision_data,
    )
    return state


def build_langgraph_workflow():
    """Construct and compile the state graph."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:
        raise RuntimeError("LangGraph is required for the production multi-agent orchestration") from error

    workflow = StateGraph(AgentState)
    workflow.add_node("hardware_profiler", hardware_profiler_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("mechanic", mechanic_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("judge", judge_node)

    workflow.add_edge(START, "hardware_profiler")
    workflow.add_edge("hardware_profiler", "analyst")
    workflow.add_edge("analyst", "mechanic")
    workflow.add_edge("mechanic", "evaluator")
    workflow.add_edge("evaluator", "judge")

    # Conditional edge from judge
    def route_after_judge(state: AgentState) -> str:
        if state.get("status") == "RETRY":
            return "analyst"
        return END

    workflow.add_conditional_edges("judge", route_after_judge)
    return workflow.compile()


def run_langgraph_optimization(
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    target_ram_mb: int = 6144,
    max_accuracy_loss: float = 0.01,
    max_iterations: int = 5,
    eval_samples: int = 500,
    benchmark_iterations: int = 20,
    device: str = "cpu",
    run_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end multi-agent LangGraph optimization."""
    if run_dir is None:
        from hardware_compression.results import create_run_dir
        run_path = create_run_dir()
    else:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)

    app = build_langgraph_workflow()
    initial_state: AgentState = {
        "run_id": run_path.name,
        "run_dir": str(run_path),
        "model_name": model_name,
        "device": device,
        "target_ram_mb": target_ram_mb,
        "max_accuracy_loss": max_accuracy_loss,
        "max_iterations": max_iterations,
        "iteration": 0,
        "evaluation_samples": eval_samples,
        "benchmark_iterations": benchmark_iterations,
        "agent_trace": [],
        "agent_logs": {},
        "experiment_history": [],
    }

    final_state = app.invoke(initial_state)

    # Persist final trace and summary
    write_json(run_path / "agent_trace.json", final_state.get("agent_trace", []))
    
    best_candidate = final_state.get("best_candidate")
    result = {
        "status": "accepted" if best_candidate else "REJECTED",
        "model_name": model_name,
        "hardware": final_state.get("hardware", {}),
        "baseline": final_state.get("baseline_metrics", {}),
        "optimized": best_candidate or {"status": "NOT_AVAILABLE", "reason": "No candidate met acceptance constraints"},
        "max_iterations": max_iterations,
        "max_accuracy_loss_threshold": max_accuracy_loss,
        "candidates": final_state.get("experiment_history", []),
        "agent_mode": final_state.get("groq_mode", "LOCAL_FALLBACK"),
        "feedback": final_state.get("feedback", ""),
    }
    write_json(run_path / "final.json", result)
    return result
