from typing import Any, Dict, List, Literal, Optional, TypedDict


class AgentLogEntry(TypedDict):
    agent: str
    role_type: Literal["TOOL_NODE", "LLM_AGENT", "HYBRID_JUDGE"]
    mode: Literal["DETERMINISTIC", "LLM_AGENT_MODE", "LOCAL_FALLBACK"]
    status: Literal["RUNNING", "COMPLETED", "FAILED", "SKIPPED"]
    start_time: float
    end_time: float
    duration_seconds: float
    inputs: Dict[str, Any]
    output: Dict[str, Any]
    error: Optional[str]


class AgentState(TypedDict, total=False):
    run_id: str
    run_dir: str
    model_name: str
    device: str
    target_ram_mb: int
    max_accuracy_loss: float
    max_iterations: int
    iteration: int
    seed: int
    evaluation_samples: int
    benchmark_iterations: int
    
    # Environment & model
    hardware: Dict[str, Any]
    model: Any
    tokenizer: Any
    baseline_profile: Dict[str, Any]
    baseline_metrics: Dict[str, Any]

    # Agent outputs & trace
    analyst_output: Dict[str, Any]
    mechanic_output: Dict[str, Any]
    evaluator_output: Dict[str, Any]
    judge_output: Dict[str, Any]
    
    # Candidate status
    current_ratio: float
    candidate_model_path: str
    candidate_metrics: Dict[str, Any]
    best_candidate: Optional[Dict[str, Any]]
    accepted_candidates: List[Dict[str, Any]]
    rejected_candidates: List[Dict[str, Any]]
    experiment_history: List[Dict[str, Any]]
    
    # Execution metadata
    agent_trace: List[AgentLogEntry]
    agent_logs: Dict[str, AgentLogEntry]
    status: Literal["RUNNING", "ACCEPT", "REJECT", "RETRY", "STOP", "FAILED"]
    feedback: str
    groq_mode: Literal["LLM_AGENT_MODE", "LOCAL_FALLBACK"]
