# Agentic AI Framework for Hardware-Aware Model Compression: Autonomous Neural Network Optimization for Resource-Constrained Environments

A reproducible, hardware-aware neural network optimization framework that employs an authentic multi-agent workflow coordinated by LangGraph to plan, execute, evaluate, accept/reject, and iteratively optimize sequence classification models on client and edge CPU architectures (~8 GB RAM).

---

## 1. Non-Negotiable Scientific Principles

1. **No Fabricated Benchmarks:** Every accuracy, precision, recall, F1, model size, memory RSS, latency, and speedup number derives strictly from executed code and recorded run artifacts.
2. **Deterministic Safety Gating:** Numerical acceptance and rejection rules are strictly enforced by Python code (`judge_candidate`). An LLM may reason about results or suggest next steps, but can never override safety constraints.
3. **Transparent Quantization Boundaries:** Packed INT4 storage artifacts are explicitly distinguished from executable CPU inference kernels. True INT4 CPU inference is marked `NOT_AVAILABLE` when no compatible execution kernel exists on the host platform.
4. **Physical Tensor Surgery:** Pruning performs real tensor surgery on DistilBERT intermediate feed-forward network (FFN) layers (`lin1` and `lin2`), physically reducing matrix dimensions and parameters without zero-masking.
5. **Strict Artifact Preservation:** Historical experiment directories under `results/` and baseline checkpoints under `models/original/` are never overwritten or destructively modified.

---

## 2. Multi-Agent Architecture (LangGraph)

The optimization loop coordinates specialized nodes across three explicit operational tiers:

```
[START]
   │
   ▼
[Hardware Profiler (Tool Node)]
   │
   ▼
[Analyst Agent (LLM / Local Fallback)] ◄──────────┐
   │                                              │
   ▼                                              │ (RETRY if rejected & iteration < max)
[Mechanic Agent (Tool Node)]                      │
   │                                              │
   ▼                                              │
[Evaluator Agent (Tool Node)]                     │
   │                                              │
   ▼                                              │
[Deterministic Judge (Python Gate)] ──────────────┘
   │
   ├─► ACCEPT: Export to OpenVINO & Compile
   └─► STOP: Max retries reached, fallback to baseline
   │
   ▼
[Visualizations & 23-Section Technical Report]
   │
   ▼
 [END]
```

### Agent Roles & Types
- **Hardware Profiler (Deterministic Tool Node):** Discovers OS release, CPU model, physical cores, logical processors, total/available RAM, live process RSS, and installed library versions.
- **Analyst Agent (LLM Reasoning Agent / Fallback):** When `GROQ_API_KEY` is configured, queries Groq (Llama 3.3 70B) with non-sensitive experiment metadata to recommend bounded pruning ratios. When Groq is not configured or fails, smoothly operates in `LOCAL_FALLBACK` mode.
- **Mechanic Agent (Deterministic Tool Node):** Computes L1 neuron importance scores on `ffn.lin1`, executes physical tensor slicing on `ffn.lin1` and `ffn.lin2`, saves the candidate checkpoint, and reloads it to confirm artifact serialization integrity.
- **Evaluator Agent (Deterministic Tool Node):** Measures candidate accuracy, precision, recall, and F1 on 500 samples of the Hugging Face GLUE SST-2 validation split; benchmarks CPU inference latency over repeated warmup and measurement iterations.
- **Judge Agent (Hybrid Gate):** Python deterministic rules enforce `accuracy_loss <= max_accuracy_loss` and memory budgets. If accepted, flags candidate as `ACCEPT`. If rejected, triggers a bounded `RETRY` (up to 5 iterations). If all candidates fail, preserves the uncompressed baseline.
- **Report Agent:** Automatically compiles an exhaustive 23-section technical report (`final_report.md`) from empirical run artifacts (`final.json`, `baseline.json`, `benchmark.csv`, `openvino.json`, `agent_trace.json`).

---

## 3. Installation & Environment Setup

### Prerequisites
- Windows 10/11 (or Linux)
- Python 3.10+ (tested on Python 3.14.0)
- Approximately 8 GB RAM

### Install Package in Editable Mode
In PowerShell:
```powershell
cd "D:\hardware-compression"
python -m pip install -e ".[ml,cloud,openvino,dev]"
```

### Configure Optional Groq API Key
Copy the template to `.env`:
```powershell
Copy-Item .env.example .env
```
Add your key inside `.env`:
```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```
*(Note: `.env` is ignored by Git and never committed).*

---

## 4. Usage & Reproducibility Guide

All commands run directly in Windows PowerShell:

### 1. Detect Hardware and Package Environment
```powershell
python -m hardware_compression.cli hardware
```

### 2. Run Deterministic Reference Pipeline
```powershell
python -m hardware_compression.cli demo --target-ram-mb 8192 --max-loss 0.01 --sparsity 0.10
```

### 3. Run Test Suite
```powershell
python -m unittest discover -s tests -v
```

### 4. Profile Fine-Tuned DistilBERT Checkpoint
```powershell
python -m hardware_compression.cli profile --model distilbert-base-uncased-finetuned-sst-2-english
```

### 5. Execute Full Multi-Agent Optimization
**Strict Research Constraint (1% Max Allowed Loss):**
```powershell
python -m hardware_compression.cli optimize --model distilbert-base-uncased-finetuned-sst-2-english --max-accuracy-loss 0.01 --eval-samples 500 --benchmark-iterations 20
```

**Relaxed Exploration Constraint (5% Max Allowed Loss):**
```powershell
python -m hardware_compression.cli optimize --model distilbert-base-uncased-finetuned-sst-2-english --max-accuracy-loss 0.05 --eval-samples 500 --benchmark-iterations 20
```

### 6. Export & Benchmark OpenVINO for a Recorded Run
```powershell
python -m hardware_compression.cli export --run results/<run_id>
```

### 7. Generate Visualizations & Technical Report
```powershell
python -m hardware_compression.cli visualize --run results/<run_id>
python -m hardware_compression.cli report --run results/<run_id>
```

### 8. Launch Interactive Streamlit Dashboard (Local Full Optimization + 3-Model Comparison)
```powershell
pip install -r requirements-local.txt
streamlit run app.py
```

### 9. Deployed Web Console (Vercel FastAPI + Live OpenVINO INT4)
The hosted web application (`api/index.py` + `public/index.html`, configured via `vercel.json`) runs live DistilBERT W4A16 INT4 inference via Intel OpenVINO (`results/int4_openvino/distilbert_int4.xml`) and serves recorded telemetry, charts, downloads, and reports from `results/`. To run the FastAPI web app locally:
```powershell
pip install -r requirements.txt
uvicorn api.index:app --reload
```

---

## 5. Artifact Layout

Each optimization invocation writes isolated, non-destructive artifacts:
```
results/<run_id>/
├── baseline.json              # Baseline accuracy, latency, FLOPs, and model size
├── hardware.json              # Complete hardware and OS profile
├── model_profile.json         # Layer-by-layer parameter and shape breakdown
├── config.json                # Invocation configuration and thresholds
├── agent_trace.json           # Step-by-step multi-agent execution log with timings
├── benchmark.csv              # Empirical measurements across all evaluated candidates
├── final.json                 # Final decision, selected candidate, and limitations
├── openvino.json              # OpenVINO IR conversion metrics and CPU latency speedup
├── openvino_baseline.json     # Uncompressed baseline OpenVINO IR benchmark
├── models/
│   ├── original/              # Serialized PyTorch baseline checkpoint
│   ├── pruned_5/              # 5% pruned candidate checkpoint
│   ├── pruned_10/             # 10% pruned candidate checkpoint
│   └── openvino/              # Exported OpenVINO XML and BIN IR models
└── plots/
    ├── parameters.png         # Parameter count across stages
    ├── model_size_mb.png      # Serialized disk size comparison
    ├── accuracy.png           # SST-2 accuracy across candidates
    ├── latency_ms.png         # CPU inference latency comparison
    ├── compression_percent.png# Compression percentage vs baseline
    └── speedup.png            # Latency speedup factors
```

---

## 6. Implementation Status Matrix

| Component | Status | Evidence |
|---|---|---|
| Baseline checkpoint validation | **PASS** | Validates 2 labels, verifies classifier weights, runs pre-flight forward pass (`models.py`) |
| SST-2 validation evaluation | **PASS** | 500 deterministic samples on GLUE validation split via `datasets` (`evaluation.py`) |
| Structural FFN pruning | **PASS** | Physical tensor surgery on `ffn.lin1`/`lin2`; reduces parameter count without masking (`distilbert_pruning.py`) |
| LangGraph state machine | **PASS** | `build_langgraph_workflow` coordinates Profiler -> Analyst -> Mechanic -> Evaluator -> Judge (`graph.py`) |
| Groq LLM agent reasoning | **PASS** | Validates structured `AnalystPlan` with Groq API; falls back to `LOCAL_FALLBACK` when key is absent (`groq.py`) |
| Deterministic Python Judge | **PASS** | Rejects candidates exceeding `max_accuracy_loss` (e.g. 0.016 rejected under 0.01 threshold) (`judge.py`) |
| Bounded retry loop | **PASS** | Automatically retries up to `max_iterations = 5` with feedback; terminates safely (`graph.py`) |
| OpenVINO CPU conversion | **PASS** | PyTorch frontend conversion via `ov.convert_model` and serialization to XML/BIN (`integrations.py`) |
| INT4 CPU inference kernel | **NOT_AVAILABLE** | Accurately probed; marked unavailable on CPU; separated strictly from INT4 storage (`quantization.py`) |
| Packed INT4 storage artifact | **PASS** | Serialized state-dict packing achieves ~250.7 MB footprint without claiming inference (`quantization.py`) |
| OpenVINO INT8 quantization | **NOT_AVAILABLE** | Accurately probed; reports missing `nncf` dependency without fabricating IR files (`quantization.py`) |
| Streamlit dashboard | **PASS** | 8 dedicated views displaying real `agent_trace.json` and artifact metrics (`app.py`) |
| Unit & integration tests | **PASS** | 18 automated unit tests verified passing (`tests/test_framework.py`) |
| 23-Section technical report | **PASS** | Generated directly from empirical JSON/CSV artifacts (`reports/final_report.md`) |
