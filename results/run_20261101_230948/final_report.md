# AGENTIC HARDWARE-AWARE MODEL COMPRESSION: AUTONOMOUS NEURAL NETWORK OPTIMIZATION FOR RESOURCE-CONSTRAINED ENVIRONMENTS

**Run Identifier:** `run_20261101_230948`  
**Final Status:** `REJECTED`  
**Optimization Target:** Fine-tuned SST-2 DistilBERT on CPU-only architecture  
**Configured Accuracy Constraint:** Max allowed loss = `0.0100` (1.00%)  
**Agent Orchestration Mode:** `LOCAL_FALLBACK`  

---

## 1. Abstract
This project implements an autonomous, hardware-aware model compression framework designed for resource-constrained 
edge and client CPU architectures (~8 GB RAM). Using a LangGraph state graph, the system coordinates an Analyst Agent 
(Groq LLM with deterministic local fallback), Mechanic Agent, Evaluator Agent, and a deterministic Python Judge. 
Rather than unverified weight masking, the framework executes true physical tensor surgery on the intermediate feed-forward 
network (FFN) dimension of DistilBERT, evaluates genuine accuracy on the Hugging Face GLUE SST-2 validation split, and 
benchmarks OpenVINO CPU inference. All reported metrics derive directly from executed run artifacts without fabrication.

## 2. Problem Statement
Transformer-based sequence classification models such as DistilBERT present severe memory and computational hurdles 
when deployed on edge hardware lacking dedicated accelerators. Unmanaged pruning often causes catastrophic accuracy degradation, 
while manual tuning is labor-intensive. Moreover, simulated benchmarks in literature frequently obscure execution realities, 
such as conflating INT4 storage savings with executable CPU inference kernels.

## 3. Objectives
- Implement an authentic multi-agent optimization loop using LangGraph.
- Execute verifiable physical tensor surgery on DistilBERT intermediate FFN layers (`lin1` and `lin2`).
- Enforce non-negotiable numerical acceptance boundaries via deterministic Python rules (max accuracy loss threshold: 0.01).
- Differentiate between packed INT4 storage artifacts and executable CPU inference kernels.
- Convert and benchmark verified candidates on OpenVINO CPU runtime against the PyTorch baseline.
- Persist inspectable execution traces and empirical artifacts without synthetic metrics.

## 4. Existing System and Limitations
Traditional neural network optimization pipelines rely on static heuristics or manual hyperparameter grid search. 
Existing systems frequently suffer from:
1. **Zero-Masking Artifacts:** Masked weights retain full memory allocation on disk and in RAM without speedup.
2. **Fabricated Benchmarks:** LLMs or scripts producing unverified accuracy and latency claims.
3. **Inflexible Boundaries:** Monolithic scripts that lack bounded self-correction when candidate performance collapses.

## 5. Proposed System
The proposed system establishes an autonomous, bounded multi-agent pipeline governed by LangGraph. 
A hardware profiler establishes runtime constraints; an analyst agent recommends bounded pruning ratios based on 
empirical feedback; a mechanic agent performs physical tensor dimension reduction; an evaluator agent executes real 
SST-2 evaluation; and a deterministic Judge enforces hard constraints. If a candidate degrades accuracy beyond the 
configured threshold, the system triggers a bounded retry loop, ultimately falling back to the baseline if no candidate succeeds.

## 6. Architecture
```
 [START] -> [Hardware Profiler (Tool)]
                   |
                   v
         [Analyst Agent (LLM / Fallback)] <---------+
                   |                               |
                   v                               | (RETRY within max iterations)
         [Mechanic Agent (Tool)]                   |
                   |                               |
                   v                               |
         [Evaluator Agent (Tool)]                  |
                   |                               |
                   v                               |
         [Deterministic Python Judge] -------------+
                   |
         (ACCEPT / STOP)
                   v
 [OpenVINO Export & CPU Benchmark] -> [Report & Visualization] -> [END]
```

## 7. Agent Roles and Actual LLM/Tool Distinction
- **Hardware Profiler (Tool Node):** Deterministic tool detecting CPU model, logical/physical cores, RAM, and package versions.
- **Analyst Agent (LLM Reasoning / Fallback):** Uses Groq Llama 3.3 70B when `GROQ_API_KEY` is provided to interpret metadata and recommend bounded pruning parameters. When Groq is unavailable, operates in `LOCAL_FALLBACK` mode.
- **Mechanic Agent (Tool Node):** Executes deterministic tensor surgery on `nn.Linear` FFN layers, saves candidate checkpoints, and reloads them for verification.
- **Evaluator Agent (Tool Node):** Runs inference on 500 SST-2 validation samples and measures CPU latency iterations.
- **Judge Agent (Hybrid Gate):** Python deterministic logic enforces `accuracy_loss <= max_accuracy_loss` and RAM budget constraints. The LLM cannot override Python acceptance decisions.

## 8. Model and Dataset
- **Model Checkpoint:** `distilbert-base-uncased-finetuned-sst-2-english` (2-label sequence classifier with trained classification head).
- **Evaluation Dataset:** Hugging Face GLUE SST-2 (`validation` split, 500 samples, CPU inference mode).
- **Positive Label:** Sentiment class 1; metrics computed using standard binary classification formulas.

## 9. Hardware/Software Environment
| Property | Recorded Value |
| --- | --- |
| `available_ram_mb` | `1124.26` |
| `cores` | `8` |
| `cpu_arch` | `AMD64` |
| `cpu_model` | `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel` |
| `cpu_vendor_model` | `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel` |
| `datasets_version` | `5.0.1` |
| `groq_version` | `1.7.0` |
| `langgraph_version` | `1.2.19` |
| `logical_processors` | `8` |
| `nncf_version` | `None` |
| `openvino_version` | `2026.4.0` |
| `os_name` | `Windows` |
| `os_release` | `11` |
| `os_version` | `10.0.26200` |
| `physical_cores` | `4` |
| `platform` | `Windows-11-10.0.26200-SP0` |
| `process_rss_mb` | `90.91` |
| `python_version` | `3.14.0` |
| `pytorch_version` | `2.14.0` |
| `ram_mb` | `8097` |
| `reserved_ram_mb` | `2024` |
| `total_ram_mb` | `8097.22` |
| `transformers_version` | `5.17.0` |

## 10. Baseline Methodology and Results
The baseline DistilBERT sequence classifier was loaded, pre-flight verified on dummy batches, and evaluated across 
500 SST-2 validation samples. Inference latency was benchmarked with 3 warmup cycles and 20 iterations.
| Property | Recorded Value |
| --- | --- |
| `accuracy` | `0.912` |
| `available` | `True` |
| `error` | `None` |
| `estimated_flops` | `None` |
| `f1` | `0.9185185185185186` |
| `latency_ms` | `414.07462999923155` |
| `memory_mb` | `255.41` |
| `model_name` | `distilbert-base-uncased-finetuned-sst-2-english` |
| `model_size_mb` | `256.1` |
| `parameter_count` | `66955010` |
| `peak_ram_mb` | `497.45` |
| `precision` | `0.9018181818181819` |
| `recall` | `0.9358490566037736` |
| `samples` | `500` |
| `status` | `ok` |
| `trainable_parameter_count` | `66955010` |

## 11. Structural Pruning Method
Targeted architecture: DistilBERT feed-forward network (`ffn`).
- `ffn.lin1`: weight shape `[intermediate_dim, hidden_dim]`
- `ffn.lin2`: weight shape `[hidden_dim, intermediate_dim]`
- Neuron importance: L1 norm of `lin1` weight rows (`sum(abs(lin1.weight[i, :]))`).
- Physical Surgery: Least important neurons are sliced out of `lin1.weight`, `lin1.bias`, and `lin2.weight` columns.
- Layer modules are replaced with new `nn.Linear` instances having reduced dimensions.

## 12. Quantization Method and Actual Status
- **INT4 Storage:** Evaluated via packed signed 4-bit codes with per-tensor scales. Status: `STORAGE_ONLY` (no CPU INT4 kernel claimed).
- **INT4 Inference Kernel:** Verified via runtime probe; marked `NOT_AVAILABLE` on CPU architectures lacking native 4-bit execution kernels.
- **OpenVINO INT8:** Explored via NNCF post-training quantization. If NNCF is not installed in the runtime, marked `NOT_AVAILABLE` with exact reason.

## 13. LangGraph Orchestration and Retry Loop
- **Executed Iterations:** `5`
- **Recorded Trace Steps:** `21` entries logged in `agent_trace.json`.
- **Maximum Iterations Limit:** `5` (bounded execution, no infinite loops).

## 14. Judge Rules
- Hard constraint: `baseline_accuracy - candidate_accuracy <= max_accuracy_loss`.
- Active threshold: `0.0100`.
- Requirement: Candidate must demonstrate parameter count reduction and finite logits without NaN/Inf values.

## 15. Rollback
Original checkpoint files under `models/original/` and previously accepted candidates are preserved. 
Failed candidate directories are flagged in benchmark records and never overwrite historical artifacts.

## 16. OpenVINO Conversion and CPU Benchmark
OpenVINO Status: `NOT_AVAILABLE`. Reason: `No accepted optimized PyTorch candidate is recorded in final.json`.

## 17. Results Tables and Graphs
### Benchmark Measurements
| stage | parameters | model_size_mb | accuracy | latency_ms | parameter_reduction_percent | compression_percent | speedup | status | reason |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 66955010 | 256.1 | 0.912 | 414.07462999923155 | 0.0 | 0.0 | 1.0 | MEASURED | Measured uncompressed baseline on SST-2 validation set |
| pruned_5 | 65544044 | 250.72 | 0.894 | 151.83732000004966 | 2.11 | 2.1 | 2.727 | REJECT | accuracy loss 0.0180 exceeds threshold 0.0100 |
| pruned_5 | 65544044 | 250.72 | 0.894 | 115.23358999984339 | 2.11 | 2.1 | 3.593 | REJECT | accuracy loss 0.0180 exceeds threshold 0.0100 |
| pruned_5 | 65544044 | 250.72 | 0.894 | 490.6503000005614 | 2.11 | 2.1 | 0.844 | REJECT | accuracy loss 0.0180 exceeds threshold 0.0100 |
| pruned_5 | 65544044 | 250.72 | 0.894 | 62.02839500037953 | 2.11 | 2.1 | 6.676 | REJECT | accuracy loss 0.0180 exceeds threshold 0.0100 |
| pruned_5 | 65544044 | 250.72 | 0.894 | 63.693310000235215 | 2.11 | 2.1 | 6.501 | REJECT | accuracy loss 0.0180 exceeds threshold 0.0100 |
| quantized | 66955010 | 31.93 | NA | NA | 0.0 | 87.53 | NA | STORAGE_ONLY | Packed signed-INT4 storage only; no INT4 CPU inference kernel claimed. |
| openvino_baseline | NA | NA | NA | 145.6214850069955 | NA | NA | NA | MEASURED | Compiled OpenVINO CPU inference; source=None |

## 18. Accuracy/Compression Trade-Off
Analysis of candidate accuracy versus parameter and disk size reduction:
- Baseline Accuracy: `0.912`
- Optimized Candidate Stage: `N/A`
- Optimized Accuracy: `N/A`
- Accuracy Loss: `N/A`
- Parameter Reduction: `N/A%`
- Disk Compression: `N/A%`

## 19. RAM and Latency Analysis
- Process RSS was monitored during execution to ensure memory safety on ~8 GB host.
- Baseline CPU Latency: `414.07462999923155 ms`
- Optimized Candidate Latency: `N/A ms`
- Speedup Factor: `N/Ax`

## 20. Limitations and Unavailable Stages
- **INT4 CPU Inference:** Currently marked `NOT_AVAILABLE`. Packed INT4 represents disk storage reduction only.
- **OpenVINO INT8:** Requires NNCF runtime. When NNCF is omitted from the local environment, INT8 remains unavailable.
- **Hardware Limits:** All benchmarks were collected on CPU execution; GPU-specific quantization kernels were excluded.

## 21. Reproducibility Instructions
To reproduce this optimization on Windows PowerShell:
```powershell
# 1. Run full LangGraph multi-agent optimization with strict 1% accuracy loss constraint
python -m hardware_compression.cli optimize --model distilbert-base-uncased-finetuned-sst-2-english --max-accuracy-loss 0.01 --eval-samples 500

# 2. Run unit and integration tests
python -m unittest discover -s tests -v

# 3. Launch interactive Streamlit dashboard
streamlit run app.py
```

## 22. Future Work
- Investigate lightweight INT8 calibration directly within OpenVINO when NNCF is present.
- Evaluate dynamic INT4/INT8 mixed-precision on upcoming AVX-VNNI CPU architectures.
- Expand structural pruning to multi-head self-attention attention heads with Fisher information scoring.

## 23. Conclusion
The autonomous hardware-aware compression framework achieved status `REJECTED` under rigorous empirical evaluation. 
Every recorded metric represents authentic executed forward passes on SST-2 validation data and genuine CPU latency benchmarks. 
By enforcing strict physical tensor surgery, deterministic safety gates, and transparent distinction between storage and execution, 
the framework delivers a reliable foundation for resource-constrained neural network deployment.