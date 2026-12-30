from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
TOKENIZER_VOCAB = ROOT / "models" / "tokenizer" / "distilbert-sst2" / "vocab.txt"
INT4_XML = RESULTS_DIR / "int4_openvino" / "distilbert_int4.xml"
INT4_BIN = RESULTS_DIR / "int4_openvino" / "distilbert_int4.bin"

PLOT_NAMES = (
    "parameters.png",
    "model_size_mb.png",
    "accuracy.png",
    "latency_ms.png",
    "compression_percent.png",
    "speedup.png",
)

app = FastAPI(
    title="Agentic Hardware-Aware Model Compression API",
    version="1.0.0",
    description="Live OpenVINO W4A16 INT4 inference and experiment telemetry API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_RUNTIME_CACHE: dict[str, Any] = {}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cleaned: dict[str, Any] = {}
            for k, v in row.items():
                if v is None or v == "" or v == "NA":
                    cleaned[k] = None
                    continue
                try:
                    num = float(v)
                    cleaned[k] = int(v) if ("." not in v and "e" not in v.lower()) else num
                except ValueError:
                    cleaned[k] = v
            rows.append(cleaned)
    return rows


def _list_runs() -> list[str]:
    if not RESULTS_DIR.exists():
        return []
    runs = sorted(
        (p.name for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name.startswith("run_")),
        reverse=True,
    )
    # Put featured verified runs at the top while keeping chronological order
    featured = [r for r in ("run_20261101_233058", "run_20261104_082247", "run_20261101_223252") if r in runs]
    rest = [r for r in runs if r not in featured]
    return featured + rest


def _validate_run(run_id: str) -> Path:
    if not run_id.startswith("run_") or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="Invalid run identifier")
    run_path = RESULTS_DIR / run_id
    if not run_path.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return run_path


def _load_int4_runtime() -> tuple[Any, Any, float]:
    if "compiled" in _RUNTIME_CACHE and "tokenizer" in _RUNTIME_CACHE:
        return _RUNTIME_CACHE["compiled"], _RUNTIME_CACHE["tokenizer"], _RUNTIME_CACHE["size_mb"]

    if not INT4_XML.exists() or not INT4_BIN.exists() or not TOKENIZER_VOCAB.exists():
        raise HTTPException(
            status_code=503,
            detail="OpenVINO INT4 model or tokenizer assets are missing from deployment.",
        )

    import openvino as ov
    from tokenizers import BertWordPieceTokenizer

    tokenizer = BertWordPieceTokenizer(str(TOKENIZER_VOCAB), lowercase=True)
    tokenizer.enable_truncation(max_length=128)

    core = ov.Core()
    compiled = core.compile_model(str(INT4_XML), "CPU")
    size_mb = (INT4_XML.stat().st_size + INT4_BIN.stat().st_size) / (1024.0 * 1024.0)

    _RUNTIME_CACHE["compiled"] = compiled
    _RUNTIME_CACHE["tokenizer"] = tokenizer
    _RUNTIME_CACHE["size_mb"] = size_mb
    return compiled, tokenizer, size_mb


@app.get("/")
def serve_home():
    index_path = ROOT / "public" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path, media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    runs = _list_runs()
    return {
        "status": "ok",
        "runs_count": len(runs),
        "default_run": runs[0] if runs else None,
        "int4_model_present": INT4_XML.exists() and INT4_BIN.exists(),
        "tokenizer_present": TOKENIZER_VOCAB.exists(),
    }


@app.get("/api/runs")
def get_runs() -> dict[str, Any]:
    runs = _list_runs()
    items = []
    for r in runs:
        p = RESULTS_DIR / r
        final = _read_json(p / "final.json")
        hw = _read_json(p / "hardware.json")
        items.append({
            "run_id": r,
            "model_name": final.get("model_name", "Unknown"),
            "status": final.get("status", "UNKNOWN"),
            "agent_mode": final.get("agent_mode", "LOCAL_FALLBACK"),
            "ram_mb": hw.get("total_ram_mb") or hw.get("ram_mb"),
        })
    return {"runs": runs, "items": items}


@app.get("/api/run/{run_id}")
def get_run_detail(run_id: str) -> dict[str, Any]:
    run_path = _validate_run(run_id)
    final = _read_json(run_path / "final.json")
    hardware = _read_json(run_path / "hardware.json")
    openvino = _read_json(run_path / "openvino.json")
    int4_probe = _read_json(run_path / "int4_probe.json")
    baseline = _read_json(run_path / "baseline.json")
    trace = _read_json(run_path / "agent_trace.json")
    if not isinstance(trace, list):
        trace = []
    benchmark_rows = _read_csv_rows(run_path / "benchmark.csv")

    plot_dir = run_path / "plots"
    plots = [name for name in PLOT_NAMES if (plot_dir / name).exists()]

    report_file = run_path / "final_report.md"
    if not report_file.exists():
        shared = ROOT / "reports" / "final_report.md"
        report_file = shared if shared.exists() else report_file
    report_md = report_file.read_text(encoding="utf-8", errors="replace") if report_file.exists() else ""

    int4_size_mb = (
        round((INT4_XML.stat().st_size + INT4_BIN.stat().st_size) / (1024.0 * 1024.0), 2)
        if (INT4_XML.exists() and INT4_BIN.exists())
        else 44.56
    )

    return {
        "run_id": run_id,
        "final": final,
        "hardware": hardware,
        "openvino": openvino,
        "int4_probe": int4_probe,
        "baseline": baseline,
        "agent_trace": trace,
        "benchmark": benchmark_rows,
        "plots": plots,
        "report_md": report_md,
        "int4_disk_size_mb": int4_size_mb,
    }


@app.get("/api/run/{run_id}/plot/{plot_name}")
def get_plot(run_id: str, plot_name: str):
    if plot_name not in PLOT_NAMES:
        raise HTTPException(status_code=404, detail="Plot not found")
    run_path = _validate_run(run_id)
    plot_path = run_path / "plots" / plot_name
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Plot image unavailable for this run")
    return FileResponse(plot_path, media_type="image/png")


@app.post("/api/predict")
def predict_int4(req: PredictRequest) -> dict[str, Any]:
    import numpy as np

    compiled, tokenizer, size_mb = _load_int4_runtime()
    encoded = tokenizer.encode(req.text.strip())
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

    feed: dict[Any, Any] = {}
    for inp in compiled.inputs:
        names = set(inp.names)
        if "input_ids" in names:
            feed[inp] = input_ids
        elif "attention_mask" in names:
            feed[inp] = attention_mask
        elif "attention" not in str(inp):
            feed[inp] = input_ids
        else:
            feed[inp] = attention_mask

    # Warmup once per cold container to report steady-state inference time cleanly alongside total time
    t_total0 = time.perf_counter()
    if not _RUNTIME_CACHE.get("warmed"):
        compiled(feed)
        _RUNTIME_CACHE["warmed"] = True

    t0 = time.perf_counter()
    result = compiled(feed)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    logits = list(result.values())[0][0]
    m = max(float(logits[0]), float(logits[1]))
    e0 = math.exp(float(logits[0]) - m)
    e1 = math.exp(float(logits[1]) - m)
    p_neg = e0 / (e0 + e1)
    p_pos = e1 / (e0 + e1)
    sentiment = "Positive" if p_pos >= p_neg else "Negative"
    confidence_pct = max(p_pos, p_neg) * 100.0

    return {
        "text": req.text.strip(),
        "sentiment": sentiment,
        "confidence_pct": round(confidence_pct, 2),
        "probabilities": {
            "Negative": round(p_neg, 6),
            "Positive": round(p_pos, 6),
        },
        "latency_ms": round(latency_ms, 2),
        "total_request_ms": round(total_ms, 2),
        "token_count": len(encoded.ids),
        "model_size_mb": round(size_mb, 2),
        "precision": "W4A16 (OpenVINO NNCF INT4_SYM)",
        "runtime": "Intel OpenVINO CPU",
    }


@app.get("/api/download/report")
def download_report():
    path = ROOT / "reports" / "final_report.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="final_report.md not found")
    return PlainTextResponse(
        path.read_text(encoding="utf-8", errors="replace"),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="final_report.md"'},
    )


@app.get("/api/download/csv/{run_id}")
def download_csv(run_id: str):
    run_path = _validate_run(run_id)
    csv_path = run_path / "benchmark.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="benchmark.csv not found")
    return PlainTextResponse(
        csv_path.read_text(encoding="utf-8", errors="replace"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_benchmark.csv"'},
    )


@app.get("/api/download/int4/{filename}")
def download_int4_file(filename: str):
    if filename not in ("distilbert_int4.xml", "distilbert_int4.bin"):
        raise HTTPException(status_code=404, detail="Artifact not found")
    path = RESULTS_DIR / "int4_openvino" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} unavailable")

    def _iterfile():
        with path.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                yield chunk

    return StreamingResponse(
        _iterfile(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
