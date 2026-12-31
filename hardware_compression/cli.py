import argparse
import copy
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import CompressionConfig, HardwareProfile
from .benchmark import benchmark_model, benchmark_openvino, benchmark_torch_model
from .compression.distilbert_pruning import prune_distilbert_ffn
from .compression.judge import judge_candidate
from .evaluation import evaluate_sst2
from .hardware import detect_hardware, get_process_memory_mb
from .models import load_huggingface_model, profile_torch_model
from .orchestration.graph import run_langgraph_optimization
from .pipeline import CompressionPipeline
from .quantization import (
    probe_int4_cpu_inference,
    quantize_openvino_int4,
    quantize_openvino_int8,
    quantize_torch_state_dict_storage,
)
from .reporting import generate_report
from .results import create_run_dir, write_benchmark_csv, write_json
from .visualization import visualize_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous hardware-aware model compression")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run the deterministic local reference model")
    demo.add_argument("--target-ram-mb", type=int, default=8192)
    demo.add_argument("--max-loss", type=float, default=0.01)
    demo.add_argument("--sparsity", type=float, default=0.10)

    for name in ("profile", "benchmark", "optimize"):
        command = subparsers.add_parser(name, help=f"{name} a real Hugging Face model")
        command.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english")
        command.add_argument("--target-ram-mb", type=int, default=6144)
        command.add_argument("--max-accuracy-loss", type=float, default=0.01)
        command.add_argument("--pruning-ratio", type=float, default=0.10)
        command.add_argument("--quant-bits", type=int, default=4)
        command.add_argument("--benchmark-iterations", type=int, default=20)
        command.add_argument("--eval-samples", type=int, default=500)
        command.add_argument("--max-iterations", type=int, default=5)
        command.add_argument("--seed", type=int, default=42)

    report = subparsers.add_parser("report", help="generate a report from a recorded run")
    report.add_argument("--run", required=True)

    plots = subparsers.add_parser("visualize", help="plot recorded measurements")
    plots.add_argument("--run", required=True)

    export = subparsers.add_parser("export", help="attempt OpenVINO export for a recorded run")
    export.add_argument("--run", required=True)

    hardware = subparsers.add_parser("hardware", help="show detected hardware and package versions")

    args = parser.parse_args()

    if args.command == "demo":
        report_res = CompressionPipeline(
            CompressionConfig(target_sparsity=args.sparsity, max_accuracy_loss=args.max_loss),
            HardwareProfile(ram_mb=args.target_ram_mb),
        ).run()
        print(json.dumps({**report_res.__dict__, "events": report_res.events}, indent=2))
    elif args.command == "hardware":
        print(json.dumps(detect_hardware(), indent=2))
    elif args.command == "report":
        out = generate_report(args.run)
        print(f"Report generated at: {out}")
    elif args.command == "visualize":
        plots_generated = visualize_run(args.run)
        print(json.dumps([str(p) for p in plots_generated], indent=2))
    elif args.command == "export":
        print(json.dumps(_export_openvino(args.run), indent=2))
    elif args.command == "optimize":
        _run_langgraph_optimize(args)
    else:
        _run_real_model(args)


def _run_langgraph_optimize(args: argparse.Namespace) -> None:
    """Execute the production LangGraph multi-agent optimization."""
    run_dir = create_run_dir()
    config = CompressionConfig(
        model_name=args.model,
        target_sparsity=args.pruning_ratio,
        max_accuracy_loss=args.max_accuracy_loss,
        target_ram_mb=args.target_ram_mb,
        quantization_bits=args.quant_bits,
        benchmark_iterations=args.benchmark_iterations,
        evaluation_samples=args.eval_samples,
        max_iterations=args.max_iterations,
        seed=args.seed,
    )
    write_json(run_dir / "config.json", asdict(config))

    # Run LangGraph multi-agent optimization
    result = run_langgraph_optimization(
        model_name=config.model_name,
        target_ram_mb=config.target_ram_mb,
        max_accuracy_loss=config.max_accuracy_loss,
        max_iterations=config.max_iterations,
        eval_samples=config.evaluation_samples,
        benchmark_iterations=config.benchmark_iterations,
        device=config.device,
        run_dir=run_dir,
    )

    # 1. Probe INT4 CPU Inference Kernel vs Storage
    int4_kernel_probe = probe_int4_cpu_inference()
    write_json(run_dir / "int4_probe.json", int4_kernel_probe)

    # 2. Packed INT4 Storage-Only Artifact Measurement
    try:
        model, _ = load_huggingface_model(config.model_name, local_files_only=True)
        quantized = quantize_torch_state_dict_storage(model.state_dict())
        baseline = result.get("baseline", {})
        baseline_size = baseline.get("model_size_mb", 256.0)
        quant_storage_mb = quantized.get("storage_mb", 0.0)
        compression_pct = round((1 - quant_storage_mb / baseline_size) * 100, 2) if baseline_size else 0.0

        quantized_row = {
            "stage": "quantized",
            "candidate_id": "int4_packed_storage",
            "parameters": baseline.get("parameter_count"),
            "model_size_mb": quant_storage_mb,
            "parameter_memory_mb": round(quant_storage_mb, 2),
            "process_ram_mb": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "latency_ms": None,
            "parameter_reduction_percent": 0.0,
            "compression_percent": compression_pct,
            "accuracy_loss": None,
            "speedup": None,
            "backend": "Storage_Only",
            "precision_mode": "INT4_PACKED",
            "status": "STORAGE_ONLY",
            "reason": "Packed signed-INT4 storage only; no INT4 CPU inference kernel claimed.",
        }
        # Append quantized row to benchmark.csv
        csv_path = run_dir / "benchmark.csv"
        if csv_path.exists():
            import csv
            with csv_path.open(newline="", encoding="utf-8") as h:
                existing = list(csv.DictReader(h))
            existing.append(quantized_row)
            write_benchmark_csv(csv_path, existing)
    except Exception as quant_err:
        write_json(run_dir / "quantization_error.json", {"error": str(quant_err)})

    # 3. Export OpenVINO Baseline and Optimized Candidate
    try:
        ov_res = _export_openvino(str(run_dir))
        write_json(run_dir / "openvino.json", ov_res)
    except Exception as ov_err:
        write_json(run_dir / "openvino.json", {"status": "NOT_AVAILABLE", "reason": str(ov_err)})

    # 3b. Export Runnable OpenVINO INT4 (W4A16) Model & Downloadable Zip Archives
    try:
        int4_res = _export_run_int4_and_zips(run_dir, result)
        write_json(run_dir / "openvino_int4.json", int4_res)
    except Exception as int4_err:
        write_json(run_dir / "openvino_int4.json", {"status": "NOT_AVAILABLE", "reason": str(int4_err)})

    # 4. Generate Visualizations
    try:
        plots = visualize_run(run_dir)
        write_json(run_dir / "plots.json", [str(p) for p in plots])
    except Exception as viz_err:
        write_json(run_dir / "visualize_error.json", {"error": str(viz_err)})

    # 5. Generate 23-Section Technical Report
    report_file = generate_report(run_dir)
    # Also save copy in reports/final_report.md
    try:
        shutil.copy(report_file, Path("reports") / "final_report.md")
    except Exception:
        pass

    # Print summary
    print(json.dumps({"run_dir": str(Path(run_dir)), **result}, indent=2, default=str))


def _run_real_model(args: argparse.Namespace) -> None:
    """Fallback handler for profile / benchmark commands."""
    config = CompressionConfig(
        model_name=args.model,
        target_sparsity=args.pruning_ratio,
        max_accuracy_loss=args.max_accuracy_loss,
        target_ram_mb=args.target_ram_mb,
        quantization_bits=args.quant_bits,
        benchmark_iterations=args.benchmark_iterations,
        evaluation_samples=args.eval_samples,
        max_iterations=args.max_iterations,
    )
    run_dir = create_run_dir()
    write_json(run_dir / "config.json", asdict(config))
    hardware = detect_hardware()
    write_json(run_dir / "hardware.json", hardware)

    try:
        model, tokenizer = load_huggingface_model(config.model_name, config.model_type, config.device)
        profile = profile_torch_model(model, config.model_name)
        write_json(run_dir / "model_profile.json", profile.to_dict())

        sample_inputs = tokenizer("a small CPU benchmark sentence", return_tensors="pt")
        latency = benchmark_model(model, sample_inputs, config.warmup_iterations, config.benchmark_iterations)
        evaluation = evaluate_sst2(model, tokenizer, config.evaluation_samples)

        original_dir = Path(run_dir) / "models" / "original"
        original_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(original_dir)
        tokenizer.save_pretrained(original_dir)
        model_size_mb = sum(p.stat().st_size for p in original_dir.rglob("*") if p.is_file()) / (1024 * 1024)

        baseline = {
            **profile.to_dict(),
            **latency,
            **evaluation,
            "model_size_mb": round(model_size_mb, 2),
            "peak_ram_mb": get_process_memory_mb(),
        }
        write_json(run_dir / "baseline.json", baseline)

        baseline_row = {
            "stage": "baseline",
            "candidate_id": "original",
            "parameters": baseline["parameter_count"],
            "model_size_mb": baseline["model_size_mb"],
            "parameter_memory_mb": baseline["memory_mb"],
            "process_ram_mb": baseline.get("peak_ram_mb"),
            "accuracy": baseline.get("accuracy"),
            "precision": baseline.get("precision"),
            "recall": baseline.get("recall"),
            "f1": baseline.get("f1"),
            "latency_ms": baseline.get("latency_ms"),
            "parameter_reduction_percent": 0.0,
            "compression_percent": 0.0,
            "accuracy_loss": 0.0,
            "speedup": 1.0,
            "backend": "PyTorch_CPU",
            "precision_mode": "FP32",
            "status": "MEASURED",
            "reason": "Measured baseline",
        }
        write_benchmark_csv(run_dir / "benchmark.csv", [baseline_row])

        result = {
            "status": "profiled",
            "model_name": config.model_name,
            "baseline": baseline,
            "hardware": hardware,
            "max_iterations": config.max_iterations,
            "optimized": {"status": "NOT_AVAILABLE", "reason": f"{args.command} command does not optimize."},
            "limitations": f"No optimization was requested ({args.command} only).",
        }
        write_json(run_dir / "final.json", result)
        print(json.dumps({"run_dir": str(Path(run_dir)), **result}, indent=2, default=str))
    except Exception as error:
        result = {
            "status": "NOT_AVAILABLE",
            "model_name": config.model_name,
            "hardware": hardware,
            "baseline": {},
            "optimized": {},
            "limitations": str(error),
        }
        write_json(run_dir / "final.json", result)
        print(json.dumps({"run_dir": str(Path(run_dir)), **result}, indent=2, default=str))


def _export_openvino(run: str) -> dict[str, Any]:
    """Export and benchmark baseline and accepted candidate under OpenVINO CPU runtime."""
    try:
        import openvino as ov
    except ImportError as error:
        result = {"status": "NOT_AVAILABLE", "reason": str(error)}
        write_json(Path(run) / "openvino.json", result)
        return result

    try:
        from .integrations import export_openvino
        run_dir = Path(run)
        final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))

        if not _has_openvino_baseline(run_dir):
            _export_openvino_baseline(run_dir)

        model_path, optimized_stage = _selected_optimized_model_path(run_dir, final)
        model, tokenizer = load_huggingface_model(str(model_path), local_files_only=True)
        benchmark_config = json.loads((Path(run) / "config.json").read_text(encoding="utf-8")) if (Path(run) / "config.json").exists() else {}

        warmup = int(benchmark_config.get("warmup_iterations", 3))
        iterations = int(benchmark_config.get("benchmark_iterations", 20))
        sequence_length = 128
        inputs = tokenizer(
            "OpenVINO CPU benchmark input for the fine-tuned SST-2 DistilBERT model.",
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=sequence_length,
        )

        torch_metrics = benchmark_torch_model(model, inputs, warmup, iterations)

        import torch
        from torch import nn

        class ClassifierWrapper(nn.Module):
            def __init__(self, classifier):
                super().__init__()
                self.classifier = classifier

            def forward(self, input_ids, attention_mask):
                return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits

        wrapper = ClassifierWrapper(model).eval()
        example_inputs = (inputs["input_ids"], inputs["attention_mask"])
        xml_path = export_openvino(
            wrapper,
            example_inputs,
            run_dir / "models" / "openvino",
            filename="compressed_model_optimized.xml",
        )

        core = ov.Core()
        compiled = core.compile_model(str(xml_path), "CPU")
        openvino_inputs = {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]}
        openvino_metrics = benchmark_openvino(compiled, openvino_inputs, warmup, iterations)

        logits_shape = openvino_metrics.get("output_shapes", [[]])[0]
        if logits_shape and logits_shape[-1] != 2:
            raise RuntimeError(f"OpenVINO output shape {logits_shape} does not expose 2 SST-2 classes")

        speedup = None
        if torch_metrics.get("status") == "ok" and openvino_metrics.get("status") == "ok":
            speedup = round(torch_metrics["mean_latency_ms"] / openvino_metrics["mean_latency_ms"], 3)

        accuracy = evaluate_sst2(model, tokenizer, int(benchmark_config.get("evaluation_samples", 500)))

        result = {
            "status": "EXPORTED",
            "stage": "openvino_optimized",
            "source_stage": optimized_stage,
            "path": str(xml_path),
            "version": getattr(ov, "__version__", "unknown"),
            "torch": torch_metrics,
            "openvino": openvino_metrics,
            "speedup": speedup,
            "accuracy": accuracy,
            "input": {"batch_size": int(inputs["input_ids"].shape[0]), "sequence_length": sequence_length},
            "output_shape": logits_shape,
        }

        # Compare vs OpenVINO baseline and PyTorch baseline
        baseline_openvino = json.loads((run_dir / "openvino_baseline.json").read_text(encoding="utf-8")) if (run_dir / "openvino_baseline.json").exists() else {}
        baseline_ov_latency = baseline_openvino.get("openvino", {}).get("mean_latency_ms")
        
        baseline_full = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8")) if (run_dir / "baseline.json").exists() else {}
        pytorch_baseline_latency = baseline_full.get("latency_ms")
        optimized_latency = openvino_metrics.get("mean_latency_ms")

        result["openvino_baseline_latency_ms"] = baseline_ov_latency
        result["pytorch_baseline_latency_ms"] = pytorch_baseline_latency
        result["speedup_vs_openvino_baseline"] = (
            round(baseline_ov_latency / optimized_latency, 3)
            if baseline_ov_latency and optimized_latency else None
        )
        result["speedup_vs_pytorch_baseline"] = (
            round(pytorch_baseline_latency / optimized_latency, 3)
            if pytorch_baseline_latency and optimized_latency else speedup
        )

        _update_openvino_results(run_dir, result)
        write_json(run_dir / "openvino.json", result)
        return result
    except Exception as error:
        result = {"status": "NOT_AVAILABLE", "reason": str(error)}
        write_json(Path(run) / "openvino.json", result)
        return result


def _has_openvino_baseline(run_dir: Path) -> bool:
    import csv
    csv_path = run_dir / "benchmark.csv"
    if not csv_path.exists():
        return False
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return any(row.get("stage") == "openvino_baseline" for row in csv.DictReader(handle))


def _export_openvino_baseline(run_dir: Path) -> dict:
    import openvino as ov
    import torch
    from torch import nn
    from .integrations import export_openvino

    model_path = run_dir / "models" / "original"
    model, tokenizer = load_huggingface_model(str(model_path), local_files_only=True)
    benchmark_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    warmup = int(benchmark_config.get("warmup_iterations", 3))
    iterations = int(benchmark_config.get("benchmark_iterations", 20))
    inputs = tokenizer(
        "OpenVINO CPU benchmark input for the fine-tuned SST-2 DistilBERT model.",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )

    class ClassifierWrapper(nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier

        def forward(self, input_ids, attention_mask):
            return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = ClassifierWrapper(model).eval()
    xml_path = export_openvino(
        wrapper,
        (inputs["input_ids"], inputs["attention_mask"]),
        run_dir / "models" / "openvino",
        filename="compressed_model.xml",
    )
    compiled = ov.Core().compile_model(str(xml_path), "CPU")
    openvino_metrics = benchmark_openvino(
        compiled,
        {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]},
        warmup,
        iterations,
    )
    result = {
        "status": "EXPORTED",
        "stage": "openvino_baseline",
        "path": str(xml_path),
        "version": getattr(ov, "__version__", "unknown"),
        "openvino": openvino_metrics,
        "output_shape": openvino_metrics.get("output_shapes", [[]])[0],
        "input": {"batch_size": 1, "sequence_length": 128},
    }
    _update_openvino_results(run_dir, result)
    write_json(run_dir / "openvino_baseline.json", result)
    return result


def _selected_optimized_model_path(run_dir: Path, final: dict) -> tuple[Path, str]:
    optimized = final.get("optimized", {})
    optimized_stage = optimized.get("stage")
    if not optimized_stage or optimized.get("status") != "ACCEPT":
        # Look for any accepted candidate in candidates list
        candidates = final.get("candidates", [])
        accepted = [c for c in candidates if c.get("status") == "ACCEPT" and str(c.get("stage", "")).startswith("pruned_")]
        if accepted:
            optimized_stage = accepted[0]["stage"]
        else:
            raise RuntimeError("No accepted optimized PyTorch candidate is recorded in final.json")
    model_path = run_dir / "models" / optimized_stage
    if not model_path.is_dir():
        raise FileNotFoundError(f"Selected optimized model was not saved: {model_path}")
    return model_path, optimized_stage


def _update_openvino_results(run_dir: Path, result: dict) -> None:
    csv_path = run_dir / "benchmark.csv"
    if not csv_path.exists():
        return
    import csv
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0].keys()) if rows else []
    if not fieldnames:
        return

    stage = result.get("stage")
    ov_metrics = result.get("openvino", {})
    source_stage = result.get("source_stage")

    source_row = next((r for r in rows if r.get("stage") == source_stage), {})
    rows = [r for r in rows if r.get("stage") != stage]

    new_row = {k: "" for k in fieldnames}
    new_row.update({
        "stage": stage,
        "latency_ms": ov_metrics.get("mean_latency_ms"),
        "speedup": result.get("speedup_vs_pytorch_baseline") or result.get("speedup"),
        "status": "MEASURED" if ov_metrics.get("status") == "ok" else ov_metrics.get("status"),
        "reason": f"Compiled OpenVINO CPU inference; source={source_stage}",
        "parameters": source_row.get("parameters", ""),
        "model_size_mb": source_row.get("model_size_mb", ""),
        "parameter_reduction_percent": source_row.get("parameter_reduction_percent", ""),
        "compression_percent": source_row.get("compression_percent", ""),
    })
    if stage == "openvino_optimized":
        acc = result.get("accuracy", {})
        new_row["accuracy"] = acc.get("accuracy")
        new_row["precision"] = acc.get("precision")
        new_row["recall"] = acc.get("recall")
        new_row["f1"] = acc.get("f1")

    rows.append(new_row)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _export_run_int4_and_zips(run_dir: Path, final_result: dict) -> dict[str, Any]:
    """Export runnable W4A16 OpenVINO INT4 artifacts and downloadable .zip bundles for a run."""
    import csv
    import zipfile

    try:
        src_dir, src_stage = _selected_optimized_model_path(run_dir, final_result)
    except Exception:
        src_dir = run_dir / "models" / "original"
        src_stage = "original"

    if not src_dir.is_dir():
        return {"status": "NOT_AVAILABLE", "reason": f"Source model directory missing: {src_dir}"}

    # Package pruned PyTorch model zip if pruned candidate was accepted
    if src_stage.startswith("pruned_"):
        pruned_zip = run_dir / "compressed_pruned_model.zip"
        with zipfile.ZipFile(pruned_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in src_dir.rglob("*"):
                if item.is_file():
                    zf.write(item, item.relative_to(src_dir))

    model, tokenizer = load_huggingface_model(str(src_dir), local_files_only=True)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    int4_dir = run_dir / "models" / "int4_openvino"
    int4_res = quantize_openvino_int4(
        model,
        tokenizer,
        int4_dir,
        warmup=int(cfg.get("warmup_iterations", 3)),
        iterations=int(cfg.get("benchmark_iterations", 20)),
    )
    if int4_res.get("status") != "AVAILABLE":
        return int4_res

    int4_zip = run_dir / "compressed_int4_cpu_model.zip"
    with zipfile.ZipFile(int4_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in int4_dir.rglob("*"):
            if item.is_file():
                zf.write(item, item.relative_to(int4_dir))
    int4_res["zip_path"] = str(int4_zip)
    int4_res["zip_size_mb"] = round(int4_zip.stat().st_size / (1024 * 1024), 2)
    int4_res["source_stage"] = src_stage

    baseline = final_result.get("baseline", {})
    base_size = float(baseline.get("model_size_mb") or 0.0)
    base_lat = float(baseline.get("latency_ms") or 0.0)
    int4_size = float(int4_res.get("model_size_mb") or 0.0)
    int4_lat = float(int4_res.get("latency_ms") or 0.0)
    compression_pct = round((1.0 - int4_size / base_size) * 100.0, 2) if base_size > 0 and int4_size > 0 else 0.0
    speedup = round(base_lat / int4_lat, 3) if base_lat > 0 and int4_lat > 0 else None
    int4_res["compression_percent"] = compression_pct
    int4_res["speedup"] = speedup

    csv_path = run_dir / "benchmark.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
            fieldnames = list(rows[0].keys()) if rows else []
        if fieldnames:
            source_row = next((r for r in rows if r.get("stage") == src_stage), {})
            rows = [r for r in rows if r.get("stage") != "openvino_int4"]
            new_row = {k: "" for k in fieldnames}
            new_row.update({
                "stage": "openvino_int4",
                "candidate_id": "openvino_nncf_int4",
                "parameters": source_row.get("parameters") or baseline.get("parameter_count", ""),
                "model_size_mb": int4_size,
                "parameter_memory_mb": int4_size,
                "latency_ms": int4_lat or None,
                "compression_percent": compression_pct,
                "parameter_reduction_percent": source_row.get("parameter_reduction_percent", 0.0),
                "speedup": speedup,
                "backend": "OpenVINO_NNCF_CPU",
                "precision_mode": "INT4_SYM_W4A16",
                "status": "MEASURED",
                "reason": f"Executable W4A16 OpenVINO INT4 CPU model; source={src_stage}",
            })
            rows.append(new_row)
            write_benchmark_csv(csv_path, rows)

    return int4_res


if __name__ == "__main__":
    main()
