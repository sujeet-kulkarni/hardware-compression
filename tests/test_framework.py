import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from hardware_compression.agents.groq import AnalystPlan, groq_analyst_plan
from hardware_compression.benchmark import _latency_statistics, benchmark_torch_model
from hardware_compression.cli import _selected_optimized_model_path
from hardware_compression.compression.distilbert_pruning import prune_distilbert_ffn
from hardware_compression.compression.judge import judge_candidate
from hardware_compression.config import CompressionConfig, HardwareProfile
from hardware_compression.evaluation import evaluate_sst2
from hardware_compression.hardware import detect_hardware, get_process_memory_mb
from hardware_compression.integrations import export_openvino
from hardware_compression.model import TinySequentialModel
from hardware_compression.models import load_huggingface_model, profile_torch_model
from hardware_compression.orchestration.graph import build_langgraph_workflow
from hardware_compression.pipeline import CompressionPipeline
from hardware_compression.quantization import (
    dequantize,
    probe_int4_cpu_inference,
    quantize_4bit,
    quantize_openvino_int8,
    quantize_torch_state_dict_storage,
)
from hardware_compression.reporting import generate_report


class CompressionFrameworkTests(unittest.TestCase):
    def test_hardware_profile_reports_actual_runtime(self):
        hardware = detect_hardware()
        self.assertIn("python_version", hardware)
        self.assertGreaterEqual(hardware["logical_processors"], 1)
        self.assertIn("pytorch_version", hardware)
        self.assertIn("openvino_version", hardware)
        self.assertIn("transformers_version", hardware)

    def test_quantization_round_trip_is_bounded(self):
        original = [[-1.0, -0.25], [0.2, 0.9]]
        restored = dequantize(quantize_4bit(original))
        max_diff = max(abs(a - b) for left, right in zip(original, restored) for a, b in zip(left, right))
        self.assertLessEqual(max_diff, 0.15)

    def test_structural_pruning_keeps_dependency_graph_valid(self):
        model = TinySequentialModel.demo()
        original = model.parameter_count()
        report = CompressionPipeline(CompressionConfig(target_sparsity=0.20, max_accuracy_loss=0.05)).run(model)
        self.assertEqual(report.status, "accepted")
        self.assertLess(report.final_parameters, original)

    def test_distilbert_ffn_pruning_reduces_width_and_parameters(self):
        # Construct lightweight 2-layer DistilBERT
        model = DistilBertForSequenceClassification(
            DistilBertConfig(n_layers=2, dim=32, hidden_dim=64, n_heads=4, num_labels=2)
        )
        original_params = sum(p.numel() for p in model.parameters())
        summary = prune_distilbert_ffn(model, 0.10)
        self.assertLess(summary.final_parameters, original_params)
        for layer in model.distilbert.transformer.layer:
            self.assertEqual(layer.ffn.lin1.out_features, 58)
            self.assertEqual(layer.ffn.lin2.in_features, 58)
            self.assertEqual(layer.ffn.lin1.weight.shape, (58, 32))
            self.assertEqual(layer.ffn.lin2.weight.shape, (32, 58))

        # Forward pass after pruning works and returns valid [batch, 2] shape
        inputs = {"input_ids": torch.tensor([[101, 102], [101, 102]]), "attention_mask": torch.tensor([[1, 1], [1, 1]])}
        with torch.inference_mode():
            out = model(**inputs)
        self.assertEqual(out.logits.shape, (2, 2))
        self.assertTrue(torch.isfinite(out.logits).all())

    def test_distilbert_ffn_pruning_rejects_invalid_ratio(self):
        model = DistilBertForSequenceClassification(
            DistilBertConfig(n_layers=1, dim=16, hidden_dim=32, n_heads=2, num_labels=2)
        )
        with self.assertRaises(ValueError):
            prune_distilbert_ffn(model, 0.0)
        with self.assertRaises(ValueError):
            prune_distilbert_ffn(model, 1.0)

    def test_universal_pruning_supports_bert_and_roberta(self):
        from transformers import BertConfig, BertForSequenceClassification, RobertaConfig, RobertaForSequenceClassification
        from hardware_compression.compression.unified_pruning import prune_model_ffn

        # Test BERT / MiniLM architecture
        bert = BertForSequenceClassification(
            BertConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_labels=2)
        )
        orig_bert_params = sum(p.numel() for p in bert.parameters())
        res_bert = prune_model_ffn(bert, 0.10)
        self.assertEqual(res_bert.architecture, "bert")
        self.assertLess(res_bert.final_parameters, orig_bert_params)
        self.assertEqual(bert.bert.encoder.layer[0].intermediate.dense.out_features, 58)
        self.assertEqual(bert.bert.encoder.layer[0].output.dense.in_features, 58)

        # Test RoBERTa architecture
        roberta = RobertaForSequenceClassification(
            RobertaConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_labels=2)
        )
        orig_roberta_params = sum(p.numel() for p in roberta.parameters())
        res_roberta = prune_model_ffn(roberta, 0.10)
        self.assertEqual(res_roberta.architecture, "roberta")
        self.assertLess(res_roberta.final_parameters, orig_roberta_params)
        self.assertEqual(roberta.roberta.encoder.layer[0].intermediate.dense.out_features, 58)
        self.assertEqual(roberta.roberta.encoder.layer[0].output.dense.in_features, 58)

    def test_uninitialized_or_corrupt_classifier_head_rejection(self):
        with patch("transformers.AutoModelForSequenceClassification.from_pretrained") as mock_from_pretrained:
            mock_model = MagicMock()
            mock_model.config.num_labels = 3  # Invalid SST-2 labels (must be 2)
            mock_from_pretrained.return_value = (mock_model, {"missing_keys": ["classifier.weight"]})
            with patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()):
                with self.assertRaises(RuntimeError) as ctx:
                    load_huggingface_model("mock_model_name")
                self.assertIn("classifier", str(ctx.exception).lower())

    def test_judge_accepts_measured_loss_within_threshold(self):
        baseline = {"accuracy": 0.912, "parameter_count": 66955010}
        candidate = {"status": "ok", "accuracy": 0.906, "parameter_count": 63000000}
        decision = judge_candidate(baseline, candidate, max_accuracy_loss=0.01)
        self.assertEqual(decision.status, "ACCEPT")
        self.assertAlmostEqual(decision.accuracy_loss, 0.006)

    def test_judge_rejects_measured_loss_over_threshold(self):
        # Strict 1% threshold: a loss of 0.016 MUST be rejected
        baseline = {"accuracy": 0.912, "parameter_count": 66955010}
        candidate = {"status": "ok", "accuracy": 0.896, "parameter_count": 63000000}
        decision = judge_candidate(baseline, candidate, max_accuracy_loss=0.01)
        self.assertEqual(decision.status, "REJECT")
        self.assertAlmostEqual(decision.accuracy_loss, 0.016)
        self.assertIn("exceeds threshold", decision.feedback)

    def test_judge_rejects_candidate_when_memory_exceeds_budget(self):
        baseline = {"accuracy": 0.90, "parameter_count": 100}
        candidate = {"status": "ok", "accuracy": 0.90, "parameter_count": 80, "peak_ram_mb": 9000}
        decision = judge_candidate(baseline, candidate, max_accuracy_loss=0.05, target_ram_mb=8000)
        self.assertEqual(decision.status, "REJECT")
        self.assertIn("exceeds target RAM", decision.feedback)

    def test_judge_rejects_candidate_without_size_reduction(self):
        baseline = {"accuracy": 0.90, "parameter_count": 100}
        candidate = {"status": "ok", "accuracy": 0.90, "parameter_count": 100}
        decision = judge_candidate(baseline, candidate, max_accuracy_loss=0.05, require_size_reduction=True)
        self.assertEqual(decision.status, "REJECT")
        self.assertIn("does not reduce parameter count", decision.feedback)

    def test_groq_fallback_when_api_key_is_missing(self):
        with patch.dict("os.environ", {}, clear=True):
            plan, mode = groq_analyst_plan({"iteration": 0, "max_accuracy_loss": 0.01})
            self.assertEqual(mode, "LOCAL_FALLBACK")
            self.assertIn("target_pruning_ratio", plan)
            self.assertEqual(plan["model_type"], "DistilBERT")

    def test_groq_mock_call_validates_schema(self):
        mock_payload = {
            "model_type": "DistilBERT",
            "hardware_constraint": "CPU-only, ~8GB RAM",
            "recommended_strategy": "structural_ffn_pruning",
            "target_pruning_ratio": 0.10,
            "quantization": "openvino_int8",
            "accuracy_threshold": 0.01,
            "reasoning": "Conservative pruning preserves accuracy head while reducing intermediate matrix dimensions.",
            "risks": ["Slight accuracy drop"],
        }
        with patch.dict("os.environ", {"GROQ_API_KEY": "test_key_non_empty"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_choice = MagicMock()
                mock_choice.message.content = json.dumps(mock_payload)
                mock_response = MagicMock(choices=[mock_choice])
                mock_client.chat.completions.create.return_value = mock_response

                plan, mode = groq_analyst_plan({"iteration": 0})
                self.assertEqual(mode, "LLM_AGENT_MODE")
                self.assertEqual(plan["target_pruning_ratio"], 0.10)
                self.assertEqual(plan["recommended_strategy"], "structural_ffn_pruning")

    def test_packed_int4_storage_separation_from_inference(self):
        state_dict = {"layer.weight": torch.randn(16, 16)}
        result = quantize_torch_state_dict_storage(state_dict)
        self.assertEqual(result["status"], "STORAGE_ONLY")
        self.assertFalse(result["inference_capable"])
        self.assertIn("storage_bytes", result)

        probe = probe_int4_cpu_inference()
        self.assertIn(probe["status"], ("AVAILABLE", "NOT_AVAILABLE"))
        self.assertIn("inference_capable", probe)

    def test_openvino_export_uses_pytorch_object_not_saved_model_path(self):
        class TorchLikeModel:
            pass

        model = TorchLikeModel()
        example_inputs = ("input_ids", "attention_mask")
        with TemporaryDirectory() as directory:
            with patch("openvino.convert_model", return_value=object()) as convert:
                with patch("openvino.serialize"):
                    output = export_openvino(model, example_inputs, directory)
        convert.assert_called_once_with(model, example_input=example_inputs)
        self.assertEqual(output, Path(directory) / "compressed_model.xml")

    def test_openvino_int8_quantization_reports_not_available_without_nncf(self):
        with patch.dict("sys.modules", {"nncf": None}):
            res = quantize_openvino_int8(MagicMock(), MagicMock(), ["test text"], "out_dir")
            self.assertEqual(res["status"], "NOT_AVAILABLE")
            self.assertIn("nncf", res["reason"].lower())

    def test_openvino_optimized_selection_uses_recorded_accepted_candidate(self):
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "models" / "pruned_10").mkdir(parents=True)
            path, stage = _selected_optimized_model_path(
                run_dir,
                {"optimized": {"stage": "pruned_10", "status": "ACCEPT"}},
            )
        self.assertEqual(stage, "pruned_10")
        self.assertEqual(path.name, "pruned_10")

    def test_langgraph_workflow_compiles(self):
        app = build_langgraph_workflow()
        self.assertIsNotNone(app)

    def test_report_generation_from_artifacts_contains_23_sections(self):
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            final_data = {
                "status": "accepted",
                "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
                "max_accuracy_loss_threshold": 0.01,
                "agent_mode": "LOCAL_FALLBACK",
                "baseline": {"accuracy": 0.912, "latency_ms": 45.2, "parameter_count": 66955010, "model_size_mb": 256.1},
                "optimized": {"stage": "pruned_10", "accuracy": 0.906, "accuracy_loss": 0.006, "parameter_reduction_percent": 4.5, "compression_percent": 4.2, "latency_ms": 42.1, "speedup": 1.07},
            }
            (run_dir / "final.json").write_text(json.dumps(final_data), encoding="utf-8")
            (run_dir / "hardware.json").write_text(json.dumps({"cpu_model": "Intel", "logical_processors": 8}), encoding="utf-8")
            (run_dir / "benchmark.csv").write_text(
                "stage,parameters,model_size_mb,accuracy,latency_ms,status,reason\n"
                "baseline,66955010,256.1,0.912,45.2,MEASURED,baseline\n"
                "pruned_10,63955010,245.3,0.906,42.1,ACCEPT,within threshold\n",
                encoding="utf-8"
            )
            report_file = generate_report(run_dir)
            content = report_file.read_text(encoding="utf-8")

            # Verify that all 23 numbered sections are present in the output report
            for i in range(1, 24):
                self.assertIn(f"## {i}.", content, f"Section {i} missing from report")
            self.assertIn("0.912", content)
            self.assertIn("pruned_10", content)


if __name__ == "__main__":
    unittest.main()
