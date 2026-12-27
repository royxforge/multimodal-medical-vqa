"""Regression tests covering audit fixes across metrics, uncertainty, checkpoints,
pipeline, model, API, and evaluator modules.

Heavy imports (torch/transformers) are skipped when unavailable, matching the
approach used by the existing test modules.
"""

import asyncio
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

pytest.importorskip("torch", reason="MedVQA regression tests require torch")

import torch

from src.evaluation import metrics as metrics_mod
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_bertscore,
    compute_bleu,
    compute_brier_score,
    compute_closed_ended_accuracy,
    compute_ece,
    compute_ood_detection_auroc,
    compute_rouge_l,
)
from src.inference.checkpoint import (
    load_checkpoint_state_dict,
    load_model_checkpoint,
    resolve_checkpoint_file,
)
from src.inference.pipeline import MedVQAPipeline
from src.inference.uncertainty import MonteCarloDropout, TemperatureScaler


# ── Metrics ─────────────────────────────────────────────────────────────────


class TestMetricsValidation:
    def test_empty_predictions_return_zero_scores_not_nan(self):
        assert compute_closed_ended_accuracy([], []) == {
            "accuracy": 0.0,
            "correct": 0,
            "total": 0,
        }
        assert compute_bleu([], []) == {
            "bleu_1": 0.0,
            "bleu_2": 0.0,
            "bleu_3": 0.0,
            "bleu_4": 0.0,
        }
        assert compute_rouge_l([], []) == {
            "rouge_l_precision": 0.0,
            "rouge_l_recall": 0.0,
            "rouge_l_f1": 0.0,
        }
        # BERTScore fallback must include all three keys.
        assert compute_bertscore([], []) == {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
        }

    def test_mismatched_lengths_raise_value_error(self):
        with pytest.raises(ValueError):
            compute_closed_ended_accuracy(["yes"], [])
        with pytest.raises(ValueError):
            compute_bleu(["yes"], ["yes", "no"])
        with pytest.raises(ValueError):
            compute_rouge_l(["yes"], [])
        with pytest.raises(ValueError):
            compute_bertscore(["yes"], [])
        with pytest.raises(ValueError):
            compute_all_metrics(["yes"], [], is_yesno=[True, False])

    def test_bleu_rejects_invalid_max_n(self):
        for bad in (0, -1, True, 2.5):
            with pytest.raises(ValueError):
                compute_bleu(["yes"], ["yes"], max_n=bad)


class TestCalibrationMetrics:
    def test_ece_counts_zero_confidence_in_first_bin(self):
        result = compute_ece(np.array([0.0]), np.array([0.0]), n_bins=5)
        assert result["bin_stats"], "confidence 0.0 must land in the first bin"
        assert result["bin_stats"][0]["count"] == 1
        assert result["bin_stats"][0]["confidence"] == pytest.approx(0.0)
        assert result["ece"] == pytest.approx(0.0)

        result2 = compute_ece(np.array([0.0]), np.array([1.0]), n_bins=5)
        assert result2["ece"] == pytest.approx(1.0)

    def test_ece_empty_inputs(self):
        result = compute_ece(np.array([]), np.array([]))
        assert result["ece"] == 0.0
        assert result["max_calibration_error"] == 0.0
        assert result["bin_stats"] == []

    def test_ece_and_brier_validate_inputs(self):
        with pytest.raises(ValueError):
            compute_ece(np.array([0.5]), np.array([0.0, 1.0]))
        with pytest.raises(ValueError):
            compute_ece(np.array([1.5]), np.array([1.0]))
        with pytest.raises(ValueError):
            compute_ece(np.array([-0.1]), np.array([1.0]))
        with pytest.raises(ValueError):
            compute_ece(np.array([np.nan]), np.array([1.0]))
        with pytest.raises(ValueError):
            compute_ece(np.zeros((2, 2)), np.zeros((2, 2)))
        with pytest.raises(ValueError):
            compute_ece(np.array([0.5]), np.array([1.0]), n_bins=0)
        with pytest.raises(ValueError):
            compute_brier_score(np.array([0.5]), np.array([0.0, 1.0]))

    def test_brier_empty_returns_zero(self):
        assert compute_brier_score(np.array([]), np.array([])) == 0.0

    def test_ood_auroc_constant_and_invalid_inputs(self):
        assert compute_ood_detection_auroc(np.array([0.5, 0.5]), np.array([0.5])) == 0.5
        assert compute_ood_detection_auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
        with pytest.raises(ValueError):
            compute_ood_detection_auroc(np.array([]), np.array([0.5]))
        with pytest.raises(ValueError):
            compute_ood_detection_auroc(np.array([0.5]), np.array([]))
        with pytest.raises(ValueError):
            compute_ood_detection_auroc(np.array([np.inf]), np.array([0.5]))

    def test_all_metrics_drops_non_finite_confidences(self):
        metrics = compute_all_metrics(
            predictions=["yes", "no", "yes"],
            references=["yes", "no", "no"],
            confidences=np.array([0.9, np.nan, np.inf]),
            ood_confidences=np.array([np.nan]),
        )
        # Only the single finite confidence contributes to calibration.
        assert metrics["ece"] == pytest.approx(0.1)
        assert metrics["brier_score"] == pytest.approx(0.01)
        assert "ood_auroc" not in metrics

    def test_all_metrics_rejects_out_of_range_and_length_mismatch(self):
        with pytest.raises(ValueError):
            compute_all_metrics(["yes"], ["yes"], confidences=np.array([1.2]))
        with pytest.raises(ValueError):
            compute_all_metrics(["yes"], ["yes"], confidences=np.array([0.5, 0.6]))


# ── Uncertainty ─────────────────────────────────────────────────────────────


class _DropoutLogitsModel(torch.nn.Module):
    """Tiny model whose logits vary with dropout while in MC mode."""

    def __init__(self, vocab: int = 4):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=0.5)
        self.batch_norm = torch.nn.BatchNorm1d(2)
        self.vocab = vocab
        self.calls = 0

    def forward(self, images, input_ids, attention_mask, vision_outputs=None):
        self.calls += 1
        batch, seq = input_ids.shape
        base = torch.ones(batch, seq, self.vocab)
        return {"logits": self.dropout(base)}


class TestMonteCarloDropout:
    def test_rejects_invalid_num_samples(self):
        model = _DropoutLogitsModel()
        for bad in (0, -2, True, 1.5, "3"):
            with pytest.raises(ValueError):
                MonteCarloDropout(model, num_samples=bad)

    def test_sample_restores_mixed_module_modes(self):
        model = _DropoutLogitsModel()
        model.train()
        model.dropout.eval()
        model.batch_norm.train()

        mc = MonteCarloDropout(model, num_samples=3)
        inputs = torch.zeros(2, 3, dtype=torch.long)
        mask = torch.ones(2, 3)
        out = mc.sample(torch.zeros(2, 3, 8, 8), inputs, mask)

        assert out["logits"].shape == (2, 3, 4)
        assert out["predictions"].shape == (2, 3)
        # Dropout was enabled for sampling and restored to its prior eval state.
        assert model.dropout.training is False
        assert model.batch_norm.training is True

    def test_answer_ids_produce_sequence_level_logits(self):
        model = _DropoutLogitsModel()
        model.eval()
        mc = MonteCarloDropout(model, num_samples=2)
        input_ids = torch.zeros(2, 3, dtype=torch.long)
        answer_ids = torch.zeros(2, 2, dtype=torch.long)
        mask = torch.ones(2, 3)

        out = mc.sample(
            torch.zeros(2, 3, 8, 8), input_ids, mask, answer_ids=answer_ids
        )
        assert out["logits"].shape == (2, 2, 2, 4)
        assert out["predictions"].shape == (2, 2, 2)

        uncertainty = mc.compute_uncertainty(out["predictions"], out["logits"])
        assert uncertainty["confidences"].shape == (2,)
        assert uncertainty["predictive_entropies"].shape == (2,)
        assert uncertainty["mutual_informations"].shape == (2,)
        assert uncertainty["confidence"] == pytest.approx(float(uncertainty["confidences"][0]))

    def test_answer_ids_batch_mismatch_and_prompt_validation(self):
        mc = MonteCarloDropout(_DropoutLogitsModel(), num_samples=2)
        images = torch.zeros(1, 3, 8, 8)
        with pytest.raises(ValueError):
            mc.sample(None, torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3))
        with pytest.raises(ValueError):
            mc.sample(images, None, torch.ones(1, 3))
        with pytest.raises(ValueError):
            mc.sample(
                images,
                torch.zeros(1, 3, dtype=torch.long),
                torch.ones(1, 3),
                answer_ids=torch.zeros(2, 2, dtype=torch.long),
            )
        with pytest.raises(ValueError):
            mc.sample(
                images,
                torch.zeros(1, 0, dtype=torch.long),
                torch.ones(1, 0),
                answer_ids=torch.zeros(1, 2, dtype=torch.long),
            )

    def test_compute_uncertainty_validates_logits(self):
        mc = MonteCarloDropout(_DropoutLogitsModel(), num_samples=2)
        with pytest.raises(ValueError):
            mc.compute_uncertainty(None, np.zeros((2, 4)))
        with pytest.raises(ValueError):
            mc.compute_uncertainty(None, np.array([[[np.nan, 1.0]]]))
        with pytest.raises(ValueError):
            mc.compute_uncertainty(np.zeros((3, 2)), np.zeros((2, 2, 3)))

    def test_invalid_temperature_is_ignored(self):
        mc = MonteCarloDropout(_DropoutLogitsModel(), num_samples=2)
        logits = np.array([[[2.0, 0.0], [2.0, 0.0]]])
        predictions = np.array([[[0], [0]]])
        baseline = mc.compute_uncertainty(predictions, logits)

        scaler = TemperatureScaler()
        scaler._fitted = True
        with torch.no_grad():
            scaler.temperature.fill_(float("nan"))
        nan_result = mc.compute_uncertainty(predictions, logits, temperature_scaler=scaler)
        assert nan_result["confidence"] == pytest.approx(baseline["confidence"])

        with torch.no_grad():
            scaler.temperature.fill_(0.0)
        zero_result = mc.compute_uncertainty(predictions, logits, temperature_scaler=scaler)
        assert zero_result["confidence"] == pytest.approx(baseline["confidence"])

        with torch.no_grad():
            scaler.temperature.fill_(2.0)
        valid_result = mc.compute_uncertainty(predictions, logits, temperature_scaler=scaler)
        assert valid_result["confidence"] < baseline["confidence"]


class TestTemperatureScaler:
    def test_fit_validates_inputs(self):
        scaler = TemperatureScaler()
        with pytest.raises(ValueError):
            scaler.fit([], [])
        with pytest.raises(ValueError):
            scaler.fit([torch.zeros(2, 3)], [])
        with pytest.raises(ValueError):
            scaler.fit([torch.zeros(0, 3)], [torch.zeros(0, dtype=torch.long)])
        with pytest.raises(ValueError):
            scaler.fit([torch.zeros(2, 3)], [torch.zeros(3, dtype=torch.long)])

    def test_fit_produces_finite_clamped_temperature(self):
        torch.manual_seed(0)
        scaler = TemperatureScaler()
        logits = [torch.randn(10, 3)]
        labels = [torch.randint(0, 3, (10,))]
        scaler.fit(logits, labels)
        value = float(scaler.temperature.item())
        assert scaler._fitted is True
        assert math.isfinite(value)
        assert 1e-2 <= value <= 1e4

    def test_calibrate_falls_back_to_valid_temperature(self):
        scaler = TemperatureScaler()
        logits = torch.tensor([[1.0, 2.0]])
        expected = torch.softmax(logits, dim=-1)
        scaler._fitted = True
        with torch.no_grad():
            scaler.temperature.fill_(0.0)
        assert torch.allclose(scaler.calibrate(logits), expected)


# ── Checkpoints ─────────────────────────────────────────────────────────────


class _UnsafePayload:
    """Module-level class so it can be pickled into an untrusted checkpoint."""


class TestCheckpointHelpers:
    def test_file_and_directory_resolution(self, tmp_path):
        bin_file = tmp_path / "pytorch_model.bin"
        bin_file.write_bytes(b"placeholder")
        assert resolve_checkpoint_file(bin_file) == bin_file
        assert resolve_checkpoint_file(tmp_path) == bin_file

        safetensors = tmp_path / "model.safetensors"
        safetensors.write_bytes(b"placeholder")
        # Preferred over pytorch_model.bin.
        assert resolve_checkpoint_file(tmp_path) == safetensors

        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError):
            resolve_checkpoint_file(empty)
        with pytest.raises(FileNotFoundError):
            resolve_checkpoint_file(tmp_path / "missing")

    def test_load_model_checkpoint_round_trip(self, tmp_path):
        source = torch.nn.Linear(3, 2)
        target = torch.nn.Linear(3, 2)
        path = tmp_path / "model.pt"
        torch.save({"state_dict": source.state_dict()}, path)

        resolved = load_model_checkpoint(target, path, strict=True)
        assert resolved == path
        for key, value in source.state_dict().items():
            assert torch.equal(target.state_dict()[key], value)

    def test_non_tensor_payload_rejected(self, tmp_path):
        path = tmp_path / "bad.pt"
        torch.save({"foo": "bar"}, path)
        with pytest.raises(ValueError):
            load_checkpoint_state_dict(path)

    def test_torch_load_is_called_with_weights_only(self, tmp_path, monkeypatch):
        source = torch.nn.Linear(2, 2)
        path = tmp_path / "model.pt"
        torch.save(source.state_dict(), path)

        seen = {}
        real_load = torch.load

        def fake_load(*args, **kwargs):
            seen.update(kwargs)
            return real_load(*args, **kwargs)

        monkeypatch.setattr("src.inference.checkpoint.torch.load", fake_load)
        _, state = load_checkpoint_state_dict(path)
        assert seen.get("weights_only") is True
        assert state.keys() == source.state_dict().keys()

    def test_custom_pickle_object_cannot_load(self, tmp_path):
        path = tmp_path / "unsafe.pt"
        torch.save(_UnsafePayload(), path)
        with pytest.raises(Exception):
            load_checkpoint_state_dict(path)

    def test_pipeline_rejects_malicious_temperature_scaler(self, tmp_path):
        path = tmp_path / "scaler.pt"
        torch.save(_UnsafePayload(), path)
        pipeline = MedVQAPipeline(temperature_scaler_path=str(path))
        assert pipeline.temperature_scaler is None
        assert pipeline._temperature() == 1.0


# ── Pipeline ────────────────────────────────────────────────────────────────


class _RecordingAPI:
    def __init__(self):
        self.calls = []

    def predict(self, image_path, question):
        self.calls.append((image_path, question))
        return "API answer"


class _FakeVisionEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, image_tensor):
        self.calls += 1
        batch = image_tensor.shape[0]
        patches = torch.ones(batch, 2, 4, requires_grad=True)
        cls = torch.ones(batch, 4, requires_grad=True)
        return {"patch_embeddings": patches, "cls_embedding": cls}


class TestPipeline:
    def test_constructor_validates_numeric_options(self):
        with pytest.raises(ValueError):
            MedVQAPipeline(mc_dropout_samples=0)
        with pytest.raises(ValueError):
            MedVQAPipeline(mc_dropout_samples=True)
        with pytest.raises(ValueError):
            MedVQAPipeline(max_new_tokens=0)
        with pytest.raises(ValueError):
            MedVQAPipeline(max_new_tokens=1.5)
        pipeline = MedVQAPipeline(use_mc_dropout=False, mc_dropout_samples=5, max_new_tokens=12)
        assert pipeline.use_mc_dropout is False
        assert pipeline.mc_dropout_samples == 5
        assert pipeline.max_new_tokens == 12

    def test_api_mode_confidence_is_none_not_fabricated(self):
        api = _RecordingAPI()
        pipeline = MedVQAPipeline(api_llm_client=api, temperature_scaling=False)
        result = pipeline.predict(
            "image.png", "Is the lung clear?", generate_heatmap=False
        )
        assert result.answer == "API answer"
        assert result.confidence is None
        assert result.predictive_entropy is None
        assert result.uncertainty_flag is False
        assert result.heatmap_path is None
        assert api.calls == [("image.png", "Is the lung clear?")]

    def test_temperature_scaler_loading_validates_value(self, tmp_path):
        valid = tmp_path / "valid.pt"
        torch.save({"temperature": torch.tensor(2.0)}, valid)
        pipeline = MedVQAPipeline(temperature_scaler_path=str(valid))
        assert pipeline._temperature() == pytest.approx(2.0)

        invalid = tmp_path / "invalid.pt"
        torch.save(float("inf"), invalid)
        pipeline2 = MedVQAPipeline(temperature_scaler_path=str(invalid))
        assert pipeline2.temperature_scaler is None
        assert pipeline2._temperature() == 1.0

    def test_vision_cache_uses_content_and_bounds_size(self):
        pipeline = MedVQAPipeline(cache_vision=True)
        encoder = _FakeVisionEncoder()
        pipeline.model = SimpleNamespace(vision_encoder=encoder)

        image = torch.zeros(1, 3, 4, 4)
        first = pipeline._get_vision_outputs(image, "same.png")
        second = pipeline._get_vision_outputs(image.clone(), "same.png")
        assert encoder.calls == 1
        assert first is second
        assert first["patch_embeddings"].requires_grad is False
        assert first["cls_embedding"].requires_grad is False

        changed = torch.ones(1, 3, 4, 4)
        pipeline._get_vision_outputs(changed, "same.png")
        assert encoder.calls == 2

        pipeline._vision_cache_max_size = 2
        for index in range(4):
            pipeline._get_vision_outputs(torch.full((1, 3, 4, 4), float(index + 2)), f"{index}.png")
        assert len(pipeline._vision_cache) == 2

    def test_local_confidence_averages_all_answer_positions(self, monkeypatch):
        class _LocalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_encoder = _FakeVisionEncoder()
                self.generate_kwargs = None

            def generate(self, **kwargs):
                self.generate_kwargs = kwargs
                return torch.tensor([[1, 2]])

            def forward(self, images, input_ids, attention_mask, vision_outputs=None):
                seq = input_ids.shape[1]
                logits = torch.zeros(1, seq, 2)
                logits[:, 1, 0] = 10.0
                logits[:, 2, :] = 0.0
                return {"logits": logits}

        class _ImagePreprocessor:
            def __call__(self, image):
                return torch.zeros(3, 4, 4)

        class _TextPreprocessor:
            def tokenize_question(self, question):
                return {
                    "input_ids": torch.tensor([1, 2]),
                    "attention_mask": torch.ones(2),
                }

            def decode_answer(self, ids):
                return "yes"

        import src.data.preprocessor as preprocess_mod

        monkeypatch.setattr(preprocess_mod, "load_medical_image", lambda path: object())

        model = _LocalModel()
        pipeline = MedVQAPipeline(
            model=model,
            text_preprocessor=_TextPreprocessor(),
            image_preprocessor=_ImagePreprocessor(),
            device="cpu",
            use_mc_dropout=False,
            max_new_tokens=7,
        )
        result = pipeline.predict("img.png", "Is it normal?", generate_heatmap=False)

        expected_pos1 = float(torch.softmax(torch.tensor([10.0, 0.0]), dim=0)[0])
        expected = (expected_pos1 + 0.5) / 2.0
        assert result.answer == "yes"
        assert result.confidence == pytest.approx(expected, rel=1e-4)
        assert 0.5 < result.confidence < expected_pos1
        assert model.generate_kwargs["max_new_tokens"] == 7


# ── Model ───────────────────────────────────────────────────────────────────


class _TinyVision(torch.nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.projection_dim = dim
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, images):
        batch = images.shape[0]
        return {
            "patch_embeddings": torch.ones(batch, 2, self.projection_dim) * self.weight,
            "cls_embedding": torch.ones(batch, self.projection_dim) * self.weight,
        }


class _TinyLM(torch.nn.Module):
    def __init__(self, dim: int = 4, vocab: int = 11):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.proj = torch.nn.Linear(dim, vocab)
        self.gc_calls = []
        self.generate_kwargs = None
        self.is_gradient_checkpointing = False
        self.input_require_grads = False

    def forward(self, inputs_embeds, attention_mask=None, labels=None):
        logits = self.proj(inputs_embeds)
        loss = logits.sum() * 0
        return {"logits": logits, "loss": loss}

    def get_input_embeddings(self):
        return self.embed

    def get_trainable_params(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable_params": trainable, "total_params": total}

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return torch.zeros(kwargs["inputs_embeds"].shape[0], 2, dtype=torch.long)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc_calls.append(("enable", gradient_checkpointing_kwargs))

    def gradient_checkpointing_disable(self):
        self.gc_calls.append(("disable", None))

    def enable_input_require_grads(self):
        self.input_require_grads = True


class _TinyFusion(torch.nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, text_embeddings, visual_tokens, text_mask=None):
        visual = visual_tokens.mean(dim=1, keepdim=True)
        return self.proj(text_embeddings) + visual


class TestMedVQAModel:
    def _build_model(self):
        from src.models.medvqa_model import MedVQAModel

        torch.manual_seed(0)
        vision = _TinyVision()
        lm = _TinyLM()
        fusion = _TinyFusion()
        model = MedVQAModel(vision_encoder=vision, language_model=lm, fusion=fusion)
        return model, vision, lm, fusion

    def test_yesno_head_depends_on_question_tokens(self):
        model, _, _, _ = self._build_model()
        model.eval()
        images = torch.zeros(1, 3, 4, 4)
        mask = torch.ones(1, 3)
        with torch.no_grad():
            out_a = model(
                images=images,
                input_ids=torch.tensor([[1, 2, 3]]),
                attention_mask=mask,
            )
            out_b = model(
                images=images,
                input_ids=torch.tensor([[7, 8, 9]]),
                attention_mask=mask,
            )
        assert not torch.allclose(out_a["yesno_logits"], out_b["yesno_logits"])

    def test_yesno_head_ignores_masked_padding_tokens(self):
        model, _, _, _ = self._build_model()
        model.eval()
        images = torch.zeros(1, 3, 4, 4)
        with torch.no_grad():
            short = model(
                images=images,
                input_ids=torch.tensor([[1, 2, 3]]),
                attention_mask=torch.tensor([[1.0, 1.0, 1.0]]),
            )
            padded = model(
                images=images,
                input_ids=torch.tensor([[1, 2, 3, 9]]),
                attention_mask=torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
            )
        assert torch.allclose(short["yesno_logits"], padded["yesno_logits"], atol=1e-6)

    def test_param_summary_includes_yesno_head(self):
        model, _, lm, fusion = self._build_model()
        stats = model.get_trainable_params()
        yesno_expected = sum(p.numel() for p in model.yesno_head.parameters())
        assert stats["yesno_head_trainable"] == yesno_expected
        fusion_trainable = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
        lm_trainable = lm.get_trainable_params()["trainable_params"]
        assert stats["total_trainable"] == lm_trainable + fusion_trainable + yesno_expected
        assert stats["vision_trainable"] == 0
        assert stats["total_params"] >= stats["total_trainable"]

    def test_gradient_checkpointing_delegates_to_language_model(self):
        model, _, lm, _ = self._build_model()
        model.gradient_checkpointing_enable()
        assert model.is_gradient_checkpointing is True
        assert lm.gc_calls == [("enable", {"use_reentrant": False})]
        assert lm.input_require_grads is True

        # Idempotent while enabled.
        model.gradient_checkpointing_enable()
        assert len(lm.gc_calls) == 1

        model.gradient_checkpointing_disable()
        assert model.is_gradient_checkpointing is False
        assert lm.gc_calls[-1] == ("disable", None)

    def test_generate_only_passes_sampling_args_when_sampling(self):
        model, _, lm, _ = self._build_model()
        images = torch.zeros(1, 3, 4, 4)
        input_ids = torch.tensor([[1, 2]])
        mask = torch.ones(1, 2)
        model.generate(
            images=images,
            input_ids=input_ids,
            attention_mask=mask,
            max_new_tokens=5,
            do_sample=False,
        )
        greedy_kwargs = lm.generate_kwargs
        assert greedy_kwargs["do_sample"] is False
        assert "temperature" not in greedy_kwargs
        assert "top_p" not in greedy_kwargs

        model.generate(
            images=images,
            input_ids=input_ids,
            attention_mask=mask,
            max_new_tokens=5,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        sampling_kwargs = lm.generate_kwargs
        assert sampling_kwargs["do_sample"] is True
        assert sampling_kwargs["temperature"] == pytest.approx(0.7)
        assert sampling_kwargs["top_p"] == pytest.approx(0.9)


# ── API + Evaluator ─────────────────────────────────────────────────────────


@pytest.fixture
def api_client():
    pytest.importorskip("transformers", reason="med-VQA API requires transformers")
    from fastapi.testclient import TestClient

    from api import main as api_main

    return TestClient(api_main.app), api_main


class _StubPipeline:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error
        self._is_api_mode = False
        self.api_llm_client = None
        self.calls = []

    def predict(self, image_path, question, generate_heatmap=False):
        self.calls.append((image_path, question, generate_heatmap))
        if self._error is not None:
            raise self._error
        return self._result


def _png_bytes() -> bytes:
    return b"\x89PNG\r\n\x1a\nfake-bytes"


def test_predict_sanitizes_internal_errors(api_client, monkeypatch):
    client, api_main = api_client
    monkeypatch.setattr(
        api_main, "get_pipeline", lambda: _StubPipeline(error=RuntimeError("secret traceback"))
    )
    response = client.post(
        "/predict",
        data={"question": "Is there a nodule?"},
        files={"file": ("scan.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal inference error"
    assert "secret traceback" not in json.dumps(body)


def test_predict_upload_size_cap_returns_413(api_client, monkeypatch):
    client, api_main = api_client
    monkeypatch.setattr(api_main, "MAX_UPLOAD_BYTES", 4)
    response = client.post(
        "/predict",
        data={"question": "Is there a nodule?"},
        files={"file": ("scan.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 413


def test_predict_response_accepts_null_confidence(api_client, monkeypatch):
    from src.inference.pipeline import PredictionResult

    client, api_main = api_client
    result = PredictionResult(
        answer="No answer confidence",
        confidence=None,
        uncertainty_flag=False,
        latency_ms=1.0,
        predictive_entropy=None,
    )
    monkeypatch.setattr(api_main, "get_pipeline", lambda: _StubPipeline(result=result))
    response = client.post(
        "/predict",
        data={"question": "Is there a nodule?"},
        files={"file": ("scan.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["confidence"] is None


def test_predict_suggest_questions_sanitizes_errors(api_client, monkeypatch):
    client, api_main = api_client

    class _FailingClient:
        def predict(self, image_path, question):
            raise RuntimeError("provider secret")

    pipeline = _StubPipeline()
    pipeline._is_api_mode = True
    pipeline.api_llm_client = _FailingClient()
    monkeypatch.setattr(api_main, "get_pipeline", lambda: pipeline)

    response = client.post(
        "/suggest-questions",
        files={"file": ("scan.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal inference error"


def test_suggest_questions_source_uses_uuid_temp_names(api_client):
    _, api_main = api_client
    source = Path(api_main.__file__).read_text(encoding="utf-8")
    assert 'f"suggest_{uuid.uuid4().hex}{ext}"' in source


def test_metrics_keeps_zero_accuracy_and_skips_bad_files(api_client, tmp_path, monkeypatch):
    client, _ = api_client
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "metrics.json").write_text("{invalid json", encoding="utf-8")
    (experiments / "eval_metrics.json").write_text(
        json.dumps(
            {
                "yesno_accuracy": 0.0,
                "accuracy": 0.9,
                "total_samples": "12",
                "ece": 0.1,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["accuracy"] == 0.0
    assert body["total_samples"] == 12
    assert body["ece"] == pytest.approx(0.1)


def test_heatmap_route_serves_only_safe_files(api_client, tmp_path, monkeypatch):
    from fastapi import HTTPException

    client, api_main = api_client
    root = tmp_path.resolve()
    monkeypatch.setattr(api_main, "_HEATMAP_ROOT", root)
    (root / "heatmap_scan_abc.png").write_bytes(b"png-data")
    (tmp_path / "secret.png").write_bytes(b"secret")

    ok = client.get("/heatmap/scan_abc.png")
    assert ok.status_code == 200
    assert ok.content == b"png-data"

    direct = client.get("/heatmap/heatmap_scan_abc.png")
    assert direct.status_code == 200
    assert direct.content == b"png-data"

    missing = client.get("/heatmap/unknown.png")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Heatmap not found"

    for bad_name in ("../secret.png", "..", "a..b.png", "sub/dir.png", "scan v2.png"):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(api_main.get_heatmap(bad_name))
        assert exc_info.value.status_code == 400

    escaped = root / "heatmap_link.png"
    try:
        escaped.symlink_to(tmp_path / "secret.png")
    except (OSError, NotImplementedError):
        escaped = None
    if escaped is not None:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(api_main.get_heatmap("link.png"))
        assert exc_info.value.status_code == 404


def test_evaluator_compare_formats_missing_metrics_as_na():
    from src.evaluation.evaluator import Evaluator

    evaluator = Evaluator.__new__(Evaluator)
    table = evaluator.compare_with_baselines(
        {"metrics": {"bleu_4": float("nan"), "ece": 0.5}},
        {"baseline": {"metrics": {"bleu_4": None, "ece": 0.25}}},
    )
    lines = table.splitlines()
    bleu_row = next(line for line in lines if line.startswith("bleu_4"))
    ece_row = next(line for line in lines if line.startswith("ece"))
    assert "N/A" in bleu_row
    assert "nan" not in bleu_row.lower()
    assert "0.5000" in ece_row
    assert "0.2500" in ece_row


def test_evaluator_mc_confidence_uses_per_sample_sequence(monkeypatch):
    from src.evaluation.evaluator import Evaluator

    class _Model:
        def eval(self):
            pass

        def generate(self, **kwargs):
            return torch.tensor([[1, 2], [3, 4]])

    evaluator = Evaluator(
        model=_Model(),
        text_preprocessor=SimpleNamespace(decode_answer=lambda ids: "yes"),
        device="cpu",
    )

    captured = {}

    class _FakeMC:
        def __init__(self, model, num_samples=10):
            captured["num_samples"] = num_samples

        def sample(self, images, input_ids, attention_mask, answer_ids=None):
            captured["answer_ids"] = answer_ids
            batch = input_ids.shape[0]
            return {
                "predictions": np.zeros((batch, 2, 2)),
                "logits": np.zeros((batch, 2, 2, 3)),
            }

        def compute_uncertainty(self, predictions, logits):
            return {
                "confidence": 0.9,
                "predictive_entropy": 0.1,
                "mutual_information": 0.05,
                "confidences": np.array([0.25, 0.75]),
                "predictive_entropies": np.array([0.5, 0.2]),
                "mutual_informations": np.array([0.1, 0.05]),
            }

    monkeypatch.setattr("src.models.confidence.MonteCarloDropout", _FakeMC)

    batch = {
        "images": torch.zeros(2, 3, 4, 4),
        "input_ids": torch.tensor([[1, 2], [1, 2]]),
        "attention_mask": torch.ones(2, 2),
        "answers": ["yes", "no"],
        "questions": ["q1", "q2"],
        "is_yesno": [True, False],
    }
    results = evaluator.evaluate_split(
        [batch], split_name="test", use_mc_dropout=True, mc_samples=4
    )

    assert captured["num_samples"] == 4
    assert torch.equal(captured["answer_ids"], torch.tensor([[1, 2], [3, 4]]))
    assert results["predictions"] == ["yes", "yes"]
    assert results["confidences"] == pytest.approx([0.25, 0.75])
    assert results["metrics"]["yesno_accuracy"] == pytest.approx(1.0)
    assert results["metrics"]["ece"] == pytest.approx(0.75)
