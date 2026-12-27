"""End-to-end inference pipeline for MedVQA.

Supports two modes:
  - **Local** (default): Uses the local MedVQAModel (vision encoder + Mistral-7B).
    Requires a GPU for Mistral-7B (15GB+ VRAM).
  - **API**: Uses a cloud LLM (OpenAI, Anthropic, Gemini, Ollama) instead of
    the local model. The vision encoder still runs locally for Grad-CAM.
    No GPU needed.
"""

import hashlib
import logging
import math
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class PredictionResult:
    """Structured output from the inference pipeline.

    Attributes:
        answer: Generated natural language answer.
        confidence: Calibrated confidence score in [0, 1].
        uncertainty_flag: True if model is not confident (< 0.3 threshold).
        heatmap_path: Path to saved Grad-CAM overlay (if generated).
        latency_ms: Inference time in milliseconds.
        predictive_entropy: Entropy of the predictive distribution.
        question: Original question text.
    """

    answer: str
    confidence: float | None
    uncertainty_flag: bool
    heatmap_path: str | None = None
    latency_ms: float = 0.0
    predictive_entropy: float | None = None
    question: str = ""


class MedVQAPipeline:
    """End-to-end inference pipeline for medical VQA.

    Supports two modes:
      - **Local** (default): Uses the local MedVQAModel (vision encoder + Mistral-7B).
        Requires a GPU for Mistral-7B (15GB+ VRAM).
      - **API**: Uses a cloud LLM (OpenAI, Anthropic, Gemini, Ollama) instead of
        the local model. The vision encoder still runs locally for Grad-CAM.
        No GPU needed.

    The mode is determined by whether ``api_llm_client`` is passed.

    Handles the complete inference workflow: image loading -> preprocessing ->
    tokenization -> model inference -> confidence estimation -> Grad-CAM -> output.

    Args:
        model: MedVQAModel instance (not needed in API mode).
        text_preprocessor: TextPreprocessor instance.
        image_preprocessor: MedicalImagePreprocessor instance.
        gradcam: Optional GradCAM instance for heatmap generation.
        device: Device to run inference on.
        cache_vision: Whether to cache vision encoder outputs per image.
        uncertainty_threshold: Confidence below this flags uncertainty.
        temperature_scaler_path: Path to saved temperature scaler.
        api_llm_client: If provided, use this API client instead of the local model.
    """

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        text_preprocessor: object | None = None,
        image_preprocessor: object | None = None,
        gradcam: object | None = None,
        device: str = "cuda",
        cache_vision: bool = True,
        uncertainty_threshold: float = 0.3,
        temperature_scaler_path: str | None = None,
        api_llm_client: object | None = None,
        use_mc_dropout: bool = True,
        mc_dropout_samples: int = 20,
        max_new_tokens: int = 64,
        temperature_scaling: bool = True,
    ):
        if (
            not isinstance(mc_dropout_samples, int)
            or isinstance(mc_dropout_samples, bool)
            or mc_dropout_samples < 1
        ):
            raise ValueError("mc_dropout_samples must be a positive integer.")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        self.model = model
        self.text_preprocessor = text_preprocessor
        self.image_preprocessor = image_preprocessor
        self.gradcam = gradcam
        self.device = device
        self.cache_vision = cache_vision
        self.uncertainty_threshold = uncertainty_threshold
        self.api_llm_client = api_llm_client
        self.use_mc_dropout = bool(use_mc_dropout)
        self.mc_dropout_samples = mc_dropout_samples
        self.max_new_tokens = max_new_tokens
        self.temperature_scaling = bool(temperature_scaling)
        self._is_api_mode = api_llm_client is not None

        # Bounded vision cache keyed by path + content hash so repeated calls
        # on the same file reuse features while changed files never go stale.
        self._vision_cache: OrderedDict[tuple, dict[str, torch.Tensor]] = OrderedDict()
        self._vision_cache_max_size = 128

        self.temperature_scaler = None
        if temperature_scaler_path and self.temperature_scaling and not self._is_api_mode:
            scaler_path = Path(temperature_scaler_path)
            if scaler_path.exists():
                from .uncertainty import TemperatureScaler

                try:
                    # weights_only prevents unpickling arbitrary objects.
                    state = torch.load(scaler_path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "Could not safely load temperature scaler from %s: %s",
                        scaler_path,
                        exc,
                    )
                    state = None

                if state is not None:
                    if isinstance(state, dict) and "temperature" in state:
                        raw = state["temperature"]
                    else:
                        raw = state
                    try:
                        value = (
                            float(raw.item())
                            if torch.is_tensor(raw)
                            else float(raw)
                        ) if not isinstance(raw, dict) else None
                    except (TypeError, ValueError):
                        value = None

                    if value is not None and math.isfinite(value) and value > 0.0:
                        scaler = TemperatureScaler()
                        scaler.temperature = torch.nn.Parameter(torch.tensor(value))
                        scaler._fitted = True
                        self.temperature_scaler = scaler
                    else:
                        logging.getLogger(__name__).warning(
                            "Ignoring invalid temperature scaler value from %s", scaler_path
                        )

        if model is not None:
            self.model.eval()

    def _get_vision_outputs(
        self, image_tensor: torch.Tensor, image_path: str
    ) -> dict[str, torch.Tensor]:
        """Get or compute cached vision encoder outputs for an image.

        The cache key includes a content fingerprint so overwriting a file at
        the same path cannot reuse stale visual features. Tensors are detached
        and the cache is bounded to avoid retaining computation graphs or
        growing without limit.
        """
        cache_key = None
        if self.cache_vision:
            fingerprint = hashlib.blake2b(
                image_tensor.detach().to("cpu", dtype=torch.float32).numpy().tobytes(),
                digest_size=16,
            ).hexdigest()
            cache_key = (str(image_path), tuple(image_tensor.shape), fingerprint)
            if cache_key in self._vision_cache:
                self._vision_cache.move_to_end(cache_key)
                return self._vision_cache[cache_key]

        with torch.no_grad():
            outputs = self.model.vision_encoder(image_tensor)
            detached = {
                "patch_embeddings": outputs["patch_embeddings"].detach(),
                "cls_embedding": outputs["cls_embedding"].detach(),
            }

        if cache_key is None:
            return detached

        self._vision_cache[cache_key] = detached
        while len(self._vision_cache) > self._vision_cache_max_size:
            self._vision_cache.popitem(last=False)
        return detached

    # ── Local model inference ────────────────────────────────────────────────

    def _temperature(self) -> float:
        """Return a valid fitted temperature (default 1.0)."""
        scaler = self.temperature_scaler
        if scaler is not None and getattr(scaler, "_fitted", False):
            try:
                value = float(scaler.temperature.detach().item())
            except (AttributeError, TypeError, ValueError, RuntimeError):
                return 1.0
            if math.isfinite(value) and value > 0.0:
                return value
        return 1.0

    def _predict_local(
        self,
        image_path: str,
        image_tensor: torch.Tensor,
        question: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_mc_dropout: bool,
        max_new_tokens: int | None = None,
    ) -> PredictionResult:
        """Run inference using the local MedVQAModel (vision encoder + Mistral-7B)."""
        start_time = time.time()
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        vision_outputs = self._get_vision_outputs(image_tensor, image_path)

        with torch.no_grad():
            generated_ids = self.model.generate(
                images=image_tensor,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                vision_outputs=vision_outputs,
            )

        if generated_ids.dim() == 1:
            generated_ids = generated_ids.unsqueeze(0)
        answer = self.text_preprocessor.decode_answer(generated_ids[0])
        answer_ids = generated_ids if generated_ids.shape[1] > 0 else None

        # Confidence estimation over every generated answer position rather
        # than only the first token.
        predictive_entropy: float | None
        if use_mc_dropout:
            from .uncertainty import MonteCarloDropout

            mc_dropout = MonteCarloDropout(
                self.model, num_samples=self.mc_dropout_samples
            )
            mc_samples = mc_dropout.sample(
                image_tensor,
                input_ids,
                attention_mask,
                vision_outputs=vision_outputs,
                answer_ids=answer_ids,
            )
            uncertainty = mc_dropout.compute_uncertainty(
                mc_samples["predictions"],
                mc_samples["logits"],
                temperature_scaler=self.temperature_scaler,
            )
            confidence = float(uncertainty["confidence"])
            predictive_entropy = float(uncertainty["predictive_entropy"])
        else:
            with torch.no_grad():
                if answer_ids is not None:
                    prompt_len = input_ids.shape[1]
                    full_input_ids = torch.cat([input_ids, answer_ids], dim=1)
                    full_mask = torch.cat(
                        [attention_mask, torch.ones_like(answer_ids)], dim=1
                    )
                    outputs = self.model(
                        images=image_tensor,
                        input_ids=full_input_ids,
                        attention_mask=full_mask,
                        vision_outputs=vision_outputs,
                    )
                    selected_logits = outputs["logits"][
                        :, prompt_len - 1 : prompt_len - 1 + answer_ids.shape[1], :
                    ]
                else:
                    outputs = self.model(
                        images=image_tensor,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        vision_outputs=vision_outputs,
                    )
                    selected_logits = outputs["logits"][:, -1:, :]

                scaled_logits = selected_logits / self._temperature()
                probs = torch.softmax(scaled_logits, dim=-1)
                confidence = float(probs.max(dim=-1).values.mean().item())
                predictive_entropy = float(
                    (-(probs * torch.log(probs + 1e-10)).sum(dim=-1)).mean().item()
                )

        confidence = min(max(confidence, 0.0), 1.0)
        uncertainty_flag = confidence < self.uncertainty_threshold
        latency_ms = (time.time() - start_time) * 1000

        return PredictionResult(
            answer=answer,
            confidence=confidence,
            uncertainty_flag=uncertainty_flag,
            latency_ms=latency_ms,
            predictive_entropy=predictive_entropy,
            question=question,
        )

    # ── API-based inference ──────────────────────────────────────────────────

    def _predict_api(self, image_path: str, question: str) -> PredictionResult:
        """Run inference using the API LLM client (no local model needed)."""
        start_time = time.time()

        answer = self.api_llm_client.predict(image_path=image_path, question=question)

        latency_ms = (time.time() - start_time) * 1000

        return PredictionResult(
            answer=answer,
            # Cloud LLM responses do not expose calibrated token probabilities,
            # so no fabricated confidence score is reported.
            confidence=None,
            uncertainty_flag=False,
            latency_ms=latency_ms,
            predictive_entropy=None,
            question=question,
        )

    # ── Public predict API ───────────────────────────────────────────────────

    def predict(
        self,
        image_path: str,
        question: str,
        generate_heatmap: bool = True,
        use_mc_dropout: bool | None = None,
        save_heatmap: bool = True,
        output_dir: str = "experiments/predictions",
        max_new_tokens: int | None = None,
    ) -> PredictionResult:
        """Run full inference on an image-question pair.

        Automatically selects the inference path based on whether ``api_llm_client``
        was provided at construction time.

        Args:
            image_path: Path to the medical image file.
            question: Clinical question string.
            generate_heatmap: Whether to generate Grad-CAM heatmap.
            use_mc_dropout: Whether to use MC Dropout for confidence (local mode
                only). Defaults to the pipeline's configured ``use_mc_dropout``.
            save_heatmap: Whether to save the heatmap to disk.
            output_dir: Directory to save heatmap overlays.
            max_new_tokens: Override maximum generated tokens.

        Returns:
            PredictionResult with answer, confidence, and heatmap.
        """
        start_time = time.time()
        if use_mc_dropout is None:
            use_mc_dropout = self.use_mc_dropout
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer.")

        # ── API mode: skip local model, send image+question to cloud LLM ──
        if self._is_api_mode:
            result = self._predict_api(image_path, question)

            # Grad-CAM is skipped in API mode because the GradCAM hooks expect
            # the full MedVQAModel (vision encoder + language model) for the
            # forward pass. In API mode, only the vision encoder is loaded.
            # Set generate_heatmap=False explicitly to avoid confusion.
            if generate_heatmap:
                print(
                    "[WARN] Grad-CAM is not available in API mode. "
                    "Switch to local mode for heatmap generation."
                )

            result.heatmap_path = None
            result.uncertainty_flag = False
            return result

        # ── Local mode: use the full MedVQA model ──
        from src.data.preprocessor import load_medical_image

        image = load_medical_image(image_path)
        image_tensor = self.image_preprocessor(image).unsqueeze(0).to(self.device)

        # Tokenize question
        question_enc = self.text_preprocessor.tokenize_question(question)
        input_ids = question_enc["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = question_enc["attention_mask"].unsqueeze(0).to(self.device)

        # Run local inference
        result = self._predict_local(
            image_path,
            image_tensor,
            question,
            input_ids,
            attention_mask,
            use_mc_dropout,
            max_new_tokens=max_new_tokens,
        )

        # Generate Grad-CAM heatmap
        heatmap_path = None
        if generate_heatmap and self.gradcam is not None:
            try:
                heatmap_np = self.gradcam.compute_heatmap(image_tensor, input_ids, attention_mask)
                if save_heatmap:
                    Path(output_dir).mkdir(parents=True, exist_ok=True)
                    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(image_path).stem)[:64]
                    safe_stem = safe_stem or "image"
                    # Unique filename avoids collisions for concurrent requests
                    # or repeated predictions on the same source image.
                    output_name = f"heatmap_{safe_stem}_{uuid.uuid4().hex[:12]}.png"
                    heatmap_path = str(Path(output_dir) / output_name)
                    overlay = self.gradcam.overlay_on_image(image, heatmap_np)
                    overlay.save(heatmap_path)
            except Exception as e:
                print(f"[WARN] Grad-CAM generation failed: {e}")

        result.heatmap_path = heatmap_path
        result.latency_ms = (time.time() - start_time) * 1000
        return result

    @torch.no_grad()
    def predict_batch(self, items: list, generate_heatmap: bool = False) -> list:
        """Run inference on multiple image-question pairs efficiently.

        Args:
            items: List of dicts with 'image_path' and 'question'.
            generate_heatmap: Whether to generate Grad-CAM for each.

        Returns:
            List of PredictionResult objects.
        """
        results = []
        for item in items:
            result = self.predict(
                image_path=item["image_path"],
                question=item["question"],
                generate_heatmap=generate_heatmap,
            )
            results.append(result)

        return results
