"""FastAPI application for MedVQA.

Provides REST API endpoints for inference, health checks, and metrics.
Supports two modes:
  1. Local mode (default): Uses the full MedVQAModel (vision encoder + Mistral-7B).
     Requires a GPU for Mistral-7B.
  2. API mode (--mode api): Uses a cloud LLM (OpenAI, Anthropic, Gemini, Ollama).
     No GPU needed.

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000              (local mode)
    python api/main.py --mode api                                 (API mode)
"""

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    BatchItemResult,
    BatchPredictResponse,
    HealthResponse,
    MetricsResponse,
    PredictResponse,
    SuggestQuestionsResponse,
)

logger = logging.getLogger(__name__)

# ── CLI argument: inference mode ────────────────────────────────────────────
# None means "use inference.mode from config"; --mode overrides it.
_INFERENCE_MODE = None
for i, arg in enumerate(sys.argv):
    if arg == "--mode" and i + 1 < len(sys.argv):
        _INFERENCE_MODE = sys.argv[i + 1]
    elif arg.startswith("--mode="):
        _INFERENCE_MODE = arg.split("=", 1)[1]


def _configured_mode() -> str:
    """Return the configured inference mode (CLI, then YAML, then default)."""
    if _INFERENCE_MODE:
        return _INFERENCE_MODE
    try:
        from src.utils.config import MedVQAConfig

        config_path = Path("configs/default_config.yaml")
        if config_path.exists():
            return MedVQAConfig.from_yaml(str(config_path)).inference.mode
    except Exception:  # pragma: no cover - config parsing fallback
        logger.warning("Could not read inference.mode from config; defaulting to local")
    return "local"

app = FastAPI(
    title="MedVQA API",
    description="Multimodal Medical Visual Question Answering API",
    version="0.5.0",
)

# CORS for frontend access — explicit origins only (never "*" with credentials).
_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "MEDVQA_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Global pipeline (lazy initialized)
_pipeline = None
_pipeline_init_lock = threading.Lock()
_mode = _INFERENCE_MODE  # "local" or "api"; resolved in get_pipeline

# Server-side image reads are confined to this directory (see predict_get).
_DATA_ROOT = (Path(__file__).resolve().parents[1] / "data")

# Generated heatmaps are served only from this directory.
_HEATMAP_ROOT = (Path("experiments/predictions")).resolve()

# Uploaded image size cap (bytes) — guards against memory/disk exhaustion.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Max images accepted per /predict-batch request.
MAX_BATCH_SIZE = 16

# Max concurrent batch items when inference does not mutate shared model hooks.
MAX_API_BATCH_CONCURRENCY = 4


def _load_config():
    """Load the project config, falling back to dataclass defaults."""
    from src.utils.config import MedVQAConfig

    config_path = Path("configs/default_config.yaml")
    if config_path.exists():
        return MedVQAConfig.from_yaml(str(config_path))
    return MedVQAConfig()


def _resolve_device(config) -> str:
    """Resolve configured inference device to one available at runtime."""
    requested = getattr(config.inference, "device", "cuda") or "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    if requested == "mps" and not getattr(torch.backends, "mps", None):
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return requested


def _normalize_extension(filename: str) -> str:
    """Normalize file extension to handle multi-suffix formats like .nii.gz."""
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(filename).suffix.lower()


def get_pipeline():
    """Lazy initialize the inference pipeline.

    Returns the singleton MedVQAPipeline instance. The mode is taken from the
    ``--mode`` CLI flag when given, otherwise from ``inference.mode`` in the
    YAML config. Initialization is guarded by a lock because endpoints invoke
    this from worker threads.
    """
    global _pipeline, _mode

    if _pipeline is not None:
        return _pipeline

    with _pipeline_init_lock:
        if _pipeline is not None:
            return _pipeline

        from src.data.preprocessor import MedicalImagePreprocessor, TextPreprocessor
        from src.evaluation.gradcam import GradCAM
        from src.inference.pipeline import MedVQAPipeline
        from src.utils.reproducibility import set_seed

        config = _load_config()
        set_seed(config.training.seed)

        mode = _INFERENCE_MODE or config.inference.mode
        if mode not in {"local", "api"}:
            raise ValueError(f"Unsupported inference mode: {mode!r}")
        _mode = mode

        device = _resolve_device(config)
        use_api = mode == "api"

        # Preprocessors (needed in both modes)
        image_preprocessor = MedicalImagePreprocessor(image_size=config.data.image_size)
        text_preprocessor = TextPreprocessor(
            model_name=config.data.tokenizer_name,
            max_question_length=config.data.max_question_length,
            max_answer_length=config.data.max_answer_length,
        )

        if use_api:
            # ── API mode: lightweight, no local Mistral-7B ──
            print(f"[INIT] MedVQA pipeline in API mode on {device}...")

            from src.inference.api_llm import APILLMClient, APILLMConfig

            api_config = APILLMConfig(
                provider=config.api.provider,
                model=config.api.model,
                temperature=config.api.temperature,
                max_tokens=config.api.max_tokens,
                ollama_base_url=config.api.ollama_base_url,
            )
            api_client = APILLMClient(api_config)

            # Grad-CAM requires the full MedVQAModel (not available in API mode)
            # The pipeline gracefully skips heatmap generation when no gradcam is provided

            _pipeline = MedVQAPipeline(
                image_preprocessor=image_preprocessor,
                text_preprocessor=text_preprocessor,
                gradcam=None,
                device=device,
                api_llm_client=api_client,
                use_mc_dropout=config.inference.use_mc_dropout,
                mc_dropout_samples=config.inference.mc_dropout_samples,
                max_new_tokens=config.inference.max_new_tokens,
            )

            print(
                f"[OK] API pipeline ready (provider={config.api.provider}, "
                f"model={config.api.model})"
            )
            return _pipeline

        # ── Local mode: full MedVQAModel (vision encoder + Mistral-7B) ──
        print(f"[INIT] MedVQA pipeline in LOCAL mode on {device}...")

        from src.inference.checkpoint import load_model_checkpoint
        from src.models.fusion import CrossAttentionFusion
        from src.models.language_model import MistralQLoRA
        from src.models.medvqa_model import MedVQAModel
        from src.models.vision_encoder import BioViLTEncoder

        vision_encoder = BioViLTEncoder(
            model_name=config.model.vision_encoder_name,
            fallback_model_name=config.model.vision_encoder_fallback,
            hidden_size=config.model.vision_hidden_size,
            projection_dim=config.model.projection_dim,
            freeze_encoder=True,
        )

        language_model = MistralQLoRA(
            model_name=config.model.lm_model_name,
            load_in_4bit=config.model.load_in_4bit,
            lora_r=config.model.lora_r,
            lora_alpha=config.model.lora_alpha,
            lora_dropout=config.model.lora_dropout,
            lora_target_modules=list(config.model.lora_target_modules),
            gradient_checkpointing=False,
        )

        fusion = CrossAttentionFusion(
            d_model=config.model.projection_dim,
            n_heads=config.model.fusion_num_heads,
            dropout=0.0,
            use_residual=config.model.fusion_use_residual,
        )

        medvqa_model = MedVQAModel(
            vision_encoder=vision_encoder,
            language_model=language_model,
            fusion=fusion,
            freeze_vision=True,
            num_beams=config.model.num_beams,
            do_sample=config.model.do_sample,
            temperature=config.model.temperature,
            top_p=config.model.top_p,
            repetition_penalty=config.model.repetition_penalty,
            max_new_tokens=config.inference.max_new_tokens,
        )

        # Load checkpoint if available (safe weights_only path, supports
        # directories produced by Trainer.save_model / save_pretrained).
        checkpoint_path = config.inference.checkpoint_path
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[LOAD] Loading checkpoint from {checkpoint_path}")
            try:
                load_model_checkpoint(
                    medvqa_model, checkpoint_path, device="cpu", strict=False
                )
            except Exception as exc:
                logger.exception("Failed to load checkpoint %s", checkpoint_path)
                raise RuntimeError("Failed to load model checkpoint") from exc
            print("[OK] Checkpoint loaded")
        elif checkpoint_path:
            logger.warning("Checkpoint not found at %s; using base weights", checkpoint_path)

        medvqa_model.to(device)
        medvqa_model.eval()

        gradcam = GradCAM(model=medvqa_model, image_size=config.data.image_size)

        _pipeline = MedVQAPipeline(
            model=medvqa_model,
            text_preprocessor=text_preprocessor,
            image_preprocessor=image_preprocessor,
            gradcam=gradcam,
            device=device,
            cache_vision=config.inference.cache_vision_outputs,
            uncertainty_threshold=config.inference.uncertainty_threshold,
            temperature_scaler_path=(
                config.inference.temperature_scaler_path
                if config.inference.temperature_scaling
                else None
            ),
            use_mc_dropout=config.inference.use_mc_dropout,
            mc_dropout_samples=config.inference.mc_dropout_samples,
            max_new_tokens=config.inference.max_new_tokens,
            temperature_scaling=config.inference.temperature_scaling,
        )

        print("[OK] Pipeline ready!")
        return _pipeline


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    vram_gb = None
    if torch.cuda.is_available():
        vram_gb = torch.cuda.memory_allocated() / 1e9

    mode = _mode or _configured_mode()
    mode_str = "API" if mode == "api" else "LOCAL"
    model_name = f"MedVQA ({mode_str} mode)"

    return HealthResponse(
        status="ok",
        model=model_name,
        vram_gb=vram_gb,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


async def _predict_single_image(
    file: UploadFile,
    question: str,
    conversation: str,
    patient_context: str,
    roi: str,
) -> PredictResponse:
    """Run the full inference pipeline for one uploaded image.

    Shared by ``/predict`` and ``/predict-batch`` so both routes use identical
    validation, prompt construction, and follow-up generation. ``question`` is
    a plain string here (the routes handle multipart parsing) and
    ``conversation``/``patient_context``/``roi`` are the raw JSON form strings.

    Raises:
        HTTPException: 400 for invalid input, 413 when the upload is too large.
    """
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required")

    # Validate file type
    allowed_types = {".jpg", ".jpeg", ".png", ".dcm", ".nii", ".nii.gz"}
    ext = _normalize_extension(file.filename)
    if ext not in allowed_types:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: {ext}. Allowed: {allowed_types}"
        )

    # Parse conversation history
    try:
        conv_history = json.loads(conversation) if conversation.strip() else []
        if not isinstance(conv_history, list):
            conv_history = []
    except (json.JSONDecodeError, TypeError):
        conv_history = []

    # Parse patient context
    try:
        pctx = (
            json.loads(patient_context)
            if patient_context.strip() and patient_context != "{}"
            else {}
        )
        if not isinstance(pctx, dict):
            pctx = {}
    except (json.JSONDecodeError, TypeError):
        pctx = {}

    # Parse ROI
    try:
        roi_region = json.loads(roi) if roi.strip() else None
        if not isinstance(roi_region, dict):
            roi_region = None
    except (json.JSONDecodeError, TypeError):
        roi_region = None

    # Save uploaded file temporarily
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    # Unique name per request: a timestamp alone collides when several uploads
    # land in the same second (e.g. concurrent /predict-batch items).
    temp_path = temp_dir / f"upload_{uuid.uuid4().hex}{ext}"

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {MAX_UPLOAD_BYTES} byte limit",
            )
        with open(temp_path, "wb") as f:
            f.write(content)

        pipeline = await asyncio.to_thread(get_pipeline)

        # Build enhanced prompt
        context_parts = []

        # Patient context prefix
        if pctx:
            ctx_lines = ["Patient context:"]
            for key, label in [
                ("age", "Age"),
                ("sex", "Sex"),
                ("history", "History"),
                ("symptoms", "Symptoms"),
            ]:
                val = pctx.get(key, "")
                if val:
                    ctx_lines.append(f"  {label}: {val}")
            if len(ctx_lines) > 1:
                context_parts.append("\n".join(ctx_lines))

        # ROI annotation
        if roi_region:
            rx, ry, rw, rh = (
                roi_region.get("x", 0),
                roi_region.get("y", 0),
                roi_region.get("w", 1),
                roi_region.get("h", 1),
            )
            context_parts.append(
                f"The user has drawn a region of interest covering approximately ({rx * 100:.0f}%, {ry * 100:.0f}%) to ({(rx + rw) * 100:.0f}%, {(ry + rh) * 100:.0f}%) of the image. Focus your analysis on this region."
            )

        # Conversation history
        if conv_history:
            context_parts.append("Conversation history:")
            for turn in conv_history[-6:]:
                q = turn.get("question", "")
                a = turn.get("answer", "")
                if q:
                    context_parts.append(f"  Q: {q}")
                if a:
                    context_parts.append(f"  A: {a}")

        context_parts.append(f"New question: {question}")
        enhanced_question = "\n".join(context_parts)

        # Run blocking inference off the event loop so concurrent requests and
        # health checks stay responsive.
        result = await asyncio.to_thread(
            pipeline.predict,
            image_path=str(temp_path),
            question=enhanced_question,
            generate_heatmap=True,
        )

        # Generate follow-up suggestions if in API mode
        follow_ups: list[str] = []
        if pipeline._is_api_mode and pipeline.api_llm_client is not None:
            try:
                fu_prompt = (
                    f"Based on the medical image and this conversation:\n"
                    f"Latest question: {question}\n"
                    f"Latest answer: {result.answer}\n\n"
                    f"Suggest 3-4 follow-up questions a radiologist might ask next. "
                    f"Return ONLY a JSON array of strings."
                )
                fu_raw = await asyncio.to_thread(
                    pipeline.api_llm_client.predict,
                    image_path=str(temp_path),
                    question=fu_prompt,
                )
                fu_match = re.search(r"\[.*?\]", fu_raw, re.DOTALL)
                if fu_match:
                    try:
                        follow_ups = json.loads(fu_match.group(0))
                        if not isinstance(follow_ups, list):
                            follow_ups = []
                    except json.JSONDecodeError:
                        follow_ups = []
                follow_ups = [
                    str(qq) for qq in follow_ups if isinstance(qq, str) and len(str(qq)) > 5
                ][:4]
            except Exception:
                follow_ups = []

        # Build response
        response = PredictResponse(
            answer=result.answer,
            confidence=result.confidence,
            uncertainty_flag=result.uncertainty_flag,
            heatmap_path=result.heatmap_path,
            latency_ms=result.latency_ms,
            predictive_entropy=result.predictive_entropy,
            follow_up_questions=follow_ups,
        )

    except HTTPException:
        raise
    except Exception:
        # Log details server-side; never leak exception text to clients.
        logger.exception("Prediction failed for uploaded image")
        raise HTTPException(status_code=500, detail="Internal inference error")
    finally:
        # Clean up temp file
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove temporary upload %s", temp_path)

    return response


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    question: str = Form(""),
    conversation: str = Form("[]"),
    patient_context: str = Form("{}"),
    roi: str = Form(""),
):
    """Predict answer for a medical image and clinical question.

    Accepts a multipart upload with an image file, a question string,
    optional conversation history (JSON array of previous Q&A pairs),
    optional patient context (JSON with age, sex, history, symptoms),
    and optional ROI region (JSON with x, y, w, h normalized 0-1).
    """
    return await _predict_single_image(file, question, conversation, patient_context, roi)


@app.post("/predict-batch", response_model=BatchPredictResponse)
async def predict_batch(
    files: list[UploadFile] = File(..., description="One or more medical images"),
    question: str = Form("", description="Question applied to every image"),
    questions: str = Form(
        "", description="Optional JSON array overriding the question per image, in order"
    ),
    conversation: str = Form("[]"),
    patient_context: str = Form("{}"),
    roi: str = Form(""),
):
    """Answer the same clinical question across several images in one request.

    Useful for triaging a study or a folder of images without paying the
    per-request round trip. Each image is processed independently; a failure in
    one item is reported in that item's ``detail`` field instead of failing the
    whole request, so a single bad file cannot discard the remaining results.

    ``questions`` optionally supplies a per-image question as a JSON array of
    strings matched to ``files`` by position; entries that are missing or empty
    fall back to the shared ``question`` field.
    """
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_BATCH_SIZE} images per batch request (got {len(files)})",
        )

    per_item_questions: list[str] = []
    if questions.strip():
        try:
            parsed = json.loads(questions)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="questions must be a JSON array of strings")
        if not isinstance(parsed, list):
            raise HTTPException(status_code=400, detail="questions must be a JSON array of strings")
        per_item_questions = [str(q) for q in parsed]

    if not question.strip() and not any(q.strip() for q in per_item_questions):
        raise HTTPException(status_code=400, detail="Question is required")

    # API-mode inference can safely run concurrently (bounded); local mode
    # shares a single model and Grad-CAM hooks, so it stays serialized.
    pipeline = await asyncio.to_thread(get_pipeline)
    if getattr(pipeline, "_is_api_mode", False):
        max_concurrency = min(MAX_API_BATCH_CONCURRENCY, len(files))
    else:
        max_concurrency = 1
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _process_item(index: int, item: UploadFile) -> BatchItemResult:
        filename = item.filename or f"image_{index}"
        item_question = question
        if index < len(per_item_questions) and per_item_questions[index].strip():
            item_question = per_item_questions[index]

        async with semaphore:
            try:
                result = await _predict_single_image(
                    item, item_question, conversation, patient_context, roi
                )
                return BatchItemResult(filename=filename, status="ok", result=result)
            except HTTPException as exc:
                return BatchItemResult(
                    filename=filename, status="error", detail=str(exc.detail)
                )
            except Exception:
                logger.exception("Batch item failed for %s", filename)
                return BatchItemResult(
                    filename=filename,
                    status="error",
                    detail="Internal inference error",
                )

    results = list(
        await asyncio.gather(
            *(_process_item(index, item) for index, item in enumerate(files))
        )
    )

    succeeded = sum(1 for r in results if r.status == "ok")
    return BatchPredictResponse(
        count=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        results=results,
    )


@app.post("/suggest-questions", response_model=SuggestQuestionsResponse)
async def suggest_questions(file: UploadFile = File(...)):
    """Generate suggested clinical questions for a medical image.

    Uses the LLM to propose 4-6 relevant questions based on the image content.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required")

    # Validate file type
    allowed_types = {".jpg", ".jpeg", ".png", ".dcm", ".nii", ".nii.gz"}
    ext = _normalize_extension(file.filename)
    if ext not in allowed_types:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: {ext}. Allowed: {allowed_types}"
        )

    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    # Unique temp name avoids same-second collisions between concurrent uploads.
    temp_path = temp_dir / f"suggest_{uuid.uuid4().hex}{ext}"

    default_questions = [
        "What abnormalities are visible in this image?",
        "Is the anatomy normal?",
        "Are there any signs of pathology?",
        "Describe the key findings.",
    ]

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {MAX_UPLOAD_BYTES} byte limit",
            )
        with open(temp_path, "wb") as f:
            f.write(content)

        pipeline = await asyncio.to_thread(get_pipeline)

        if pipeline._is_api_mode and pipeline.api_llm_client is not None:
            # Use the LLM to generate image-specific questions
            prompt = (
                "You are a medical imaging expert. Look at this medical image and "
                "suggest 4 to 6 relevant clinical questions that a radiologist "
                "might ask about it. Return ONLY a JSON array of strings, each "
                "string being one clinical question. Do not include any other text."
            )
            raw = await asyncio.to_thread(
                pipeline.api_llm_client.predict,
                image_path=str(temp_path),
                question=prompt,
            )
            questions = []
            # Parse the JSON array from the response
            match = re.search(r"\[.*?\]", raw, re.DOTALL)
            if match:
                try:
                    parsed_questions = json.loads(match.group(0))
                except json.JSONDecodeError:
                    parsed_questions = []
                if isinstance(parsed_questions, list):
                    questions = [
                        str(qq).strip()
                        for qq in parsed_questions
                        if isinstance(qq, str) and len(qq.strip()) > 5
                    ][:6]
            else:
                # Fallback: split by newlines
                lines = [
                    ln.strip().strip("\"'1234567890. )(").strip()
                    for ln in raw.split("\n")
                    if ln.strip()
                ]
                questions = [ln for ln in lines if len(ln) > 10][:6]

            if not questions:
                questions = list(default_questions)
        else:
            # Local mode fallback
            questions = list(default_questions)

    except HTTPException:
        raise
    except Exception:
        logger.exception("Suggest-questions failed for uploaded image")
        raise HTTPException(status_code=500, detail="Internal inference error")
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove temporary upload %s", temp_path)

    return SuggestQuestionsResponse(questions=questions)


@app.get("/predict/")
async def predict_get(image_path: str = "", question: str = ""):
    """Predict on a server-side image path, restricted to the project data/ tree."""
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question is required")
    if not image_path:
        raise HTTPException(status_code=400, detail="Valid image path is required")
    candidate = Path(image_path).resolve()
    if not candidate.is_relative_to(_DATA_ROOT) or not candidate.is_file():
        raise HTTPException(
            status_code=400,
            detail="image_path must be an existing file under the project data/ directory",
        )
    resolved_image_path = str(candidate)

    try:
        pipeline = await asyncio.to_thread(get_pipeline)
        result = await asyncio.to_thread(
            pipeline.predict,
            image_path=resolved_image_path,
            question=question,
            generate_heatmap=True,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Prediction failed for %s", resolved_image_path)
        raise HTTPException(status_code=500, detail="Internal inference error")

    return PredictResponse(
        answer=result.answer,
        confidence=result.confidence,
        uncertainty_flag=result.uncertainty_flag,
        heatmap_path=result.heatmap_path,
        latency_ms=result.latency_ms,
        predictive_entropy=result.predictive_entropy,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get cached evaluation metrics."""
    candidates = [
        Path("experiments/metrics.json"),
        Path("experiments/eval_metrics.json"),
        Path("experiments/medvqa_run/metrics.json"),
    ]

    for path in candidates:
        if not path.exists():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                logger.warning("Ignoring metrics file %s: expected a JSON object", path)
                continue

            accuracy = payload.get("yesno_accuracy")
            if accuracy is None:
                accuracy = payload.get("accuracy")
            raw_total = payload.get("total_samples", 0)
            try:
                total_samples = int(raw_total or 0)
            except (TypeError, ValueError):
                total_samples = 0

            return MetricsResponse(
                accuracy=accuracy,
                bleu_4=payload.get("bleu_4"),
                rouge_l_f1=payload.get("rouge_l_f1"),
                ece=payload.get("ece"),
                brier_score=payload.get("brier_score"),
                total_samples=total_samples,
            )
        except Exception as exc:
            logger.warning("Could not read metrics from %s: %s", path, exc)
            continue

    return MetricsResponse(total_samples=0)


@app.get("/heatmap/{image_name}")
async def get_heatmap(image_name: str):
    """Serve a generated heatmap image from the predictions directory."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", image_name) or ".." in image_name:
        raise HTTPException(status_code=400, detail="Invalid heatmap name")
    filename = image_name if image_name.startswith("heatmap_") else f"heatmap_{image_name}"
    if not filename.endswith(".png"):
        filename = f"{filename}.png"
    base = _HEATMAP_ROOT
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(str(target), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    mode = "api" if _mode == "api" else "local"
    print(f"[INIT] Starting MedVQA API in {mode.upper()} mode")
    print("[INIT]   python api/main.py --mode api   (API mode)")
    print("[INIT]   python api/main.py --mode local (local model mode)")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
