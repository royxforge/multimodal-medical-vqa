"""Comprehensive evaluation metrics for MedVQA.

Implements all standard VQA metrics plus confidence calibration metrics:

Closed-ended:
- Accuracy (yes/no binary classification)

Open-ended:
- BLEU-1/4 (n-gram overlap)
- ROUGE-L (longest common subsequence)
- BERTScore (semantic similarity using BERT embeddings)

Calibration:
- Expected Calibration Error (ECE) with 15 bins
- Brier Score (mean squared error between confidence and correctness)
- OOD Detection AUROC
"""


import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import auc, roc_curve


def _validate_pair_lengths(first: list, second: list, first_name: str, second_name: str) -> None:
    if len(first) != len(second):
        raise ValueError(
            f"{first_name} and {second_name} must have the same length "
            f"(got {len(first)} and {len(second)})."
        )


def _normalize_yesno(text: str) -> str:
    text = text.strip().lower().rstrip(".!?")
    if text in ["yes", "yeah", "yep", "y"]:
        return "yes"
    if text in ["no", "nope", "n"]:
        return "no"
    return text


def compute_closed_ended_accuracy(
    predictions: list[str], references: list[str]
) -> dict[str, float]:
    """Compute accuracy for yes/no questions.

    Args:
        predictions: List of predicted answers.
        references: List of ground-truth answers.

    Returns:
        Dict with 'accuracy' key.
    """
    _validate_pair_lengths(predictions, references, "predictions", "references")

    preds_norm = [_normalize_yesno(p) for p in predictions]
    refs_norm = [_normalize_yesno(r) for r in references]

    correct = sum(1 for p, r in zip(preds_norm, refs_norm) if p == r)
    accuracy = correct / len(predictions) if predictions else 0.0

    return {"accuracy": accuracy, "correct": correct, "total": len(predictions)}


def compute_bleu(predictions: list[str], references: list[str], max_n: int = 4) -> dict[str, float]:
    """Compute BLEU scores up to n-gram order.

    Args:
        predictions: List of predicted answers.
        references: List of reference answers.
        max_n: Maximum n-gram order (default: 4).

    Returns:
        Dict with BLEU-1 through BLEU-4 scores.
    """
    if not isinstance(max_n, int) or isinstance(max_n, bool) or max_n < 1:
        raise ValueError("max_n must be a positive integer.")
    _validate_pair_lengths(predictions, references, "predictions", "references")

    if not predictions:
        return {f"bleu_{n}": 0.0 for n in range(1, max_n + 1)}

    # Tokenize
    pred_tokens = [p.lower().split() for p in predictions]
    ref_tokens = [[r.lower().split()] for r in references]

    smoothing = SmoothingFunction().method1

    scores = {}
    for n in range(1, max_n + 1):
        weights = tuple(1.0 / n if i < n else 0.0 for i in range(4))
        try:
            score = corpus_bleu(
                ref_tokens, pred_tokens, weights=weights, smoothing_function=smoothing
            )
        except (ValueError, ZeroDivisionError):
            score = 0.0
        scores[f"bleu_{n}"] = float(score)

    return scores


def compute_rouge_l(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute ROUGE-L scores.

    Uses the rouge-score library for longest common subsequence matching.

    Args:
        predictions: List of predicted answers.
        references: List of reference answers.

    Returns:
        Dict with 'rouge_l_precision', 'rouge_l_recall', 'rouge_l_f1'.
    """
    _validate_pair_lengths(predictions, references, "predictions", "references")
    if not predictions:
        return {"rouge_l_precision": 0.0, "rouge_l_recall": 0.0, "rouge_l_f1": 0.0}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    scores = {"rouge_l_precision": [], "rouge_l_recall": [], "rouge_l_f1": []}

    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        scores["rouge_l_precision"].append(result["rougeL"].precision)
        scores["rouge_l_recall"].append(result["rougeL"].recall)
        scores["rouge_l_f1"].append(result["rougeL"].fmeasure)

    return {
        "rouge_l_precision": float(np.mean(scores["rouge_l_precision"])),
        "rouge_l_recall": float(np.mean(scores["rouge_l_recall"])),
        "rouge_l_f1": float(np.mean(scores["rouge_l_f1"])),
    }


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "distilbert-base-uncased",
    lang: str = "en",
) -> dict[str, float]:
    """Compute BERTScore for semantic similarity.

    Args:
        predictions: List of predicted answers.
        references: List of reference answers.
        model_type: BERT model for embeddings.
        lang: Language code.

    Returns:
        Dict with 'bertscore_precision', 'bertscore_recall', 'bertscore_f1'.
    """
    _validate_pair_lengths(predictions, references, "predictions", "references")
    fallback = {
        "bertscore_precision": 0.0,
        "bertscore_recall": 0.0,
        "bertscore_f1": 0.0,
    }
    if not predictions:
        return fallback
    try:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            predictions, references, model_type=model_type, lang=lang, verbose=False
        )

        return {
            "bertscore_precision": float(P.mean().item()),
            "bertscore_recall": float(R.mean().item()),
            "bertscore_f1": float(F1.mean().item()),
        }
    except ImportError:
        print("bert-score not installed. Skipping BERTScore computation.")
        return fallback


def _validate_calibration_inputs(
    confidences: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    confidences_arr = np.asarray(confidences, dtype=np.float64)
    correct_arr = np.asarray(correct, dtype=np.float64)
    if confidences_arr.ndim != 1 or correct_arr.ndim != 1:
        raise ValueError("confidences and correct must be 1-D arrays.")
    if confidences_arr.shape != correct_arr.shape:
        raise ValueError(
            "confidences and correct must have the same shape "
            f"(got {confidences_arr.shape} and {correct_arr.shape})."
        )
    if not np.isfinite(confidences_arr).all():
        raise ValueError("confidences contain non-finite values.")
    if not np.isfinite(correct_arr).all():
        raise ValueError("correct contains non-finite values.")
    if confidences_arr.size and (
        (confidences_arr < 0.0).any() or (confidences_arr > 1.0).any()
    ):
        raise ValueError("confidences must be within [0, 1].")
    return confidences_arr, correct_arr


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Compute Expected Calibration Error (ECE).

    ECE measures the alignment between predicted confidence and actual accuracy.
    Lower is better. Well-calibrated models have ECE ≈ 0.

    Args:
        confidences: Predicted confidence scores (N,).
        correct: Binary correctness indicators (N,).
        n_bins: Number of bins for calibration (default: 15).

    Returns:
        Dict with 'ece', 'max_calibration_error', and per-bin stats.
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    confidences_arr, correct_arr = _validate_calibration_inputs(confidences, correct)

    if confidences_arr.size == 0:
        return {
            "ece": 0.0,
            "max_calibration_error": 0.0,
            "n_bins": n_bins,
            "bin_stats": [],
        }

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    max_mce = 0.0
    bin_stats = []

    for index, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        # First bin is closed on both ends so confidence == 0.0 is counted;
        # remaining bins are half-open on the left to avoid double counting.
        if index == 0:
            in_bin = (confidences_arr >= bin_lower) & (confidences_arr <= bin_upper)
        else:
            in_bin = (confidences_arr > bin_lower) & (confidences_arr <= bin_upper)
        prop_in_bin = float(np.mean(in_bin))

        if prop_in_bin > 0:
            avg_confidence = float(np.mean(confidences_arr[in_bin]))
            avg_accuracy = float(np.mean(correct_arr[in_bin]))
            calibration_error = abs(avg_accuracy - avg_confidence)
            ece += calibration_error * prop_in_bin
            max_mce = max(max_mce, calibration_error)

            bin_stats.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "accuracy": avg_accuracy,
                "confidence": avg_confidence,
                "count": int(np.sum(in_bin)),
            })

    return {
        "ece": float(ece),
        "max_calibration_error": float(max_mce),
        "n_bins": n_bins,
        "bin_stats": bin_stats,
    }


def compute_brier_score(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Compute Brier score (mean squared error) for confidence quality.

    Brier = (1/N) * sum((confidence - correctness)^2)

    Lower is better. Range: [0, 1].

    Args:
        confidences: Predicted confidence scores (N,).
        correct: Binary correctness indicators (N,).

    Returns:
        Brier score.
    """
    confidences_arr, correct_arr = _validate_calibration_inputs(confidences, correct)
    if confidences_arr.size == 0:
        return 0.0
    return float(np.mean((confidences_arr - correct_arr) ** 2))


def compute_ood_detection_auroc(id_confidences: np.ndarray, ood_confidences: np.ndarray) -> float:
    """Compute AUROC for out-of-distribution detection.

    Uses confidence scores to distinguish in-distribution (ID) from
    out-of-distribution (OOD) samples. Higher AUROC = better OOD detection.

    Args:
        id_confidences: Confidence scores on in-distribution data.
        ood_confidences: Confidence scores on out-of-distribution data.

    Returns:
        AUROC score.
    """
    id_scores = np.asarray(id_confidences, dtype=np.float64).ravel()
    ood_scores = np.asarray(ood_confidences, dtype=np.float64).ravel()
    if id_scores.size == 0 or ood_scores.size == 0:
        raise ValueError("Both id_confidences and ood_confidences must be non-empty.")
    if not np.isfinite(id_scores).all() or not np.isfinite(ood_scores).all():
        raise ValueError("Confidence arrays contain non-finite values.")

    # Create labels: 1 for ID, 0 for OOD
    labels = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    scores = np.concatenate([id_scores, ood_scores])

    # Constant scores carry no ranking information; AUROC is chance (0.5).
    if np.all(scores == scores[0]):
        return 0.5

    # Compute ROC
    fpr, tpr, _ = roc_curve(labels, scores)
    auroc = float(auc(fpr, tpr))
    if not np.isfinite(auroc):
        return 0.5
    return float(min(max(auroc, 0.0), 1.0))


def compute_all_metrics(
    predictions: list[str],
    references: list[str],
    confidences: np.ndarray | None = None,
    is_yesno: list[bool] | None = None,
    ood_confidences: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all evaluation metrics.

    This is the main entry point for evaluation, returning a structured
    dict matching the paper table format.

    Args:
        predictions: List of model predictions.
        references: List of ground-truth answers.
        confidences: Optional confidence scores for calibration metrics.
        is_yesno: Optional boolean mask for yes/no questions.
        ood_confidences: Optional OOD confidence scores for AUROC.

    Returns:
        Dict with all computed metrics.
    """
    _validate_pair_lengths(predictions, references, "predictions", "references")
    if is_yesno is not None:
        _validate_pair_lengths(predictions, is_yesno, "predictions", "is_yesno")

    metrics = {}

    # BLEU scores
    bleu_scores = compute_bleu(predictions, references)
    metrics.update(bleu_scores)

    # ROUGE-L
    rouge_scores = compute_rouge_l(predictions, references)
    metrics.update(rouge_scores)

    # BERTScore
    bertscore = compute_bertscore(predictions, references)
    metrics.update(bertscore)

    # Closed-ended accuracy (if yes/no mask provided and contains any True)
    if is_yesno is not None and any(bool(y) for y in is_yesno):
        yesno_preds = [p for p, y in zip(predictions, is_yesno) if y]
        yesno_refs = [r for r, y in zip(references, is_yesno) if y]
        acc = compute_closed_ended_accuracy(yesno_preds, yesno_refs)
        metrics["yesno_accuracy"] = acc["accuracy"]

    # Calibration metrics (if confidences provided)
    if confidences is not None:
        confidences_arr = np.asarray(confidences, dtype=np.float64)
        if confidences_arr.ndim != 1:
            raise ValueError("confidences must be a 1-D array.")
        if confidences_arr.size and confidences_arr.size != len(predictions):
            raise ValueError(
                "confidences length must match predictions "
                f"(got {confidences_arr.size} and {len(predictions)})."
            )

        # Drop non-finite entries for calibration metrics rather than
        # producing NaN metrics or crashing the whole evaluation.
        valid_mask = np.isfinite(confidences_arr)
        if len(predictions) == confidences_arr.size:
            valid_predictions = [p for p, keep in zip(predictions, valid_mask) if keep]
            valid_references = [r for r, keep in zip(references, valid_mask) if keep]
            valid_confidences = confidences_arr[valid_mask]
        else:
            valid_predictions, valid_references = [], []
            valid_confidences = confidences_arr[valid_mask]

        if valid_confidences.size > 0:
            correct = np.array(
                [
                    1
                    if p.strip().lower().rstrip(".!?") == r.strip().lower().rstrip(".!?")
                    else 0
                    for p, r in zip(valid_predictions, valid_references)
                ]
            )
            in_range = (valid_confidences >= 0.0) & (valid_confidences <= 1.0)
            if not in_range.all():
                raise ValueError("confidences must be within [0, 1].")

            # ECE
            ece_result = compute_ece(valid_confidences, correct)
            metrics["ece"] = ece_result["ece"]
            metrics["max_calibration_error"] = ece_result["max_calibration_error"]

            # Brier score
            metrics["brier_score"] = compute_brier_score(valid_confidences, correct)

            # OOD AUROC
            if ood_confidences is not None:
                ood_arr = np.asarray(ood_confidences, dtype=np.float64).ravel()
                ood_arr = ood_arr[np.isfinite(ood_arr)]
                if ood_arr.size > 0:
                    metrics["ood_auroc"] = compute_ood_detection_auroc(
                        valid_confidences, ood_arr
                    )

    return metrics
