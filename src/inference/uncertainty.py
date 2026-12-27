"""Uncertainty estimation utilities for inference.

Extends the confidence module with inference-specific functionality:
- Monte Carlo Dropout inference
- Temperature scaling post-hoc calibration
- Uncertainty-aware answer decoding
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


class MonteCarloDropout:
    """Monte Carlo Dropout for uncertainty-aware inference.

    Runs multiple forward passes with dropout active to estimate
    prediction uncertainty. Higher variance = less certain.

    Limitation: this only re-enables ``nn.Dropout`` modules. Transformers
    using fused attention kernels (FlashAttention-2 / SDPA) or models
    without dropout modules (e.g. some Mistral configs) produce *identical*
    samples, so the mutual information collapses to 0. ``sample()`` warns
    when zero variance is observed so callers do not silently report
    "certain" predictions; entropy-based confidence remains valid.

    Args:
        model: The MedVQA model.
        num_samples: Number of MC samples (default: 20).
    """

    def __init__(self, model: torch.nn.Module, num_samples: int = 20):
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer.")
        self.model = model
        self.num_samples = num_samples

    def _enable_dropout(self) -> int:
        """Enable dropout layers for MC sampling. Returns count enabled."""
        enabled = 0
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.train()
                enabled += 1
        return enabled

    @torch.no_grad()
    def sample(
        self,
        images: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.FloatTensor,
        vision_outputs: dict[str, torch.Tensor] | None = None,
        answer_ids: torch.LongTensor | None = None,
    ) -> dict[str, np.ndarray]:
        """Run MC Dropout sampling.

        Args:
            images: Batch of images (B, 3, H, W).
            input_ids: Tokenized question (B, T).
            attention_mask: Attention mask (B, T).
            vision_outputs: Optional cached vision encoder outputs.
            answer_ids: Optional generated answer tokens (B, L). When given,
                the forward pass scores every generated answer position
                instead of only the first one, producing sequence-level
                uncertainty rather than first-token uncertainty.

        Returns:
            Dict with ``predictions`` and ``logits`` arrays. For question-only
            sampling ``logits`` has shape ``(B, N, vocab)``; when ``answer_ids``
            is supplied it has shape ``(B, N, L, vocab)``.
        """
        if images is None:
            raise ValueError("images are required for MC Dropout sampling.")
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask are required.")

        full_input_ids = input_ids
        full_attention_mask = attention_mask
        prompt_len = input_ids.shape[1]
        if answer_ids is not None:
            if prompt_len < 1:
                raise ValueError("input_ids must contain at least one token.")
            answer_ids = answer_ids.to(device=input_ids.device, dtype=torch.long)
            if answer_ids.ndim == 1:
                answer_ids = answer_ids.unsqueeze(0)
            if answer_ids.shape[0] != input_ids.shape[0]:
                raise ValueError("answer_ids batch size must match input_ids.")
            full_input_ids = torch.cat([input_ids, answer_ids], dim=1)
            full_attention_mask = torch.cat(
                [attention_mask, torch.ones_like(answer_ids)], dim=1
            )

        # Preserve the exact train/eval state of every submodule and restore it
        # afterwards; leaving dropout modules in train mode corrupts later calls.
        module_states = [(module, module.training) for module in self.model.modules()]
        self.model.eval()
        n_dropout = self._enable_dropout()
        if n_dropout == 0:
            import logging

            logging.getLogger(__name__).warning(
                "MonteCarloDropout found no nn.Dropout modules: samples will "
                "be identical and mutual information will be 0. Consider "
                "temperature scaling or entropy-based uncertainty instead."
            )

        all_logits = []
        all_predictions = []
        try:
            for _ in range(self.num_samples):
                outputs = self.model(
                    images=images,
                    input_ids=full_input_ids,
                    attention_mask=full_attention_mask,
                    vision_outputs=vision_outputs,
                )
                logits = outputs["logits"]
                if answer_ids is not None:
                    selected = logits[
                        :, prompt_len - 1 : prompt_len - 1 + answer_ids.shape[1], :
                    ]
                else:
                    selected = logits[:, -1, :]  # (B, vocab_size)
                pred = selected.argmax(dim=-1)
                all_logits.append(selected.detach().cpu().numpy())
                all_predictions.append(pred.detach().cpu().numpy())
        finally:
            for module, training in module_states:
                module.train(training)

        logits_stack = np.stack(all_logits, axis=1)
        # If every sample produced identical logits, dropout was inactive and
        # the epistemic uncertainty estimate carries no information.
        if self.num_samples > 1 and np.all(logits_stack == logits_stack[:, :1, ...]):
            import logging

            logging.getLogger(__name__).warning(
                "MC-Dropout produced identical logits across %d samples; "
                "uncertainty estimates are degenerate (dropout inactive).",
                self.num_samples,
            )

        return {
            "predictions": np.stack(all_predictions, axis=1),
            "logits": logits_stack,
        }

    def compute_uncertainty(
        self,
        predictions: np.ndarray,
        logits: np.ndarray,
        temperature_scaler: Optional["TemperatureScaler"] = None,
    ) -> dict:
        """Compute uncertainty metrics from MC samples.

        Supports both question-only logits ``(B, N, vocab)`` and sequence
        logits ``(B, N, L, vocab)``. The per-sample arrays are returned under
        ``confidences``, ``predictive_entropies`` and ``mutual_informations``;
        the scalar keys refer to the first sample for backwards compatibility.

        Args:
            predictions: MC sample predictions (B, N) or (B, N, L).
            logits: MC sample logits (B, N, vocab) or (B, N, L, vocab).
            temperature_scaler: Optional fitted temperature scaler.

        Returns:
            Dict with confidence, entropy, mutual information, per-sample
            arrays, and mean probabilities.
        """
        from scipy.special import softmax

        logits_arr = np.asarray(logits, dtype=np.float64)
        if logits_arr.ndim not in (3, 4):
            raise ValueError(
                "logits must have shape (batch, samples, vocab) or "
                "(batch, samples, positions, vocab)."
            )
        if not np.isfinite(logits_arr).all():
            raise ValueError("logits contain non-finite values.")
        if logits_arr.shape[0] < 1 or logits_arr.shape[1] < 1:
            raise ValueError("logits must contain at least one batch item and sample.")
        if predictions is not None:
            predictions_arr = np.asarray(predictions)
            if predictions_arr.ndim >= 1 and predictions_arr.shape[0] != logits_arr.shape[0]:
                raise ValueError("predictions batch size must match logits.")

        temperature = 1.0
        if temperature_scaler is not None and getattr(temperature_scaler, "_fitted", False):
            try:
                candidate = float(temperature_scaler.temperature.detach().item())
            except (AttributeError, TypeError, ValueError, RuntimeError):
                candidate = float("nan")
            if np.isfinite(candidate) and candidate > 0.0:
                temperature = candidate
            else:
                import logging

                logging.getLogger(__name__).warning(
                    "Ignoring invalid temperature %.4g; using T=1.0.", candidate
                )

        probs = softmax(logits_arr / temperature, axis=-1)
        eps = 1e-12

        if probs.ndim == 3:
            # (B, N, V)
            mean_probs = probs.mean(axis=1)  # (B, V)
            pos_entropy = -np.sum(mean_probs * np.log(mean_probs + eps), axis=-1)  # (B,)
            expected_entropy = -np.mean(
                np.sum(probs * np.log(probs + eps), axis=-1), axis=1
            )  # (B,)
            confidence_per_sample = np.max(mean_probs, axis=-1)  # (B,)
        else:
            # (B, N, L, V): aggregate confidence/entropy across answer positions.
            mean_probs = probs.mean(axis=1)  # (B, L, V)
            pos_entropy = -np.sum(mean_probs * np.log(mean_probs + eps), axis=-1)  # (B, L)
            expected_entropy = -np.mean(
                np.sum(probs * np.log(probs + eps), axis=-1), axis=1
            )  # (B, L)
            per_position_confidence = np.max(mean_probs, axis=-1)  # (B, L)
            confidence_per_sample = per_position_confidence.mean(axis=-1)
            pos_entropy = pos_entropy.mean(axis=-1)
            expected_entropy = expected_entropy.mean(axis=-1)

        mutual_per_sample = np.maximum(pos_entropy - expected_entropy, 0.0)

        scalar_confidence = float(confidence_per_sample[0])
        scalar_entropy = float(pos_entropy[0])
        scalar_mutual = float(mutual_per_sample[0])
        mean_probs_out = mean_probs[0] if probs.ndim == 3 else mean_probs

        return {
            "confidence": scalar_confidence,
            "predictive_entropy": scalar_entropy,
            "mutual_information": scalar_mutual,
            "confidences": confidence_per_sample,
            "predictive_entropies": pos_entropy,
            "mutual_informations": mutual_per_sample,
            "mean_probs": mean_probs_out,
            "mean_probs_per_sample": mean_probs,
        }


class TemperatureScaler:
    """Temperature scaling for post-hoc confidence calibration.

    Learns a temperature parameter T > 0 that scales logits:
        p = softmax(logits / T)

    T > 1 → more uniform (less confident)
    T < 1 → more peaked (more confident)

    Fitted on the validation set after training.
    """

    def __init__(self):
        self.temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
        self._fitted = False

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling.

        Args:
            logits: Raw logits (B, C).

        Returns:
            Temperature-scaled logits.
        """
        return logits / self.temperature

    def fit(self, val_logits: list[torch.Tensor], val_labels: list[torch.Tensor]):
        """Fit temperature to minimize NLL on validation set.

        Args:
            val_logits: List of validation logit tensors.
            val_labels: List of validation label tensors.

        Returns:
            Self so calls can be chained.
        """
        import torch.optim as optim

        if not val_logits or not val_labels:
            raise ValueError("val_logits and val_labels must not be empty.")
        if len(val_logits) != len(val_labels):
            raise ValueError("val_logits and val_labels must have the same length.")

        all_logits = torch.cat([logit.detach().cpu().float() for logit in val_logits])
        all_labels = torch.cat([label.detach().cpu().long() for label in val_labels])
        if all_logits.shape[0] != all_labels.shape[0]:
            raise ValueError("Number of logits and labels does not match.")
        if all_logits.shape[0] == 0:
            raise ValueError("Validation set must contain at least one example.")

        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=50)
        loss_fn = torch.nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            loss_val = loss_fn(self.forward(all_logits), all_labels)
            loss_val.backward()
            return loss_val

        optimizer.step(closure)
        with torch.no_grad():
            value = float(self.temperature.item())
            if not torch.isfinite(self.temperature).all() or value <= 0.0:
                self.temperature.fill_(1.0)
            else:
                self.temperature.clamp_(min=1e-2, max=1e4)
        self._fitted = True

        print(f"Temperature fitted: T = {self.temperature.item():.4f}")
        return self

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Get calibrated probabilities.

        Args:
            logits: Raw logits.

        Returns:
            Calibrated probabilities.
        """
        temperature = 1.0
        if self._fitted:
            value = float(self.temperature.detach().item())
            if np.isfinite(value) and value > 0.0:
                temperature = value
        return F.softmax(logits / temperature, dim=-1)
