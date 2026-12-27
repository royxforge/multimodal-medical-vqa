"""Safe checkpoint loading helpers for MedVQA inference.

Checkpoints can be a single file or a directory produced by
``Trainer.save_model`` / ``save_pretrained`` (which may contain either a
safetensors file or a ``pytorch_model.bin`` state dict). Loading untrusted
pickles with ``weights_only=False`` can execute arbitrary code, so all
``torch.load`` calls in this module use ``weights_only=True`` and only map
location tensors are loaded.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

# Candidate filenames inside a checkpoint directory, in preference order.
_CHECKPOINT_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.pt",
    "checkpoint.pt",
)


def resolve_checkpoint_file(checkpoint_path: str | Path) -> Path:
    """Resolve a checkpoint file from a path or checkpoint directory.

    Args:
        checkpoint_path: File or directory containing a saved model state.

    Returns:
        Existing checkpoint file path.

    Raises:
        FileNotFoundError: If the path does not exist or a directory contains
            no recognised checkpoint file.
    """
    path = Path(checkpoint_path)
    if path.is_file():
        return path
    if path.is_dir():
        for name in _CHECKPOINT_FILENAMES:
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No checkpoint file found in {path} (looked for {', '.join(_CHECKPOINT_FILENAMES)})"
        )
    raise FileNotFoundError(f"Checkpoint path does not exist: {path}")


def _extract_state_dict(payload: Any) -> Mapping[str, Any]:
    """Extract a state dict mapping from common checkpoint wrappers."""
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = payload.get(key)
            if isinstance(nested, Mapping) and nested:
                payload = nested
                break
        if not payload or not all(isinstance(value, torch.Tensor) for value in payload.values()):
            raise ValueError("Checkpoint does not contain a tensor state dict")
        return payload
    raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def load_checkpoint_state_dict(checkpoint_path: str | Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """Load a state dict safely from a file or checkpoint directory.

    Args:
        checkpoint_path: Checkpoint file or directory.

    Returns:
        Tuple of (resolved file path, state dict).
    """
    file_path = resolve_checkpoint_file(checkpoint_path)
    if file_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError(
                "safetensors is required to load .safetensors checkpoints"
            ) from exc
        state_dict = load_file(str(file_path), device="cpu")
    else:
        # weights_only=True restricts unpickling to tensors/primitives and
        # prevents arbitrary code execution from malicious checkpoint files.
        state_dict = torch.load(file_path, map_location="cpu", weights_only=True)
    return file_path, dict(_extract_state_dict(state_dict))


def load_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> Path:
    """Load a checkpoint into ``model`` with strict key validation.

    Args:
        model: Model whose state dict should be populated.
        checkpoint_path: Checkpoint file or directory.
        device: Device to map tensors onto before loading.
        strict: Whether keys must match exactly (default: True).

    Returns:
        Resolved checkpoint file path.

    Raises:
        FileNotFoundError: If no checkpoint exists at ``checkpoint_path``.
        RuntimeError: If strict loading reports missing/unexpected keys.
    """
    file_path, state_dict = load_checkpoint_state_dict(checkpoint_path)
    if str(device) != "cpu":
        state_dict = {key: value.to(device) for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=strict)
    return file_path
