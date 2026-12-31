"""ONNX inference backend.

This is the serving seam for a real trained model. It deliberately does not
fall back to the stub: if the weights file is missing or its SHA-256 does not
match the value recorded for the deployment, construction fails loudly.
Serving hash-derived scores while reporting a model version would be worse
than refusing to start.

Input contract (same as every other backend): ``(N, H, W, 3)`` float32 RGB
in 0-255, as produced by the preprocessing pipeline. Normalisation happens
here, inside the backend, so training and serving cannot disagree about it:
the exported graph receives ImageNet-normalised NCHW tensors and returns one
logit per image.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class WeightsError(RuntimeError):
    """Weights are missing, unreadable, or do not match their recorded hash."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise(batch: np.ndarray) -> np.ndarray:
    """(N,H,W,3) float32 0-255 RGB -> (N,3,H,W) ImageNet-normalised."""
    if batch.ndim != 4 or batch.shape[-1] != 3:
        raise ValueError(f"expected (N, H, W, 3), got {batch.shape}")
    x = batch.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)


class OnnxBackend:
    """Scores a batch with an exported ONNX graph; returns branch logits.

    ``branch`` is the key the logits are returned under (the platform's
    ``BranchId`` in production, a plain string in tests). ``expected_sha256``
    is optional only for local experiments; deployments should always set it.
    """

    def __init__(
        self,
        weights_path: str | Path,
        *,
        branch: Any = "B",
        expected_sha256: str | None = None,
        session: Any | None = None,
    ) -> None:
        path = Path(weights_path)
        if session is None:
            if not path.is_file():
                raise WeightsError(f"weights file not found: {path}")
            if expected_sha256 is not None:
                actual = sha256_file(path)
                if actual != expected_sha256.lower():
                    raise WeightsError(
                        f"weights hash mismatch for {path}: "
                        f"expected {expected_sha256.lower()}, got {actual}"
                    )
            try:
                import onnxruntime as ort
            except ImportError as exc:  # pragma: no cover
                raise WeightsError(
                    "onnxruntime is not installed; install the 'onnx' extra"
                ) from exc
            session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
        self._session = session
        self._branch = branch
        self._input_name = session.get_inputs()[0].name

    def score(self, batch: np.ndarray) -> dict[Any, np.ndarray]:
        x = normalise(batch)
        outputs = self._session.run(None, {self._input_name: x})
        logits = np.asarray(outputs[0], dtype=np.float64).reshape(batch.shape[0], -1)
        # Accept (N,1) single-logit graphs and (N,2) two-class graphs.
        if logits.shape[1] == 1:
            result = logits[:, 0]
        elif logits.shape[1] == 2:
            result = logits[:, 1] - logits[:, 0]
        else:
            raise WeightsError(f"unexpected model output shape {logits.shape}")
        if not np.all(np.isfinite(result)):
            raise WeightsError("model produced non-finite logits")
        return {self._branch: result}

    def close(self) -> None:
        self._session = None
