"""Low-level baseline: logistic regression on colour/texture statistics.

Why this exists: every deepfake result needs a floor to beat. If a neural
model cannot beat logistic regression on simple image statistics, the neural
model has learned nothing useful. This baseline is also the first end-to-end
training path in the repo that runs on CPU with no dataset download: point it
at two folders of images (real/ and fake/) that you have the right to use.

It is a baseline, not a detector to deploy. Colour and compression statistics
do not generalise across generators, and the model card says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def extract_features(image: np.ndarray) -> np.ndarray:
    """(H,W,3) float 0-255 RGB -> fixed-length feature vector."""
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected (H, W, 3), got {image.shape}")
    x = image.astype(np.float64) / 255.0
    grey = x.mean(axis=2)
    feats: list[float] = []
    for channel in range(3):
        c = x[:, :, channel]
        feats += [c.mean(), c.std(), np.percentile(c, 10), np.percentile(c, 90)]
    # Texture: gradient magnitude statistics (manipulation often smooths skin).
    gx = np.abs(np.diff(grey, axis=1))
    gy = np.abs(np.diff(grey, axis=0))
    feats += [gx.mean(), gx.std(), gy.mean(), gy.std()]
    # High-frequency energy via Laplacian-style second difference.
    lap = np.abs(grey[:, :-2] - 2 * grey[:, 1:-1] + grey[:, 2:])
    feats += [lap.mean(), lap.std()]
    # Colour-channel correlation (synthetic faces often differ here).
    r, g, b = x[:, :, 0].ravel(), x[:, :, 1].ravel(), x[:, :, 2].ravel()
    for a, bb in ((r, g), (r, b), (g, b)):
        feats.append(float(np.corrcoef(a, bb)[0, 1]) if a.std() and bb.std() else 0.0)
    return np.array(feats, dtype=np.float64)


@dataclass
class LogisticBaseline:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray

    def logits(self, features: np.ndarray) -> np.ndarray:
        z = (features - self.mean) / self.std
        return z @ self.weights + self.bias

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "weights": self.weights.tolist(), "bias": self.bias,
            "mean": self.mean.tolist(), "std": self.std.tolist(),
        }))

    @classmethod
    def load(cls, path: str | Path) -> "LogisticBaseline":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["weights"]), float(d["bias"]),
                   np.array(d["mean"]), np.array(d["std"]))


def train(features: np.ndarray, labels: np.ndarray, *, l2: float = 1.0,
          lr: float = 0.1, epochs: int = 500, seed: int = 0) -> LogisticBaseline:
    """Deterministic full-batch gradient descent. Same data, same weights."""
    rng = np.random.default_rng(seed)
    mean, std = features.mean(axis=0), features.std(axis=0) + 1e-9
    z = (features - mean) / std
    w = rng.normal(0, 0.01, size=features.shape[1])
    bias = 0.0
    y = labels.astype(np.float64)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(z @ w + bias)))
        grad_w = z.T @ (p - y) / len(y) + l2 * w / len(y)
        grad_b = float((p - y).mean())
        w -= lr * grad_w
        bias -= lr * grad_b
    return LogisticBaseline(w, bias, mean, std)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC with tie handling (Mann-Whitney form)."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUC needs both classes")
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    sorted_scores = np.concatenate([neg, pos])[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_pos = ranks[len(neg):].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics_at_threshold(scores: np.ndarray, labels: np.ndarray,
                         threshold: float = 0.0) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"auc": auc(scores, labels), "precision": precision, "recall": recall,
            "f1": f1, "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "accuracy": (tp + tn) / len(labels)}
