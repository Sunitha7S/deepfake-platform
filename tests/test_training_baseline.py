"""Baseline training mechanics, on synthetic images.

Synthetic data proves the pipeline runs and is deterministic. It says
nothing about deepfake-detection quality, and no metric here belongs in a
README.
"""

import numpy as np

import sys
from pathlib import Path as _P
sys.path.insert(0,str(_P(__file__).resolve().parent.parent))

from training.baseline import auc, extract_features, metrics_at_threshold, train


def _images(n, smooth, seed):
    rng = np.random.default_rng(seed)
    imgs = rng.normal(128, 30, size=(n, 32, 32, 3))
    if smooth:  # blur-like: average neighbours, killing high frequencies
        imgs = (imgs + np.roll(imgs, 1, axis=1) + np.roll(imgs, 1, axis=2)) / 3
    return np.clip(imgs, 0, 255)


def test_feature_vector_is_fixed_length():
    assert extract_features(_images(1, False, 0)[0]).shape == (21,)


def test_training_is_deterministic():
    real, fake = _images(40, False, 1), _images(40, True, 2)
    feats = np.stack([extract_features(i) for i in list(real) + list(fake)])
    labels = np.array([0] * 40 + [1] * 40)
    a, b = train(feats, labels), train(feats, labels)
    assert np.allclose(a.weights, b.weights) and a.bias == b.bias


def test_baseline_separates_synthetic_classes():
    real, fake = _images(60, False, 3), _images(60, True, 4)
    feats = np.stack([extract_features(i) for i in list(real) + list(fake)])
    labels = np.array([0] * 60 + [1] * 60)
    train_idx = list(range(40)) + list(range(60, 100))
    test_idx = list(range(40, 60)) + list(range(100, 120))
    model = train(feats[train_idx], labels[train_idx])
    metrics = metrics_at_threshold(model.logits(feats[test_idx]), labels[test_idx])
    assert metrics["auc"] > 0.9


def test_auc_ties():
    assert auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


def _run() -> int:
    tests = sorted(
        (n, o) for n, o in globals().items() if n.startswith("test_") and callable(o)
    )
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append(name)
            print(f"  FAIL  {name}\n        {type(exc).__name__}: {str(exc)[:300]}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run())
