"""Train and evaluate the low-level baseline on labelled image folders.

Usage:
    python -m training.train_baseline --real data/real --fake data/fake \
        --out artifacts/baseline.json --report artifacts/baseline-report.json

Split is stratified and seeded; the report records counts, seed and metrics
so a number in the README can always be traced back to a run. Only use images
you have the right to use; dataset licences are recorded in
docs/DATA_AND_WEIGHT_LICENSES.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.baseline import extract_features, metrics_at_threshold, train

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_folder(folder: Path) -> list[np.ndarray]:
    import cv2  # local import: training-only dependency path

    images = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32))
    return images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--out", default="artifacts/baseline.json")
    parser.add_argument("--report", default="artifacts/baseline-report.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    args = parser.parse_args()

    real = load_folder(Path(args.real))
    fake = load_folder(Path(args.fake))
    if len(real) < 4 or len(fake) < 4:
        raise SystemExit("need at least 4 images per class")
    features = np.stack([extract_features(i) for i in real + fake])
    labels = np.array([0] * len(real) + [1] * len(fake))

    rng = np.random.default_rng(args.seed)
    test_idx: list[int] = []
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        test_idx += idx[: max(1, int(len(idx) * args.test_fraction))].tolist()
    test_mask = np.zeros(len(labels), dtype=bool)
    test_mask[test_idx] = True

    model = train(features[~test_mask], labels[~test_mask], seed=args.seed)
    report = {
        "model": "logistic regression on colour/texture statistics (baseline)",
        "n_real": len(real), "n_fake": len(fake),
        "n_train": int((~test_mask).sum()), "n_test": int(test_mask.sum()),
        "seed": args.seed,
        "test_metrics": metrics_at_threshold(
            model.logits(features[test_mask]), labels[test_mask]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
