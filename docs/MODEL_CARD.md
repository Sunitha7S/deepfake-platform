# Model card

## Current shipped scorer
Deterministic stub (hash of input pixels). It exists so the API, queue,
worker, fusion and evaluation plumbing can be tested end to end. **Its
scores say nothing about authenticity** and `/health` discloses stub
scoring. Do not quote a stub verdict as a result.

## Baseline (training/baseline.py)
Logistic regression on colour/texture statistics. Purpose: a floor that any
neural model must beat, and a CPU-only end-to-end training path. Train it on
labelled folders you have the right to use:

    python -m training.train_baseline --real data/real --fake data/fake

The run writes a report JSON with counts, seed and held-out metrics
(AUC, precision, recall, F1, FPR). No baseline metric is published in this
repository yet, because no licensed corpus has been run through it.
Synthetic-data numbers in the tests prove mechanics only.

## Planned model
Frozen DINOv2-B/14 backbone + linear probe on Haar face crops produced by
the platform's own preprocessing, exported to ONNX and served through
`inference/onnx_backend.py` (weights verified by SHA-256, no stub fallback).
Design, splits, calibration and pre-registered gates:
`docs/AI_MODEL_DEVELOPMENT_PLAN.md`. Dataset and weight licences:
`docs/DATA_AND_WEIGHT_LICENSES.md`. Until that evaluation runs, there is no
accuracy claim to make.

## Limitations
- Haar face detection misses profile/occluded faces; miss rates must be
  reported per class because unequal misses bias evaluation.
- Video is scored on whole frames by the stub; a face-crop model must not
  score video until a video face stage exists.
- Cross-dataset generalisation of deepfake detectors is weak in the
  literature; in-domain numbers alone would be misleading.
- Absence of provenance metadata is treated as no evidence, never as
  evidence of manipulation.
