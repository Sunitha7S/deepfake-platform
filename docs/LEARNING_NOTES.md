# Learning notes — defending this project in an interview

## What was wrong before
The platform was a serving harness with a hash stub for scoring, no Docker,
no frontend, and no training path. A recruiter's first question — "where is
the model?" — had no good answer.

## What this branch adds, and why
1. **ONNX backend** (`inference/onnx_backend.py`). Serving a trained model
   through ONNX Runtime means the API/worker never import PyTorch, the graph
   is a single verifiable artefact, and CPU deployment is realistic.
   Weights are checked by SHA-256 and missing weights fail at startup —
   silently falling back to stub scores would be dishonest.
   Alternative considered: serve PyTorch directly. Rejected: multi-GB CUDA
   wheels, slower cold start, pickle-loading risk with checkpoints.
2. **Low-level baseline** (`training/baseline.py`). Logistic regression on
   colour/texture statistics. Every neural result needs a floor; if a deep
   model cannot beat this, it learned nothing. It also gives a CPU training
   loop (features → split → fit → held-out metrics) that runs today.
3. **Docker + compose.** German adverts list Docker/MLOps basics for
   Werkstudent roles. One image, two processes (API, worker), shared
   SQLite queue volume — matching how the system actually runs.
4. **Minimal frontend.** One static page driving the real upload → analyse
   → poll → result flow, so a demo does not need terminal commands.

## Concepts to learn properly
- Logistic regression: loss, gradient descent, L2 regularisation, why
  feature standardisation matters (`training/baseline.py` is small enough
  to read fully).
- ROC-AUC vs precision/recall/F1; why threshold choice belongs on a
  calibration set, never on the test set.
- Train/serve skew: training crops must come from the same preprocessing
  as serving, or the model scores different pixels in production.
- ONNX export and parity checking; ImageNet normalisation.
- Why frozen-backbone probing (DINOv2 + linear probe) is a sensible first
  model: cheap, deterministic, strong generalisation evidence.

## Likely interview questions
- "Your detector's AUC on an unseen dataset?" → Not measured yet; dataset
  access is licence-gated, gates are pre-registered in the model plan.
  Never invent a number.
- "Why abstain instead of always answering?" → A wrong confident verdict
  on a real person's photo is the expensive error; three-state verdicts
  with a calibrated band price that in.
- "Why is missing EXIF not evidence?" → Platforms strip metadata from
  almost everything; learning "no metadata = fake" is a corpus shortcut.
- "How do you know the served model is the evaluated model?" → Effective
  version composes weights/calibration/gate identity; weights file is
  SHA-256 verified at load.
- "What breaks first at scale?" → SQLite queue/storage are single-host;
  Redis/S3 backends are skeletons and production config refuses them.
