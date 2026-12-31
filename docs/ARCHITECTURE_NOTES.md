# Architecture notes

Notes on a few design choices in this codebase, mainly so future-me
remembers why things are the way they are.

## Serving through ONNX

The trained model is served through ONNX Runtime
(`inference/onnx_backend.py`) instead of importing PyTorch in the API and
worker processes. The exported graph is a single file that can be hashed,
and CPU inference is fast enough for this workload. The weights file is
checked against a SHA-256 digest at load time, and the backend refuses to
start if the file is missing or does not match. Falling back to the stub
scorer silently would produce verdicts that look real but mean nothing, so
that path deliberately does not exist.

Serving PyTorch directly was the alternative. It pulls in large CUDA
wheels even for CPU-only deployment, starts slower, and loading checkpoints
involves pickle, which I would rather not do with files from disk.

## A simple baseline first

`training/baseline.py` is logistic regression over colour and texture
statistics. It is not expected to detect anything well. Its job is to be a
floor: if a neural model cannot beat it on held-out data, the neural model
has not learned anything useful. It also exercises the full training path
(features, split, fit, held-out metrics) on CPU in seconds, which makes it
handy for checking the evaluation code itself.

## Deployment shape

One Docker image runs both processes — the API and the worker — with
docker-compose wiring them to a shared SQLite queue volume. That matches
how the system actually runs today: single host, no external queue. Redis
and S3 backends exist as skeletons, and production configuration refuses
to start with them until they are finished.

## Things worth remembering

- Thresholds belong on a calibration set, never tuned on the test set.
- Training crops must come from the same preprocessing as serving,
  otherwise the model scores different pixels in production than it saw
  in training.
- A wrong confident verdict on a real person's photo is the expensive
  error, which is why the verdict has an abstain band instead of always
  answering.
- Missing EXIF metadata is not evidence of manipulation; platforms strip
  metadata from almost everything they serve.
- The effective model version combines weights, calibration and gate
  identity, so the model that was evaluated is the model that is served.
