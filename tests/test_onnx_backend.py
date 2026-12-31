"""Tests for the ONNX backend seam, using a fake session (no weights file)."""

import numpy as np
import pytest

from inference.onnx_backend import OnnxBackend, WeightsError, normalise


class _Input:
    name = "input"


class FakeSession:
    def __init__(self, output):
        self.output = output
        self.seen = None

    def get_inputs(self):
        return [_Input()]

    def run(self, _outputs, feeds):
        self.seen = feeds["input"]
        return [self.output]


def test_normalise_shape_and_range():
    batch = np.full((2, 8, 8, 3), 255.0, dtype=np.float32)
    x = normalise(batch)
    assert x.shape == (2, 3, 8, 8)
    assert np.allclose(x[0, 0], (1 - 0.485) / 0.229, atol=1e-5)


def test_single_logit_output():
    backend = OnnxBackend("unused.onnx", session=FakeSession(np.array([[1.5], [-2.0]])))
    out = backend.score(np.zeros((2, 4, 4, 3), dtype=np.float32))
    assert out["B"].tolist() == [1.5, -2.0]


def test_two_class_output_is_logit_difference():
    backend = OnnxBackend("unused.onnx", session=FakeSession(np.array([[1.0, 3.0]])))
    out = backend.score(np.zeros((1, 4, 4, 3), dtype=np.float32))
    assert out["B"].tolist() == [2.0]


def test_missing_weights_refuse_to_start(tmp_path):
    with pytest.raises(WeightsError):
        OnnxBackend(tmp_path / "nope.onnx")


def test_hash_mismatch_refuses(tmp_path):
    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"not a real model")
    with pytest.raises(WeightsError):
        OnnxBackend(weights, expected_sha256="0" * 64)
