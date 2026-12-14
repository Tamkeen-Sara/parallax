"""The gait memo: vectors computed once on a GPU are read back by a CPU replay of the same site."""

from __future__ import annotations

import numpy as np

from parallax.modules.reid.gait import GaitMemo, OnnxGait


class _Session:
    def __init__(self):
        self.calls = 0

    def run(self, _outputs, feeds):
        self.calls += 1
        x = next(iter(feeds.values()))
        return [np.array([[float(x.sum()), 1.0, 2.0]], np.float32)]


def _encoder(memo=None):
    g = object.__new__(OnnxGait)
    g.sess, g.seq_len, g.input_name, g.prepare, g.memo, g.name = _Session(), 8, "x", None, memo, "onnx:test@1"
    return g


def _seq(seed: int, n: int = 20):
    rng = np.random.default_rng(seed)
    return [np.concatenate([rng.random((17, 2)) * 100, np.ones((17, 1))], 1).astype(np.float32) for _ in range(n)]


def test_recorded_vectors_are_returned_without_running_the_model(tmp_path):
    path = tmp_path / "gait_memo.npz"
    rec = _encoder(GaitMemo(path, "onnx:test@1", record=True))
    want = [rec.encode(_seq(i), 5.0) for i in range(3)]
    assert rec.sess.calls == 3
    rec.memo.save()

    use = _encoder(GaitMemo(path, "onnx:test@1"))
    got = [use.encode(_seq(i), 5.0) for i in range(3)]
    assert use.sess.calls == 0 and use.memo.stats()["hits"] == 3
    for a, b in zip(want, got):
        np.testing.assert_array_equal(a, b)
    # A sequence the memo has not seen, or the same one at another frame rate, runs the model.
    use.encode(_seq(9), 5.0)
    use.encode(_seq(0), 10.0)
    assert use.sess.calls == 2 and use.memo.stats()["misses"] == 2


def test_a_memo_from_another_model_is_ignored(tmp_path):
    path = tmp_path / "gait_memo.npz"
    rec = _encoder(GaitMemo(path, "onnx:test@1", record=True))
    rec.encode(_seq(0), 5.0)
    rec.memo.save()
    other = GaitMemo(path, "onnx:test@2")
    assert other.vecs == {} and "onnx:test@1" in other.ignored_reason


def test_reading_without_record_adds_nothing(tmp_path):
    use = _encoder(GaitMemo(tmp_path / "none.npz", "onnx:test@1"))
    use.encode(_seq(0), 5.0)
    assert use.memo.vecs == {}
