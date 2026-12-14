"""CLIP-ReID stage one (Phase A C1): learned prompts per identity, and a two-stage smoke run on CPU."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("open_clip")
pytest.importorskip("onnxruntime")

from parallax.pipelines.training import run_training  # noqa: E402
from parallax.pipelines.training.reid.model import load_clip  # noqa: E402
from parallax.pipelines.training.reid.prompt import PromptLearner, TextTower, class_text_features, supcon  # noqa: E402

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "training" / "reid_smoke.yaml"


def test_the_prompt_puts_each_identitys_vectors_in_the_x_positions():
    clip = load_clip("tiny-clip-test")
    learner = PromptLearner(clip, num_classes=5, n_ctx=4)
    prompts, tokens = learner(torch.tensor([3, 1]))
    assert prompts.shape == (2, 77, 32) and tokens.shape == (2, 77)
    # Start token plus "A photo of a" is five positions; the four learned vectors follow.
    assert torch.equal(prompts[0, 5:9], learner.ctx[3]) and torch.equal(prompts[1, 5:9], learner.ctx[1])
    assert torch.equal(prompts[0, :5], prompts[1, :5]) and torch.equal(prompts[0, 9:], prompts[1, 9:])
    feats = TextTower(clip)(prompts, tokens)
    assert feats.shape == (2, 32)


def test_supcon_is_lower_when_features_match_their_labels():
    y = torch.tensor([0, 0, 1, 1])
    a = torch.tensor([[5.0, 0], [5.0, 0], [0, 5.0], [0, 5.0]])
    good, bad = supcon(a, a, y, y), supcon(a, a.flip(0), y, y)
    assert float(good) < float(bad)


def test_stage_one_learns_text_features_that_tell_identities_apart():
    torch.manual_seed(0)
    clip = load_clip("tiny-clip-test")
    text = TextTower(clip)
    learner = PromptLearner(clip, num_classes=3, n_ctx=4)
    img = torch.nn.functional.one_hot(torch.tensor([0, 1, 2] * 4), 32).float() * 4
    y = torch.tensor([0, 1, 2] * 4)
    opt = torch.optim.Adam(learner.parameters(), lr=0.05)
    first = None
    for _ in range(60):
        t = text(*learner(y))
        loss = supcon(img, t, y, y) + supcon(t, img, y, y)
        first = float(loss.detach()) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first * 0.7
    tf = class_text_features(learner, text, 3, "cpu")
    assert tf.shape == (3, 32) and (tf @ img[:3].T).argmax(1).tolist() == [0, 1, 2]


def test_a_two_stage_smoke_run_writes_a_bundle_with_its_stage_one_record(tmp_path):
    over = {"output_dir": str(tmp_path), "backbone": "tiny-clip-test", "embedding_dim": 32, "prompt_stage": True, "epochs": 2, "stage1_epochs": 2}
    result = run_training(SMOKE, over)
    s1 = result.training["stage_one"]
    assert s1["epochs"] == 2 and s1["steps"] > 0 and s1["ctx_tokens"] == 4 and s1["final_loss"] == s1["final_loss"]
    assert Path(result.bundle_path).exists() and result.metrics["synthetic"]["rank1"] >= 0.0


def test_prompt_stage_needs_a_clip_backbone():
    with pytest.raises(Exception, match="CLIP backbone"):
        run_training(SMOKE, {"prompt_stage": True})
