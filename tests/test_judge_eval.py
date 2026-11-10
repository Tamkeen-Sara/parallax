"""The judge protocol (plan Task 1.8): measure on public data, and refuse auto accept that fails."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from parallax.cli.annotate_cmd import annotate_app
from parallax.pipelines.annotation.backends import RecordedBackend
from parallax.pipelines.annotation.engine import run_task
from parallax.pipelines.annotation.judge_eval import JudgeEvalError, evaluate_judge
from parallax.pipelines.annotation.spec import load_spec
from tests.test_annotation_engine import make_ctx, pair_record

ROOT = Path(__file__).resolve().parents[1]


def pairs_with_gold(n: int, start: int = 0):
    """Half the proposals are wrong: high similarity on different people, low on the same person."""
    recs, gold = [], {}
    for i in range(start, start + n):
        right = i % 2 == 0
        same = i % 4 < 2
        sim = (0.95 if same else 0.2) if right else (0.2 if same else 0.95)
        r = pair_record(i, sim)
        recs.append(r)
        gold[r["record_id"]] = "same" if same else "different"
    return recs, gold


def model_judge_spec(tmp_path: Path) -> Path:
    raw = yaml.safe_load((ROOT / "configs/annotation/tasks/identity_pair.yaml").read_text())
    raw["name"] = "identity_pair_judged"
    raw["judge"]["model"] = {"backend": "recorded"}
    p = tmp_path / "identity_pair_judged.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_rule_judge_fails_its_threshold_and_auto_accept_is_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = load_spec(ROOT / "configs/annotation/tasks/identity_pair.yaml")
    recs, gold = pairs_with_gold(40)
    run_task(ctx, spec, recs)
    r = evaluate_judge(ctx, spec, gold, "synthetic-pairs")
    assert r["false_accept_rate"] == 1.0 and r["auto_accept_allowed"] is False
    assert "above the threshold" in r["reason"] and r["by_confidence"]
    more, _ = pairs_with_gold(10, start=100)
    assert run_task(ctx, spec, more)["counts"]["auto_accepted"] == 0


def test_measured_good_judge_allows_auto_accept(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = load_spec(model_judge_spec(tmp_path))
    recs, gold = pairs_with_gold(40)
    # A judge that accepts exactly the right proposals, as a well measured model judge would.
    answers = {}
    for r in recs:
        proposed = "same" if r["pair"]["similarity"] >= spec.proposer.params["accept"] else "different"
        answers[("identity_pair_judged", r["record_id"], "judge")] = {
            "verdict": "accept" if proposed == gold[r["record_id"]] else "reject", "reason": "test", "confidence": 0.9}
    run_task(ctx, spec, recs, backends={"judge": RecordedBackend(answers)})
    res = evaluate_judge(ctx, spec, gold, "synthetic-pairs")
    assert res["false_accept_rate"] == 0.0 and res["agreement"] == 1.0 and res["auto_accept_allowed"]
    new, new_gold = pairs_with_gold(8, start=200)
    new_answers = {("identity_pair_judged", r["record_id"], "judge"): {"verdict": "accept", "reason": "", "confidence": 0.9}
                   for r in new if r["pair"]["similarity"] > 0.5 and new_gold[r["record_id"]] == "same"}
    for r in new:
        new_answers.setdefault(("identity_pair_judged", r["record_id"], "judge"), {"verdict": "reject", "reason": "", "confidence": 0.9})
    assert run_task(ctx, spec, new, backends={"judge": RecordedBackend(new_answers)})["counts"]["auto_accepted"] >= 1


def test_campus_items_are_never_used_to_set_a_threshold(tmp_path):
    ctx = make_ctx(tmp_path)
    spec = load_spec(ROOT / "configs/annotation/tasks/identity_pair.yaml")
    recs, gold = pairs_with_gold(6)
    for r in recs:
        r["data_class"] = "campus"
    run_task(ctx, spec, recs)
    with pytest.raises(JudgeEvalError, match="campus items were left out"):
        evaluate_judge(ctx, spec, gold, "campus")


def test_cli_exits_1_when_auto_accept_fails(tmp_path):
    import json

    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"site": "t", "data_class": "public", "store": {
        "url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}", "evidence_dir": str(tmp_path / "ev"),
        "eventlog_path": str(tmp_path / "log.jsonl"), "artifacts_dir": str(tmp_path / "art")}}))
    from parallax.core.context import Context

    ctx = Context.load(str(site))
    spec = load_spec(ROOT / "configs/annotation/tasks/identity_pair.yaml")
    recs, gold = pairs_with_gold(20)
    run_task(ctx, spec, recs)
    g = tmp_path / "gold.json"
    g.write_text(json.dumps(gold))
    res = CliRunner().invoke(annotate_app, ["judge-eval", "--task", "identity_pair", "--dataset", "synthetic", "--gold", str(g),
                                            "--site", str(site), "--out", str(tmp_path / "judges.json")])
    assert res.exit_code == 1 and "false accept" in res.output
    assert json.loads((tmp_path / "judges.json").read_text())["judges"]["identity_pair"]["auto_accept_allowed"] is False


def test_independent_judge_compares_its_own_answer_with_the_proposal(tmp_path):
    """The judge answers the task question without the proposal; code turns it into a verdict."""
    from parallax.pipelines.annotation.judge import verdict_from_answer

    assert verdict_from_answer("different", "different") == "accept"
    assert verdict_from_answer("same", "different") == "reject"
    assert verdict_from_answer("cannot_tell", "same") == "unsure"
    ctx = make_ctx(tmp_path)
    raw = yaml.safe_load((ROOT / "configs/annotation/tasks/identity_pair_vlm.yaml").read_text())
    raw["judge"]["model"] = {"backend": "recorded", "params": {"mode": "independent"}}
    p = tmp_path / "ind.yaml"
    p.write_text(yaml.safe_dump(raw))
    spec = load_spec(p)
    recs, gold = pairs_with_gold(20)
    # A judge that always gives the true identity answer.
    answers = {("identity_pair_vlm", r["record_id"], "judge"): {"label": gold[r["record_id"]], "reason": "", "confidence": 0.9}
               for r in recs}
    run_task(ctx, spec, recs, backends={"judge": RecordedBackend(answers)})
    res = evaluate_judge(ctx, spec, gold, "synthetic")
    assert res["agreement"] == 1.0 and res["false_accept_rate"] == 0.0
